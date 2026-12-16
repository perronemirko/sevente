// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// cuda_emu.h - emulatore CPU del solo sottoinsieme di CUDA usato da forward_cuda.cu, per provare i kernel senza GPU.
// Un blocco alla volta; i thread del blocco sono veri thread (pool) con barriere per __syncthreads e per le
// shuffle di warp. NON e' veloce ne' fedele alla memoria/occupancy: verifica solo la logica (indici, riduzioni,
// barriere). Compilare con -DQ4_CUDA_EMU -std=c++14 -pthread.
#pragma once
#include <pthread.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline

// CUDA built-in vector types used by the kernels (k_attn_pf reads the KV cache as float4).
// The real nvcc build provides these; the CPU emulator must define them for the same layout.
// Guard: solo se NON compilato da nvcc (__CUDACC__ non definito) per evitare conflitti con header CUDA reali.
#ifndef __CUDACC__
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
#endif

// C++14: "inline" variables are a C++17 feature. The emulator is linked from MULTIPLE
// translation units (tests/emu_build.sh compiles the 4 forward_cuda_*.cu separately), and
// the kernel body in one TU must see the threadIdx set by the Pool in another TU, so these
// must keep EXTERNAL linkage: declared here, defined once in tests/emu_globals.cpp.
extern dim3 threadIdx;
extern dim3 blockIdx, blockDim, gridDim;

namespace q4emu {

struct Pool {
    int n;
    pthread_barrier_t start, finish, blk;
    std::vector<pthread_barrier_t> warp;
    std::vector<pthread_t> th;
    std::function<void()>* fn = nullptr;
    bool quit = false;
    uint64_t shfl[1024];

    explicit Pool(int n_) : n(n_), warp((n_ + 31) / 32) {
        pthread_barrier_init(&start, nullptr, n + 1);
        pthread_barrier_init(&finish, nullptr, n + 1);
        pthread_barrier_init(&blk, nullptr, n);
        for (size_t w = 0; w < warp.size(); ++w) pthread_barrier_init(&warp[w], nullptr, (unsigned)std::min(32, n - (int)w * 32));
        th.resize(n);
        for (int i = 0; i < n; ++i) {
            struct Arg { Pool* p; int i; };
            Arg* a = new Arg{this, i};
            pthread_create(&th[i], nullptr, [](void* v) -> void* {
                Arg* a = (Arg*)v;
                Pool* p = a->p;
                threadIdx = dim3(a->i, 0, 0);
                delete a;
                for (;;) {
                    pthread_barrier_wait(&p->start);
                    if (p->quit) break;
                    (*p->fn)();
                    pthread_barrier_wait(&p->finish);
                }
                return nullptr;
            }, a);
        }
    }
    ~Pool() {
        quit = true;
        pthread_barrier_wait(&start);
        for (auto t : th) pthread_join(t, nullptr);
    }
};

inline Pool*& cur_pool() { static Pool* p = nullptr; return p; }
inline unsigned char* dyn_smem() { static unsigned char buf[1 << 17]; return buf; }

inline void launch(dim3 grid, dim3 block, const std::function<void()>& fn) {
    static std::map<int, std::unique_ptr<Pool>> pools;
    auto& pp = pools[(int)block.x];
    if (!pp) pp.reset(new Pool((int)block.x));
    Pool* p = pp.get();
    cur_pool() = p;
    blockDim = block;
    gridDim = grid;
    std::function<void()> f = fn;
    p->fn = &f;
    for (unsigned z = 0; z < grid.z; ++z)
        for (unsigned y = 0; y < grid.y; ++y)
            for (unsigned x = 0; x < grid.x; ++x) {
                blockIdx = dim3(x, y, z);
                pthread_barrier_wait(&p->start);
                pthread_barrier_wait(&p->finish);
            }
}

}  // namespace q4emu

inline void __syncthreads() { pthread_barrier_wait(&q4emu::cur_pool()->blk); }

template <class T>
inline T __shfl_xor_sync(unsigned, T v, int off) {
    q4emu::Pool* p = q4emu::cur_pool();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint64_t tmp = 0;
    memcpy(&tmp, &v, sizeof(T));
    p->shfl[threadIdx.x] = tmp;
    pthread_barrier_wait(&p->warp[w]);
    const int src = (lane ^ off) < (int)(p->n - w * 32) && (lane ^ off) < 32 ? (lane ^ off) : lane;
    tmp = p->shfl[w * 32 + src];
    pthread_barrier_wait(&p->warp[w]);
    T r;
    memcpy(&r, &tmp, sizeof(T));
    return r;
}
