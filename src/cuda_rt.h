// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// cuda_rt.h - strato di portabilita': stesso sorgente dei kernel per CUDA reale (nvcc/clang) e per l'emulatore CPU
// (-DQ4_CUDA_EMU). Espone dmalloc/h2d/d2h/... e le macro Q4_LAUNCH / Q4_DYN_SMEM.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef Q4_CUDA_EMU
#include "cuda_emu.h"
#define Q4_CONSTANT static const
#define Q4_DYN_SMEM(T, name) T* name = (T*)q4emu::dyn_smem()
#define Q4_LAUNCH(kernel, grid, block, smem, ...) \
    q4emu::launch(dim3(grid), dim3(block), [&]() { kernel(__VA_ARGS__); })
namespace q4 {
constexpr int kMvBlock = 64;    // thread per blocco nelle matvec (emulatore: piccolo)
constexpr int kSmBlock = 32;    // thread per blocco nei kernel piccoli
inline void* dmalloc(size_t n) { void* p = aligned_alloc(256, (n + 255) / 256 * 256); if (!p) throw std::runtime_error("dmalloc"); return p; }
inline void dfree(void* p) { free(p); }
inline void h2d(void* d, const void* h, size_t n) { memcpy(d, h, n); }
inline void d2h(void* h, const void* d, size_t n) { memcpy(h, d, n); }
inline void d2d(void* d, const void* s, size_t n) { memcpy(d, s, n); }
inline void dzero(void* d, size_t n) { memset(d, 0, n); }
inline void* hostalloc_mapped(size_t n, void** dev) { void* p = dmalloc(n); *dev = p; return p; }
inline void hostfree(void* p) { free(p); }
inline void dsync() {}
inline void dcheck(const char*) {}
inline void dfree_info(size_t* f, size_t* t) { *f = *t = (size_t)64 << 30; }
}  // namespace q4
#else
#include <cuda_runtime.h>
#define Q4_CONSTANT __constant__
#define Q4_DYN_SMEM(T, name) \
    extern __shared__ __align__(16) unsigned char q4_smem_raw[]; \
    T* name = (T*)q4_smem_raw
// stream corrente dei lanci: nullptr = stream di default (comportamento originale); durante la cattura di un CUDA graph
// punta allo stream catturato (lo stream di default legacy non e' catturabile)
#define Q4_LAUNCH(kernel, grid, block, smem, ...) kernel<<<grid, block, smem, q4::cur_stream()>>>(__VA_ARGS__)
namespace q4 {
inline cudaStream_t& cur_stream() { static cudaStream_t s = nullptr; return s; }
constexpr int kMvBlock = 256;
constexpr int kSmBlock = 128;
inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("cuda error: ") + what);
    }
}
inline void* dmalloc(size_t n) { void* p = nullptr; ck(cudaMalloc(&p, n), "cudaMalloc"); return p; }
inline void dfree(void* p) { cudaFree(p); }
inline void h2d(void* d, const void* h, size_t n) { ck(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice), "h2d"); }
inline void d2h(void* h, const void* d, size_t n) { ck(cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost), "d2h"); }
inline void d2d(void* d, const void* s, size_t n) { ck(cudaMemcpy(d, s, n, cudaMemcpyDeviceToDevice), "d2d"); }
inline void dzero(void* d, size_t n) { ck(cudaMemset(d, 0, n), "cudaMemset"); }
// memoria host pinned e mappata: la GPU la legge via PCIe (zero-copy) con lo stesso puntatore (UVA)
inline void* hostalloc_mapped(size_t n, void** dev) {
    void* p = nullptr;
    ck(cudaHostAlloc(&p, n, cudaHostAllocMapped | cudaHostAllocWriteCombined), "cudaHostAlloc");
    ck(cudaHostGetDevicePointer(dev, p, 0), "cudaHostGetDevicePointer");
    return p;
}
inline void hostfree(void* p) { cudaFreeHost(p); }
inline void dsync() { ck(cudaDeviceSynchronize(), "sync"); }
inline void dcheck(const char* what) { ck(cudaGetLastError(), what); }
inline void dfree_info(size_t* f, size_t* t) { cudaMemGetInfo(f, t); }
}  // namespace q4
#endif
