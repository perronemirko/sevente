// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// ops_cuda.cu - kernel CUDA (RTX 4090 / CC 8.9) per la matvec dequantizate on-the-fly.
// One block per output row; threads stride over K, warp+block reduce. Device dequant mirrors
// dequant.cpp (CPU) exactly -> serve da oracolo numerico. C++14 / CUDA 12.8.
#include "ops_cuda.h"
#include "ops.h"
#include "iq3s_table_cuda.h"   // __constant__ iq3s_grid_c[512] + kmask_iq2xs_c (generated from ggml-common.h)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

__host__ __device__ static inline float fp16d(unsigned short h) {
    const unsigned sign = (unsigned)(h & 0x8000) << 16;
    unsigned exp = (h >> 10) & 0x1F;
    unsigned man = h & 0x3FF;
    unsigned u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            man &= 0x3FF;
            u = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
__host__ __device__ static inline float bf16d(unsigned short h) {
    unsigned u = (unsigned)h << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

// Host-visible copy of the IQ4_NL / IQ4_XS nibble table. The __constant__ copy below is
// device-only (nvcc warning #20091-D if read from host code); deq_elem is __host__ __device__
// because tests/test_dequant_cuda.cpp calls it from the CPU, so host reads must use this copy.
// Guarded with __CUDA_ARCH__ so the device pass does not see (and warn about) the unused copy.
#ifndef __CUDA_ARCH__
static const int8_t kq4_host[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
#endif
__constant__ int8_t kq4[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

// deq_elem is __host__ __device__: device passes read the __constant__ tables, host passes read
// the host copies (avoids nvcc warning #20091-D "constant variable cannot be read in a host function").
#ifdef __CUDA_ARCH__
#define KQ4_AT(i)  kq4[i]
#define IQ3S_AT(i) iq3s_grid_c[i]
#define IQ2XS_AT(i) kmask_iq2xs_c[i]
#else
#define KQ4_AT(i)  kq4_host[i]
#define IQ3S_AT(i) iq3s_grid_h[i]
#define IQ2XS_AT(i) kmask_iq2xs_h[i]
#endif

// scale/min for Q4_K/Q5_K (get_scale_min_k4)
__host__ __device__ static inline void scale_min_k4(int j, const uint8_t* q, unsigned char* d, unsigned char* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Dequant element i of a row of the given type. row = pointer to start of the row bytes.
// __forceinline__ dropped: nvcc inlines it within this TU (the kernel is in the same file), and the
// non-inline symbol is also linkable from the CPU-emulator test (tests/test_dequant_cuda.cpp).
__host__ __device__ float deq_elem(int type, const uint8_t* row, int64_t i) {
    switch (type) {
        case 0: return ((const float*)row)[i];                       // F32
        case 1: return fp16d(((const unsigned short*)row)[i]);       // F16
        case 30: return bf16d(((const unsigned short*)row)[i]);      // BF16
        case 8: {                                                    // Q8_0
            int64_t b = i / 32; int j = (int)(i % 32);
            const uint8_t* x = row + b * 34;
            return fp16d(*(const unsigned short*)x) * (float)((int8_t)x[2 + j]);
        }
        case 2: {                                                   // Q4_0
            int64_t b = i / 32; int j = (int)(i % 32);
            const uint8_t* x = row + b * 18;
            const float d = fp16d(*(const unsigned short*)x);
            const uint8_t* qs = x + 2;
            int nib = (j < 16) ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
            return d * (float)(nib - 8);
        }
        case 3: {                                                   // Q4_1
            int64_t b = i / 32; int j = (int)(i % 32);
            const uint8_t* x = row + b * 20;
            const float d = fp16d(*(const unsigned short*)x), m = fp16d(*(const unsigned short*)(x + 2));
            const uint8_t* qs = x + 4;
            int nib = (j < 16) ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
            return d * (float)nib + m;
        }
        case 6: {                                                   // Q5_0
            int64_t b = i / 32; int j = (int)(i % 32);
            const uint8_t* x = row + b * 22;
            const float d = fp16d(*(const unsigned short*)x);
            uint32_t qh; memcpy(&qh, x + 2, 4);
            const uint8_t* qs = x + 6;
            const int jj = (j < 16) ? j : (j - 16);
            const int nib = (j < 16) ? (qs[jj] & 0xF) : (qs[jj] >> 4);
            const int hi = (int)((qh >> (j < 16 ? jj : jj + 16)) & 1u) << 4;
            return d * (float)((nib | hi) - 16);
        }
        case 7: {                                                   // Q5_1
            int64_t b = i / 32; int j = (int)(i % 32);
            const uint8_t* x = row + b * 24;
            const float d = fp16d(*(const unsigned short*)x), m = fp16d(*(const unsigned short*)(x + 2));
            uint32_t qh; memcpy(&qh, x + 4, 4);
            const uint8_t* qs = x + 8;
            const int jj = (j < 16) ? j : (j - 16);
            const int nib = (j < 16) ? (qs[jj] & 0xF) : (qs[jj] >> 4);
            const int hi = (int)((qh >> (j < 16 ? jj : jj + 16)) & 1u) << 4;
            return d * (float)(nib | hi) + m;
        }
        case 9: {                                                   // Q8_1
            int64_t b = i / 32; int j = (int)(i % 32);
            const uint8_t* x = row + b * 36;
            const float d = fp16d(*(const unsigned short*)x);
            return d * (float)((int8_t)x[4 + j]);
        }
        case 20: {                                                   // IQ4_NL
            int64_t b = i / 32; int j = (int)(i % 32);
            const uint8_t* x = row + b * 18;
            const uint8_t* qs = x + 2;
            int idx = (j < 16) ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
            return fp16d(*(const unsigned short*)x) * (float)KQ4_AT(idx);
        }
        case 12: {                                                   // Q4_K
            int64_t b = i / 256; int j = (int)(i % 256);
            const uint8_t* x = row + b * 144;
            const float d = fp16d(*(const unsigned short*)x), mn = fp16d(*(const unsigned short*)(x + 2));
            const uint8_t* sc = x + 4; const uint8_t* q = x + 16;
            int sub = j / 64, within = j % 64;
            unsigned char s, m; scale_min_k4(sub * 2 + (within >= 32 ? 1 : 0), sc, &s, &m);
            const float dd = d * s, mm = mn * m;
            int l = within % 32; const uint8_t* qq = q + sub * 32;
            int nib = (within < 32) ? (qq[l] & 0xF) : (qq[l] >> 4);
            return dd * (float)nib - mm;
        }
        case 13: {                                                   // Q5_K
            int64_t b = i / 256; int j = (int)(i % 256);
            const uint8_t* x = row + b * 176;
            const float d = fp16d(*(const unsigned short*)x), mn = fp16d(*(const unsigned short*)(x + 2));
            const uint8_t* sc = x + 4; const uint8_t* qh = x + 16; const uint8_t* ql = x + 48;
            int sub = j / 64, within = j % 64;
            unsigned char s, m; scale_min_k4(sub * 2 + (within >= 32 ? 1 : 0), sc, &s, &m);
            const float dd = d * s, mm = mn * m;
            int l = within % 32; const uint8_t* qq = ql + sub * 32;
            int hi = (within < 32) ? 0 : 1;
            int low = (hi == 0) ? (qq[l] & 0xF) : (qq[l] >> 4);
            unsigned u = (hi == 0) ? (1u << (sub * 2)) : (2u << (sub * 2));
            int extra = (qh[l] & u) ? 16 : 0;
            return dd * (float)(low + extra) - mm;
        }
        case 14: {                                                   // Q6_K
            int64_t b = i / 256; int j = (int)(i % 256);
            const uint8_t* x = row + b * 210;
            const uint8_t* ql = x; const uint8_t* qh = x + 128; const int8_t* sc = (const int8_t*)(x + 192);
            const float d = fp16d(*(const unsigned short*)(x + 208));
            int nn = j / 128, rem = j % 128;
            int slot = rem / 32, l = rem % 32;
            int is = l / 16;
            const uint8_t* qlb = ql + nn * 64; const uint8_t* qhb = qh + nn * 32;
            int q;
            if (slot == 0) q = (int)((qlb[l] & 0xF) | (((qhb[l] >> 0) & 3) << 4)) - 32;
            else if (slot == 1) q = (int)((qlb[l + 32] & 0xF) | (((qhb[l] >> 2) & 3) << 4)) - 32;
            else if (slot == 2) q = (int)((qlb[l] >> 4) | (((qhb[l] >> 4) & 3) << 4)) - 32;
            else q = (int)((qlb[l + 32] >> 4) | (((qhb[l] >> 6) & 3) << 4)) - 32;
            return d * (float)sc[nn * 8 + is + slot * 2] * (float)q;
        }
        case 10: {                                                   // Q2_K
            int64_t b = i / 256; int j = (int)(i % 256);
            const uint8_t* x = row + b * 84;
            const float d = fp16d(*(const unsigned short*)(x + 80)), mn = fp16d(*(const unsigned short*)(x + 82));
            const uint8_t* sc = x; const uint8_t* q = x + 16;
            int g = j / 16, bb = j / 128, s = (j % 128) / 32, l = j % 32;
            int v = (q[bb * 32 + l] >> (s * 2)) & 3;
            return d * (float)(sc[g] & 0xF) * (float)v - mn * (float)(sc[g] >> 4);
        }
        case 11: {                                                   // Q3_K
            int64_t b = i / 256; int j = (int)(i % 256);
            const uint8_t* x = row + b * 110;
            const float d = fp16d(*(const unsigned short*)(x + 108));
            const uint8_t* hm = x; const uint8_t* q = x + 32; const uint8_t* sc = x + 96;
            int gi = j / 16;
            int lo = (sc[gi % 8] >> ((gi / 8) * 4)) & 0xF;
            int hi = (sc[8 + gi % 4] >> ((gi / 4) * 2)) & 3;
            float dl = d * (float)(lo | (hi << 4)) - d * 32.0f;
            int bb = j / 128, s = (j % 128) / 32, l = j % 32;
            int ql = (q[bb * 32 + l] >> (s * 2)) & 3;
            int m = j / 32, l2 = j % 32;
            int qh = ((hm[l2] >> m) & 1) ^ 1;
            return dl * (float)(ql - (qh << 2));
        }
        case 21: {                                                   // IQ3_S (per-element port of dequantize_row_iq3_s)
            int64_t b = i / 256; int j = (int)(i % 256);
            const uint8_t* x = row + b * 110;
            const float d = fp16d(*(const unsigned short*)x);
            const uint8_t* qs0 = x + 2, * qh0 = x + 66, * sg0 = x + 74;
            const uint8_t* sc = x + 106;
            int iter = j / 64, within = j % 64;
            const uint8_t* qs = qs0 + iter * 16;
            const uint8_t* qh = qh0 + iter * 2;
            const uint8_t* sgn = sg0 + iter * 4;
            float scale; int l, jj, qhi; const uint8_t* qsel;
            if (within < 32) { scale = d * (float)(1 + 2 * (sc[iter] & 0xF)); l = within / 8; jj = within % 8; qsel = qs; qhi = 0; }
            else { scale = d * (float)(1 + 2 * (sc[iter] >> 4)); l = (within - 32) / 8; jj = (within - 32) % 8; qsel = qs + 8; qhi = 1; }
            int qbyte, shift;
            if (jj < 4) { qbyte = qsel[2 * l]; shift = 8 - 2 * l; }
            else { qbyte = qsel[2 * l + 1]; shift = 7 - 2 * l; }
            uint32_t grid = IQ3S_AT(qbyte | (((uint32_t)qh[qhi] << shift) & 256));
            int byte = (jj < 4) ? jj : (jj - 4);
            float v = (float)((grid >> (8 * byte)) & 0xFF);
            if (sgn[l] & IQ2XS_AT(jj)) v = -v;
            return scale * v;
        }
        case 23: {                                                   // IQ4_XS
            int64_t b = i / 256; int j = (int)(i % 256);
            const uint8_t* x = row + b * 136;
            const float d = fp16d(*(const unsigned short*)x);
            const unsigned short sh = *(const unsigned short*)(x + 2);
            const uint8_t* sl = x + 4; const uint8_t* q = x + 8;
            int g = j / 32;
            int lo = (sl[g / 2] >> ((g % 2) * 4)) & 0xF;
            int hi = (sh >> (2 * g)) & 3;
            float dl = d * (float)(lo | (hi << 4)) - d * 32.0f;
            int n2 = (j % 32) / 16, l = j % 16;
            int nib = (q[g * 16 + l] >> (n2 * 4)) & 0xF;
            return dl * (float)KQ4_AT(nib);
        }
        default: return 0.0f;
    }
}

// One block per row. Threads stride over K, accumulate dot, reduce.
__global__ void matvec_kernel(const uint8_t* wdata, int64_t row_bytes, int K,
                              const float* x, float* y, int type) {
    int r = blockIdx.x;
    const uint8_t* row = wdata + (int64_t)r * row_bytes;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        acc += deq_elem(type, row, k) * x[k];
    }
    // warp reduce
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float warp[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) warp[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        acc = (threadIdx.x < (blockDim.x >> 5)) ? warp[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0) y[r] = acc;
    }
}

static void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e)); throw std::runtime_error("cuda error"); }
}

// ---- Resident weight cache (VRAM-max strategy A) ----
// Weights stay COMPRESSED on the GPU (kernel dequantizes on the fly), so VRAM holds raw GGUF bytes.
// Tier 0 = always pinned (shared expert, norms, attention, output projections): never LRU-evicted.
// Tier 1 = MoE experts: pinned on demand, LRU-evicted under a byte budget.
// A hit skips the H2D weight copy entirely; only x (small) is uploaded per call.
struct WEntry { uint8_t* dev; size_t bytes; uint64_t last; int tier; };
static std::unordered_map<std::string, WEntry> wcache;
static std::list<std::string> worder;          // LRU order (back = most recent)
static size_t wcache_bytes = 0;
static uint64_t wclock = 0;

static size_t vram_pin_budget() {
    size_t total = 0, freeb = 0;
    cudaMemGetInfo(&freeb, &total);
    // Reserve headroom for the per-call working set: x + y + one streamed weight tile (CAP) + slack.
    // Without this margin the resident cache fills VRAM and the stream fallback cudaMalloc fails.
    const size_t CAP = 192ull << 20;
    size_t margin = CAP + (64ull << 20);        // ~256 MB working-set headroom
    size_t budget = (freeb > margin) ? (freeb - margin) : 0;
    const char* env = getenv("Q4_VRAM_PIN_GB");
    if (env) { double g = atof(env); size_t e = (size_t)(g * (1ull << 30)); if (e < budget) budget = e; }
    return budget;
}

static int weight_tier(const std::string& name) {
    // Tier 0: hot, small, always reused. Tier 1: the 256-expert MoE tensors.
    if (name.find("ffn_gate_exps") != std::string::npos ||
        name.find("ffn_up_exps")   != std::string::npos ||
        name.find("ffn_down_exps") != std::string::npos)
        return 1;
    return 0;
}

static void wtouch(const std::string& key) {
    auto it = wcache.find(key);
    if (it == wcache.end()) return;
    for (std::list<std::string>::iterator o = worder.begin(); o != worder.end(); ++o)
        if (*o == key) { worder.erase(o); break; }
    worder.push_back(key);
    it->second.last = ++wclock;
}

// Free tier-1 entries (oldest first) until `need` bytes fit. Returns true if it can fit.
static bool wensure(size_t need) {
    if (wcache_bytes + need <= vram_pin_budget()) return true;
    for (std::list<std::string>::iterator o = worder.begin(); o != worder.end(); ) {
        std::string k = *o;
        auto it = wcache.find(k);
        if (it == wcache.end()) { o = worder.erase(o); continue; }
        if (it->second.tier == 1) {
            cudaFree(it->second.dev);
            wcache_bytes -= it->second.bytes;
            wcache.erase(it);
            o = worder.erase(o);
            if (wcache_bytes + need <= vram_pin_budget()) return true;
        } else {
            ++o;
        }
    }
    return wcache_bytes + need <= vram_pin_budget();
}

void matvec_gpu(const TensorInfo& w, int64_t row0, int64_t nrows, const float* x, float* y) {
    const int64_t K = w.ne[0];
    const int64_t total = w.nelems() / K;
    if (row0 < 0 || nrows < 0 || row0 + nrows > total) throw std::runtime_error("matvec_gpu out of range: " + w.name);
    const int64_t rb = dtype_row_bytes(w.type, K);
    const int type = (int)w.type;
    if (type != 0 && type != 1 && type != 30 && type != 2 && type != 3 && type != 6 && type != 7 &&
        type != 8 && type != 9 && type != 12 && type != 13 && type != 14 && type != 20 && type != 21)
        throw std::runtime_error("matvec_gpu: unsupported dtype " + std::to_string(type));

    // x + y stay in grow-only scratch buffers (small).
    static float* dx = nullptr, *dy = nullptr;
    static size_t cap_x = 0, cap_y = 0;
    const size_t rb_sz = (size_t)rb;

    // Try to keep the whole weight tensor resident on the GPU (compressed bytes).
    const std::string key = w.name + ":" + std::to_string(w.offset);
    const size_t full = (size_t)total * rb_sz;
    const int tier = weight_tier(w.name);

    uint8_t* dW = nullptr;
    auto hit = wcache.find(key);
    if (hit != wcache.end()) {
        dW = hit->second.dev;
        wtouch(key);
    } else if (tier == 0 || wensure(full)) {
        // Pin it: allocate full tensor on device, upload once.
        if (wensure(full)) {
            if (cudaMalloc((void**)&dW, full) == cudaSuccess) {
                cudaMemcpy(dW, w.data, full, cudaMemcpyHostToDevice);
                WEntry e; e.dev = dW; e.bytes = full; e.last = ++wclock; e.tier = tier;
                wcache[key] = e;
                worder.push_back(key);
                wcache_bytes += full;
            } else {
                dW = nullptr;
            }
        } else {
            dW = nullptr;
        }
    }

    // Output tile buffer (bounded).
    const size_t CAP = 192ull << 20;
    size_t batch = (rb_sz > 0) ? (CAP / (rb_sz + 4)) : (size_t)nrows;
    if (batch < 1) batch = 1;
    if ((size_t)nrows < batch) batch = (size_t)nrows;
    if (cap_x < (size_t)K * 4) { if (dx) cudaFree(dx); cap_x = (size_t)K * 4; cudaMalloc((void**)&dx, cap_x); }
    if (cap_y < batch * 4) { if (dy) cudaFree(dy); cap_y = batch * 4; cudaMalloc((void**)&dy, cap_y); }
    if (!dx || !dy) throw std::runtime_error("matvec_gpu: cudaMalloc failed");

    cudaMemcpy(dx, x, (size_t)K * 4, cudaMemcpyHostToDevice);
    dim3 block(256);

    if (dW) {
        // Resident weights: launch ALL rows in ONE kernel (grid = nrows), then a SINGLE D2H copy.
        // This collapses the per-tile device syncs that dominated decode latency.
        if (cap_y < (size_t)nrows * 4) {
            if (dy) cudaFree(dy);
            cap_y = (size_t)nrows * 4;
            if (cudaMalloc((void**)&dy, cap_y) != cudaSuccess) throw std::runtime_error("matvec_gpu: cudaMalloc dy failed");
        }
        matvec_kernel<<<dim3((unsigned)nrows), block>>>(dW + (size_t)row0 * rb, rb, (int)K, dx, dy, type);
        cuda_check(cudaGetLastError(), "launch");
        cudaMemcpy(y, dy, (size_t)nrows * 4, cudaMemcpyDeviceToHost);
    } else {
        // Fallback: stream rows from host (model too big to pin this tensor).
        static uint8_t* dw = nullptr; static size_t cap_w = 0;
        if (cap_w < batch * rb_sz) { if (dw) cudaFree(dw); cap_w = batch * rb_sz; cudaMalloc((void**)&dw, cap_w); }
        if (!dw) throw std::runtime_error("matvec_gpu: cudaMalloc failed (stream)");
        for (int64_t r0 = 0; r0 < nrows; r0 += (int64_t)batch) {
            int64_t cnt = nrows - r0; if (cnt > (int64_t)batch) cnt = (int64_t)batch;
            cudaMemcpy(dw, w.data + (row0 + r0) * rb, (size_t)cnt * rb_sz, cudaMemcpyHostToDevice);
            matvec_kernel<<<dim3((unsigned)cnt), block>>>(dw, rb, (int)K, dx, dy, type);
            cuda_check(cudaGetLastError(), "launch");
            cudaMemcpy(y + r0, dy, (size_t)cnt * 4, cudaMemcpyDeviceToHost);
        }
    }
}

// Register the GPU impl so the SAME forward (ops.cpp matvec) dispatches to it.
void register_gpu_matvec() {
    g_use_gpu_matvec = true;
    g_matvec_gpu_impl = &matvec_gpu;
}

// Report GPU memory: pinned weight-cache bytes + cudaMemGetInfo free/total.
void gpu_stats(size_t* pinned, size_t* free, size_t* total) {
    if (pinned) *pinned = wcache_bytes;
    size_t t = 0, f = 0;
    cudaMemGetInfo(&f, &t);
    if (free) *free = f;
    if (total) *total = t;
}

}  // namespace q4
