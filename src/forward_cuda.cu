// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda.cu - kernel e forward GPU residente. Formule: ref/FORMULE.md, identiche a forward_cpu.cpp (oracolo).
// Scritto per essere valido sia come CUDA (nvcc/clang, C++14) sia come C++ puro con l'emulatore (-DQ4_CUDA_EMU):
// tutti i kernel sono indipendenti da blockDim (cicli a passo blockDim), niente shared statica, solo shared dinamica.
#include "forward_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_rt.h"
#include "dequant.h"
#include "ops.h"

namespace q4 {
namespace gk {

constexpr size_t kRed = 32 * sizeof(float);   // scratch per le riduzioni di blocco

// ------------------------------------------------------------------ helper device
__device__ __forceinline__ float h2f(uint16_t h) {
    const unsigned sign = (unsigned)(h & 0x8000) << 16;
    unsigned exp = (h >> 10) & 0x1F, man = h & 0x3FF, u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {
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
__device__ __forceinline__ float bf2f(uint16_t h) {
    const unsigned u = (unsigned)h << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return *(const uint16_t*)p; }   // p allineato a 2 byte
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

Q4_CONSTANT int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ void scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
// somma su tutto il blocco; sh: >= 32 float di scratch. Tutti i thread ricevono lo stesso valore.
__device__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}
__device__ float block_max(float v, float* sh) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = sh[0];
    for (int i = 1; i < nw; ++i) r = fmaxf(r, sh[i]);
    return r;
}
// argmax (valore, indice) con spareggio sull'indice piu' basso; shv/shi: 32 slot ciascuno
__device__ void block_argmax(float& v, int& i, float* shv, int* shi) {
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) { shv[w] = v; shi[w] = i; }
    __syncthreads();
    v = shv[0];
    i = shi[0];
    for (int k = 1; k < nw; ++k)
        if (shv[k] > v || (shv[k] == v && shi[k] < i)) { v = shv[k]; i = shi[k]; }
}

// x sta in shared con 4 float di padding ogni 32 elementi: indice fisico di i = i + 4*(i/32). Cosi' ogni blocco da 32
// parte a multiplo di 16 byte (letture a 128 bit) e, per Q8_0, le 8 lane di una fase di LDS.128 cadono su banchi distinti.
// xrow4: base DEVE essere multiplo di 32; i 32 elementi successivi sono contigui.
struct alignas(16) F4 { float v[4]; };
__device__ __forceinline__ int xphys(int i) { return i + ((i >> 5) << 2); }
__device__ __forceinline__ const F4* xrow4(const float* xs, int base) { return (const F4*)(xs + base + ((base >> 5) << 2)); }

// copia n float da src (globale) in xs con il padding; a 128 bit se src e' allineato a 16 byte (4 elementi
// consecutivi stanno nello stesso blocco da 32, quindi sono contigui anche in xs), altrimenti scalare
__device__ __forceinline__ void xload(float* xs, const float* src, int n) {
    if ((((uintptr_t)src) & 15) == 0) {
        const F4* s4 = (const F4*)src;
        for (int i = threadIdx.x; i < (n >> 2); i += blockDim.x) *(F4*)(xs + xphys(4 * i)) = s4[i];
        for (int i = (n & ~3) + threadIdx.x; i < n; i += blockDim.x) xs[xphys(i)] = src[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) xs[xphys(i)] = src[i];
    }
}

// Legge N parole da 32 bit a partire da p (allineato a 2 byte, non necessariamente a 4) come se fosse allineato:
// out[i] = byte p[4i..4i+3] little-endian. Allineato: N load da 32 bit. A 2 mod 4: N load alineate che partono 2 byte prima
// di p, piu' una load da 16 bit per gli ultimi 2 byte: non legge mai oltre [p-2, p+4N).
template <int N>
__device__ __forceinline__ void ldw(const uint8_t* p, uint32_t* out) {
    const uintptr_t a = (uintptr_t)p;
    const uint32_t* b = (const uint32_t*)(a & ~(uintptr_t)3);
    uint32_t w[N + 1];
#pragma unroll
    for (int i = 0; i < N; ++i) w[i] = b[i];
    const bool m = (a & 2) != 0;
    w[N] = 0;
    if (m) w[N] = *(const uint16_t*)(b + N);
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = m ? ((w[i] >> 16) | (w[i + 1] << 16)) : w[i];
}

// ------------------------------------------------------------------ dot di una riga quantizzata con x (in shared)
// Un gruppo di nl lane (nl = 1,2,4,..,32) per riga; ogni lane copre unita' di lavoro a passo nl. Ritorna la somma PARZIALE.
// type: id GGUF (0 F32, 1 F16, 30 BF16, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 20 IQ4_NL). Layout = dequant.cpp.
__device__ float row_dot(int type, const uint8_t* row, int K, const float* xs, int lane, int nl) {
    float s = 0.0f;
    switch (type) {
        case 0: {
            const float* r = (const float*)row;
            for (int k = lane; k < K; k += nl) s += r[k] * xs[xphys(k)];
            break;
        }
        case 1:
            for (int k = lane; k < K; k += nl) s += h2f(ld16(row + 2 * k)) * xs[xphys(k)];
            break;
        case 30:
            for (int k = lane; k < K; k += nl) s += bf2f(ld16(row + 2 * k)) * xs[xphys(k)];
            break;
        case 8: {
            const int nb = K / 32;
            for (int b = lane; b < nb; b += nl) {
                const uint8_t* p = row + (size_t)b * 34;
                const float d = h2f(ld16(p));
                uint32_t w[8];
                ldw<8>(p + 2, w);
                const F4* xb = xrow4(xs, b * 32);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const F4 xv = xb[i];
#pragma unroll
                    for (int k = 0; k < 4; ++k) a += (float)(int8_t)(w[i] >> (8 * k)) * xv.v[k];
                }
                s += d * a;
            }
            break;
        }
        case 20: {
            const int nb = K / 32;
            for (int b = lane; b < nb; b += nl) {
                const uint8_t* p = row + (size_t)b * 18;
                const float d = h2f(ld16(p));
                uint32_t w[4];
                ldw<4>(p + 2, w);
                const F4* xb = xrow4(xs, b * 32);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const F4 xl = xb[i], xh = xb[i + 4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t q = (w[i] >> (8 * k)) & 0xFFu;
                        a += (float)kIq4[q & 0xF] * xl.v[k] + (float)kIq4[q >> 4] * xh.v[k];
                    }
                }
                s += d * a;
            }
            break;
        }
        case 12: {   // Q4_K: unita' = (blocco, gruppo da 64)
            const int nu = (K / 256) * 4;
            for (int u = lane; u < nu; u += nl) {
                const int b = u >> 2, j = u & 3;
                const uint8_t* p = row + (size_t)b * 144;
                const float d = h2f(ld16(p)), mn = h2f(ld16(p + 2));
                const uint8_t* sc = p + 4;
                uint8_t s1, m1, s2, m2;
                scale_min(2 * j, sc, &s1, &m1);
                scale_min(2 * j + 1, sc, &s2, &m2);
                uint32_t w[8];
                ldw<8>(p + 16 + j * 32, w);
                const F4* xb = xrow4(xs, b * 256 + j * 64);
                const F4* xc = xrow4(xs, b * 256 + j * 64 + 32);
                float a1 = 0, sx1 = 0, a2 = 0, sx2 = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const F4 x1 = xb[i], x2 = xc[i];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t q = (w[i] >> (8 * k)) & 0xFFu;
                        a1 += (float)(q & 0xF) * x1.v[k];
                        sx1 += x1.v[k];
                        a2 += (float)(q >> 4) * x2.v[k];
                        sx2 += x2.v[k];
                    }
                }
                s += d * s1 * a1 - mn * m1 * sx1 + d * s2 * a2 - mn * m2 * sx2;
            }
            break;
        }
        case 13: {   // Q5_K
            const int nu = (K / 256) * 4;
            for (int u = lane; u < nu; u += nl) {
                const int b = u >> 2, j = u & 3;
                const uint8_t* p = row + (size_t)b * 176;
                const float d = h2f(ld16(p)), mn = h2f(ld16(p + 2));
                const uint8_t* sc = p + 4;
                const unsigned u1 = 1u << (2 * j), u2 = 2u << (2 * j);
                uint8_t s1, m1, s2, m2;
                scale_min(2 * j, sc, &s1, &m1);
                scale_min(2 * j + 1, sc, &s2, &m2);
                uint32_t wl[8], wh[8];
                ldw<8>(p + 48 + j * 32, wl);
                ldw<8>(p + 16, wh);
                const F4* xb = xrow4(xs, b * 256 + j * 64);
                const F4* xc = xrow4(xs, b * 256 + j * 64 + 32);
                float a1 = 0, sx1 = 0, a2 = 0, sx2 = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const F4 x1 = xb[i], x2 = xc[i];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t lq = (wl[i] >> (8 * k)) & 0xFFu, hq = (wh[i] >> (8 * k)) & 0xFFu;
                        a1 += (float)((lq & 0xF) + ((hq & u1) ? 16 : 0)) * x1.v[k];
                        sx1 += x1.v[k];
                        a2 += (float)((lq >> 4) + ((hq & u2) ? 16 : 0)) * x2.v[k];
                        sx2 += x2.v[k];
                    }
                }
                s += d * s1 * a1 - mn * m1 * sx1 + d * s2 * a2 - mn * m2 * sx2;
            }
            break;
        }
        case 14: {   // Q6_K: unita' = (blocco, meta' da 128)
            const int nu = (K / 256) * 2;
            for (int u = lane; u < nu; u += nl) {
                const int b = u >> 1, nn = u & 1;
                const uint8_t* p = row + (size_t)b * 210;
                const float d = h2f(ld16(p + 208));
                uint32_t wa[8], wb[8], wh[8], ws[2];
                ldw<8>(p + nn * 64, wa);
                ldw<8>(p + nn * 64 + 32, wb);
                ldw<8>(p + 128 + nn * 32, wh);
                ldw<2>(p + 192 + nn * 8, ws);
                int scv[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) scv[t] = (int)(int8_t)(ws[t >> 2] >> (8 * (t & 3)));
                const F4* x0 = xrow4(xs, b * 256 + nn * 128);
                const F4* x1 = xrow4(xs, b * 256 + nn * 128 + 32);
                const F4* x2 = xrow4(xs, b * 256 + nn * 128 + 64);
                const F4* x3 = xrow4(xs, b * 256 + nn * 128 + 96);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const F4 v0 = x0[i], v1 = x1[i], v2 = x2[i], v3 = x3[i];
                    const int is = i >> 2;   // (4i+k)>>4 con k<4
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t lo = (wa[i] >> (8 * k)) & 0xFFu, lo2 = (wb[i] >> (8 * k)) & 0xFFu;
                        const uint32_t h = (wh[i] >> (8 * k)) & 0xFFu;
                        const int q1 = (int)((lo & 0xF) | (((h >> 0) & 3) << 4)) - 32;
                        const int q2 = (int)((lo2 & 0xF) | (((h >> 2) & 3) << 4)) - 32;
                        const int q3 = (int)((lo >> 4) | (((h >> 4) & 3) << 4)) - 32;
                        const int q4 = (int)((lo2 >> 4) | (((h >> 6) & 3) << 4)) - 32;
                        a += (float)(scv[is] * q1) * v0.v[k] + (float)(scv[is + 2] * q2) * v1.v[k] +
                             (float)(scv[is + 4] * q3) * v2.v[k] + (float)(scv[is + 6] * q4) * v3.v[k];
                    }
                }
                s += d * a;
            }
            break;
        }
        default: break;
    }
    return s;
}

// ------------------------------------------------------------------ matvec
// y[r] = dot(riga r, x) per r < rows. nl lane per riga (32/nl righe per warp, blockDim/32 warp): con K piccolo meno
// lane per riga => tutte le lane lavorano. smem dinamica: K float (x).
__global__ void k_matvec(int type, const uint8_t* w, int64_t row_bytes, int K, int rows, const float* x, float* y, int nl) {
    Q4_DYN_SMEM(float, xs);
    xload(xs, x, K);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rpw = 32 / nl, rpb = (blockDim.x >> 5) * rpw;
    const int r0 = blockIdx.x * rpb + warp * rpw;
    if (r0 >= rows) return;
    const int r = r0 + lane / nl, sub = lane & (nl - 1);
    float s = 0.0f;
    if (r < rows) s = row_dot(type, w + (int64_t)r * row_bytes, K, xs, sub, nl);
    for (int off = nl >> 1; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (sub == 0 && r < rows) y[r] = s;
}

// Matvec FUSA (Q4_FUSE=1): fino a 4 matvec indipendenti con lo stesso x e lo stesso K in un solo lancio. Ogni segmento ha
// tipo, puntatore, righe e nl propri; i blocchi della griglia sono assegnati ai segmenti in sequenza (b0 = primo blocco).
// Per ogni riga la somma e' identica a k_matvec (stesso row_dot, stesso nl): risultati bit-identici.
struct MvSeg {
    const uint8_t* w;
    float* y;
    int64_t rb;
    int type, rows, nl, b0;
};
struct MvMulti {
    MvSeg s[4];
    int n;
};
__global__ void k_matvec_multi(MvMulti m, int K, const float* x) {
    Q4_DYN_SMEM(float, xs);
    xload(xs, x, K);
    __syncthreads();
    int si = 0;
    while (si + 1 < m.n && (int)blockIdx.x >= m.s[si + 1].b0) ++si;
    const MvSeg& g = m.s[si];
    const int nl = g.nl;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rpw = 32 / nl, rpb = (blockDim.x >> 5) * rpw;
    const int r0 = ((int)blockIdx.x - g.b0) * rpb + warp * rpw;
    if (r0 >= g.rows) return;
    const int r = r0 + lane / nl, sub = lane & (nl - 1);
    float s = 0.0f;
    if (r < g.rows) s = row_dot(g.type, g.w + (int64_t)r * g.rb, K, xs, sub, nl);
    for (int off = nl >> 1; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (sub == 0 && r < g.rows) g.y[r] = s;
}

// ------------------------------------------------------------------ batched matvec (prefill port from Strata)
// Y[t][r] = dot(W_row_r, X[t]) for t < batch. grid = (ceil(rows/rpb), batch).
// x is [batch * K] row-major (token t's x at x + t*K); y is [batch * rows].
// Same row_dot / nl as k_matvec: results bit-identical per token.
__global__ void k_matvec_batch(int type, const uint8_t* w, int64_t row_bytes, int K, int rows,
                               const float* x, float* y, int batch, int nl) {
    Q4_DYN_SMEM(float, xs);
    const int t = blockIdx.y;
    xload(xs, x + (size_t)t * K, K);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rpw = 32 / nl, rpb = (blockDim.x >> 5) * rpw;
    const int r0 = blockIdx.x * rpb + warp * rpw;
    if (r0 >= rows) return;
    const int r = r0 + lane / nl, sub = lane & (nl - 1);
    float s = 0.0f;
    if (r < rows) s = row_dot(type, w + (int64_t)r * row_bytes, K, xs, sub, nl);
    for (int off = nl >> 1; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (sub == 0 && r < rows) y[(size_t)t * rows + r] = s;
}

// ------------------------------------------------------------------ GEMM a tile (prefill)
// Y[t][r] = sum_k W[r][k] * X[t][k]. Stesso layout di k_matvec_batch: x[t*K + k], y[t*rows + r].
// Tile = kGemmBR righe di W x kGemmBT token, K a slab da 32. A ogni slab i pesi della tile vengono dequantizzati UNA volta
// in shared (float) e riusati da tutti i token; ogni thread tiene un micro-tile 4x4 in registri.
// Richiede: K % 32 == 0 (K % 256 == 0 per i K-quant), x allineato a 16 byte.
// Il mapping di calcolo (tx/ty) richiede blockDim.x == kGemmThreads; dequant e load di X sono a passo blockDim.
// Ogni uscita e' una singola catena di somme in ordine di k fisso: indipendente da T e dalla posizione nella tile.
constexpr int kGemmBR = 64, kGemmBT = 64, kGemmKS = 32, kGemmThreads = 256;
constexpr int kGemmLD = kGemmKS + 4;   // pitch shared (float): 36 => LDS.128 senza conflitti di banco
constexpr size_t kGemmSmem = (size_t)(kGemmBR + kGemmBT) * kGemmLD * sizeof(float);

// Dequantizza 8 elementi consecutivi [k0 + 8*part, +8) di una riga (k0 multiplo di 32, part 0..3). Layout = row_dot.
__device__ __forceinline__ void dq8(int type, const uint8_t* row, int k0, int part, float* o) {
    switch (type) {
        case 0: {
            const float* r = (const float*)row + k0 + 8 * part;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = r[i];
            break;
        }
        case 1:
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = h2f(ld16(row + 2 * (k0 + 8 * part + i)));
            break;
        case 30:
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = bf2f(ld16(row + 2 * (k0 + 8 * part + i)));
            break;
        case 8: {   // Q8_0: lo slab e' esattamente un blocco
            const uint8_t* p = row + (size_t)(k0 >> 5) * 34;
            const float d = h2f(ld16(p));
            const int8_t* q = (const int8_t*)(p + 2) + 8 * part;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = d * (float)q[i];
            break;
        }
        case 20: {  // IQ4_NL: elementi 0..15 = nibble basso dei byte 0..15, 16..31 = nibble alto
            const uint8_t* p = row + (size_t)(k0 >> 5) * 18;
            const float d = h2f(ld16(p));
            const uint8_t* q = p + 2 + 8 * (part & 1);
            const int sh = (part >> 1) * 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = d * (float)kIq4[(q[i] >> sh) & 0xF];
            break;
        }
        case 12:
        case 13: {  // Q4_K / Q5_K: slab = meta' (hf) di un gruppo da 64 (j)
            const int b = k0 >> 8, e = k0 & 255, j = e >> 6, hf = (e >> 5) & 1;
            const uint8_t* p = row + (size_t)b * (type == 12 ? 144 : 176);
            const float d = h2f(ld16(p)), mn = h2f(ld16(p + 2));
            uint8_t sc, mm;
            scale_min(2 * j + hf, p + 4, &sc, &mm);
            const float ds = d * (float)sc, dm = mn * (float)mm;
            if (type == 12) {
                const uint8_t* q = p + 16 + j * 32 + 8 * part;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[i] = ds * (float)((q[i] >> (4 * hf)) & 0xF) - dm;
            } else {
                const uint8_t* ql = p + 48 + j * 32 + 8 * part;
                const uint8_t* qh = p + 16 + 8 * part;
                const unsigned hb = 1u << (2 * j + hf);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    o[i] = ds * (float)(((ql[i] >> (4 * hf)) & 0xF) + ((qh[i] & hb) ? 16 : 0)) - dm;
            }
            break;
        }
        case 14: {  // Q6_K: slab = chunk c (0..3) da 32 della meta' nn (0..1) del blocco
            const int b = k0 >> 8, e = k0 & 255, nn = e >> 7, c = (e >> 5) & 3;
            const uint8_t* p = row + (size_t)b * 210;
            const float d = h2f(ld16(p + 208));
            const uint8_t* ql = p + nn * 64 + (c & 1) * 32 + 8 * part;
            const uint8_t* qh = p + 128 + nn * 32 + 8 * part;
            const int8_t* sc = (const int8_t*)(p + 192 + nn * 8);
            const float ds = d * (float)sc[(part >> 1) + 2 * c];
            const int sh = (c >> 1) * 4, hs = 2 * c;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q = (int)(((ql[i] >> sh) & 0xF) | (((qh[i] >> hs) & 3) << 4)) - 32;
                o[i] = ds * (float)q;
            }
            break;
        }
        default:
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = 0.0f;
            break;
    }
}

// grid = (ceil(T/kGemmBT), ceil(rows/kGemmBR)): i blocchi dello stesso gruppo di righe sono adiacenti => W resta in L2.
// block = kGemmThreads. smem dinamica = kGemmSmem.
__global__ void k_gemm_batch(int type, const uint8_t* w, int64_t row_bytes, int K, int rows,
                             const float* x, float* y, int T) {
    Q4_DYN_SMEM(float, sm);
    float* Ws = sm;                        // [kGemmBR][kGemmLD]  pesi dequantizzati
    float* Xs = sm + kGemmBR * kGemmLD;    // [kGemmBT][kGemmLD]  attivazioni
    const int tid = threadIdx.x;
    const int t0 = blockIdx.x * kGemmBT, r0 = blockIdx.y * kGemmBR;
    const int tx = tid & 15, ty = tid >> 4;   // tx -> righe (tx + 16*i), ty -> token (ty + 16*j)

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kGemmKS) {
        // 1) pesi: 4 thread per riga, 8 elementi ciascuno
        for (int idx = tid; idx < kGemmBR * 4; idx += blockDim.x) {
            const int dr = idx >> 2, dp = idx & 3;
            float v[8];
            if (r0 + dr < rows) {
                dq8(type, w + (int64_t)(r0 + dr) * row_bytes, k0, dp, v);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.0f;
            }
            F4 a, b;
            a.v[0] = v[0]; a.v[1] = v[1]; a.v[2] = v[2]; a.v[3] = v[3];
            b.v[0] = v[4]; b.v[1] = v[5]; b.v[2] = v[6]; b.v[3] = v[7];
            F4* d4 = (F4*)(Ws + dr * kGemmLD + 8 * dp);
            d4[0] = a;
            d4[1] = b;
        }
        // 2) attivazioni: 8 float4 per token
        for (int idx = tid; idx < kGemmBT * (kGemmKS / 4); idx += blockDim.x) {
            const int tl = idx >> 3, f = idx & 7;
            F4 v;
            if (t0 + tl < T) {
                v = *(const F4*)(x + (size_t)(t0 + tl) * K + k0 + 4 * f);
            } else {
                v.v[0] = v.v[1] = v.v[2] = v.v[3] = 0.0f;
            }
            *(F4*)(Xs + tl * kGemmLD + 4 * f) = v;
        }
        __syncthreads();
        // 3) micro-tile 4x4
#pragma unroll
        for (int kk = 0; kk < kGemmKS; kk += 4) {
            F4 a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = *(const F4*)(Ws + (tx + 16 * i) * kGemmLD + kk);
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = *(const F4*)(Xs + (ty + 16 * j) * kGemmLD + kk);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[i][j] += a[i].v[k] * b[j].v[k];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + tx + 16 * i;
        if (r < rows) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + ty + 16 * j;
                if (t < T) y[(size_t)t * rows + r] = acc[i][j];
            }
        }
    }
}

// esperti: tabelle di puntatori per esperto (device o host mappato). grid = (ceil(FF/rpb), K_sel)
__global__ void k_moe_gate_up(int tg, int tu, const uint8_t* const* gtab, const uint8_t* const* utab, const int* ids,
                              int K, int FF, int64_t rbg, int64_t rbu, const float* x, float* h, int nl) {
    Q4_DYN_SMEM(float, xs);
    xload(xs, x, K);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rpw = 32 / nl, rpb = (blockDim.x >> 5) * rpw;
    const int r0 = blockIdx.x * rpb + warp * rpw;
    if (r0 >= FF) return;
    const int r = r0 + lane / nl, sub = lane & (nl - 1);
    const int slot = blockIdx.y, e = ids[slot];
    float g = 0.0f, u = 0.0f;
    if (r < FF) {
        g = row_dot(tg, gtab[e] + (int64_t)r * rbg, K, xs, sub, nl);
        u = row_dot(tu, utab[e] + (int64_t)r * rbu, K, xs, sub, nl);
    }
    for (int off = nl >> 1; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, off);
        u += __shfl_xor_sync(0xffffffffu, u, off);
    }
    if (sub == 0 && r < FF) h[(size_t)slot * FF + r] = silu(g) * u;
}
__global__ void k_moe_down(int td, const uint8_t* const* dtab, const int* ids, int FF, int E, int64_t rbd, const float* h,
                           float* o, int nl) {
    Q4_DYN_SMEM(float, xs);
    const int slot = blockIdx.y;
    xload(xs, h + (size_t)slot * FF, FF);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rpw = 32 / nl, rpb = (blockDim.x >> 5) * rpw;
    const int r0 = blockIdx.x * rpb + warp * rpw;
    if (r0 >= E) return;
    const int r = r0 + lane / nl, sub = lane & (nl - 1);
    const int e = ids[slot];
    float s = 0.0f;
    if (r < E) s = row_dot(td, dtab[e] + (int64_t)r * rbd, FF, xs, sub, nl);
    for (int off = nl >> 1; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (sub == 0 && r < E) o[(size_t)slot * E + r] = s;
}
__global__ void k_moe_combine(const float* o, const float* wts, const float* osh, const float* sg, float* out, int E, int K) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    float a = 0.0f;
    for (int i = 0; i < K; ++i) a += wts[i] * o[(size_t)i * E + d];
    out[d] = a + osh[d] * sigm(sg[0]);
}
__global__ void k_silu_mul(float* g, const float* u, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = silu(g[i]) * u[i];
}

// ================================================================
// Batched MoE prefill: asse Z = token del chunk.
// IDs e weights hanno stride NL*K tra token consecutivi.
// ================================================================

__global__ void k_moe_gate_up_batch(
    int tg, int tu,
    const uint8_t* const* gtab,
    const uint8_t* const* utab,
    const int* ids, int ids_stride,
    int E, int FF,
    int64_t rbg, int64_t rbu,
    const float* x, float* h, int nl)
{
    Q4_DYN_SMEM(float, xs);

    const int t = blockIdx.z;
    xload(xs, x + (size_t)t * E, E);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int rpw = 32 / nl;
    const int rpb = (blockDim.x >> 5) * rpw;
    const int r0 = blockIdx.x * rpb + warp * rpw;

    if (r0 >= FF) return;

    const int r = r0 + lane / nl;
    const int sub = lane & (nl - 1);
    const int slot = blockIdx.y;
    const int e = ids[(size_t)t * ids_stride + slot];

    float g = 0.0f, u = 0.0f;

    if (r < FF) {
        g = row_dot(tg, gtab[e] + (int64_t)r * rbg, E, xs, sub, nl);
        u = row_dot(tu, utab[e] + (int64_t)r * rbu, E, xs, sub, nl);
    }

    for (int off = nl >> 1; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, off);
        u += __shfl_xor_sync(0xffffffffu, u, off);
    }

    if (sub == 0 && r < FF) {
        h[((size_t)t * gridDim.y + slot) * FF + r] = silu(g) * u;
    }
}

__global__ void k_moe_down_batch(
    int td,
    const uint8_t* const* dtab,
    const int* ids, int ids_stride,
    int FF, int E, int64_t rbd,
    const float* h, float* o, int nl)
{
    Q4_DYN_SMEM(float, xs);

    const int t = blockIdx.z;
    const int slot = blockIdx.y;
    const size_t selected = (size_t)gridDim.y;

    xload(xs, h + ((size_t)t * selected + slot) * FF, FF);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int rpw = 32 / nl;
    const int rpb = (blockDim.x >> 5) * rpw;
    const int r0 = blockIdx.x * rpb + warp * rpw;

    if (r0 >= E) return;

    const int r = r0 + lane / nl;
    const int sub = lane & (nl - 1);
    const int e = ids[(size_t)t * ids_stride + slot];

    float s = 0.0f;
    if (r < E)
        s = row_dot(td, dtab[e] + (int64_t)r * rbd, FF, xs, sub, nl);

    for (int off = nl >> 1; off > 0; off >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, off);

    if (sub == 0 && r < E)
        o[((size_t)t * selected + slot) * E + r] = s;
}


// Down projection + weighted combine + shared expert: un kernel per token.
__global__ void k_moe_down_combine_batch(
    int td,
    const uint8_t* const* dtab,
    const int* ids, int ids_stride,
    const float* wts, int wts_stride,
    int FF, int E, int K, int64_t rbd,
    const float* h, const float* osh, const float* sg,
    float* out, int nl)
{
    Q4_DYN_SMEM(float, xs);

    const int t = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int rpw = 32 / nl;
    const int rpb = (blockDim.x >> 5) * rpw;
    const int r0 = blockIdx.x * rpb + warp * rpw;

    if (r0 >= E) return;

    const int r = r0 + lane / nl;
    const int sub = lane & (nl - 1);

    float acc = 0.0f;

    for (int slot = 0; slot < K; ++slot) {
        const int e = ids[(size_t)t * ids_stride + slot];

        xload(xs, h + ((size_t)t * K + slot) * FF, FF);
        __syncthreads();

        float v = 0.0f;
        if (r < E)
            v = row_dot(td, dtab[e] + (int64_t)r * rbd,
                        FF, xs, sub, nl);

        for (int off = nl >> 1; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);

        if (sub == 0)
            acc += wts[(size_t)t * wts_stride + slot] * v;
    }

    if (sub == 0 && r < E) {
        out[(size_t)t * E + r] =
            acc + osh[(size_t)t * E + r] * sigm(sg[t]);
    }
}

__global__ void k_silu_mul_batch(float* g, const float* u, int n)
{
    const int t = blockIdx.z;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const size_t p = (size_t)t * n + i;
        g[p] = silu(g[p]) * u[p];
    }
}

__global__ void k_shared_gate_up_batch(
    int tg, int tu,
    const uint8_t* wg, const uint8_t* wu,
    int E, int FS, int64_t rbg, int64_t rbu,
    const float* x, float* g, float* u, int nl)
{
    Q4_DYN_SMEM(float, xs);

    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int rpw = 32 / nl;
    const int rpb = (blockDim.x >> 5) * rpw;
    const int r = blockIdx.x * rpb + warp * rpw + lane / nl;
    const int sub = lane & (nl - 1);

    if (r >= FS) return;

    xload(xs, x + (size_t)t * E, E);
    __syncthreads();

    float gv = row_dot(tg, wg + (int64_t)r * rbg,
                       E, xs, sub, nl);
    float uv = row_dot(tu, wu + (int64_t)r * rbu,
                       E, xs, sub, nl);

    for (int off = nl >> 1; off > 0; off >>= 1) {
        gv += __shfl_xor_sync(0xffffffffu, gv, off);
        uv += __shfl_xor_sync(0xffffffffu, uv, off);
    }

    if (sub == 0) {
        g[(size_t)t * FS + r] = gv;
        u[(size_t)t * FS + r] = uv;
    }
}


__global__ void k_moe_combine_batch(
    const float* o,
    const float* wts, int wts_stride,
    const float* osh, const float* sg,
    float* out, int E, int K)
{
    const int t = blockIdx.z;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;

    const float* ot = o + (size_t)t * K * E;
    const float* wt = wts + (size_t)t * wts_stride;

    float a = 0.0f;
    for (int i = 0; i < K; ++i)
        a += wt[i] * ot[(size_t)i * E + d];

    out[(size_t)t * E + d] =
        a + osh[(size_t)t * E + d] * sigm(sg[t]);
}



// router: softmax su NE logits, top-K (spareggio: indice minore), pesi normalizzati. 1 blocco. smem: NE + 96 float
__global__ void k_router_topk(const float* logits, int NE, int K, int* ids, float* wts) {
    Q4_DYN_SMEM(float, sm);
    float* p = sm;
    float* shv = sm + NE;
    int* shi = (int*)(sm + NE + 32);
    float* red = sm + NE + 64;
    const int tid = threadIdx.x, bd = blockDim.x;
    float mx = -1e30f;
    for (int i = tid; i < NE; i += bd) { p[i] = logits[i]; mx = fmaxf(mx, p[i]); }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int i = tid; i < NE; i += bd) { p[i] = expf(p[i] - mx); sum += p[i]; }
    sum = block_sum(sum, red);
    const float inv = 1.0f / sum;
    for (int i = tid; i < NE; i += bd) p[i] *= inv;
    __syncthreads();
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int bi = 0x7fffffff;
        for (int i = tid; i < NE; i += bd)
            if (p[i] > bv || (p[i] == bv && i < bi)) { bv = p[i]; bi = i; }
        block_argmax(bv, bi, shv, shi);
        if (tid == 0) { ids[k] = bi; wts[k] = bv; p[bi] = -1.0f; }
        __syncthreads();
    }
    if (tid == 0) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += wts[k];
        s = fmaxf(s, 6.103515625e-5f);
        for (int k = 0; k < K; ++k) wts[k] /= s;
    }
}


// Router top-k batch: un blocco CUDA per token.
// logits [batch][NE]
// ids/wts [token][layer][K], con stride tra token = NL*K.
__global__ void k_router_topk_batch(
    const float* logits, int NE, int K,
    int* ids, float* wts, int stride, int batch
) {
    const int t = blockIdx.x;
    if (t >= batch) return;

    Q4_DYN_SMEM(float, sm);
    float* p = sm;
    float* shv = sm + NE;
    int* shi = (int*)(sm + NE + 32);
    float* red = sm + NE + 64;

    const int tid = threadIdx.x, bd = blockDim.x;
    const float* lg = logits + (size_t)t * NE;
    int* idt = ids + (size_t)t * stride;
    float* wt = wts + (size_t)t * stride;

    float mx = -1e30f;
    for (int i = tid; i < NE; i += bd) {
        p[i] = lg[i];
        mx = fmaxf(mx, p[i]);
    }
    mx = block_max(mx, red);

    float sum = 0.0f;
    for (int i = tid; i < NE; i += bd) {
        p[i] = expf(p[i] - mx);
        sum += p[i];
    }
    sum = block_sum(sum, red);
    const float inv = 1.0f / sum;

    for (int i = tid; i < NE; i += bd) p[i] *= inv;
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int bi = 0x7fffffff;

        for (int i = tid; i < NE; i += bd) {
            if (p[i] > bv || (p[i] == bv && i < bi)) {
                bv = p[i];
                bi = i;
            }
        }

        block_argmax(bv, bi, shv, shi);

        if (tid == 0) {
            idt[k] = bi;
            wt[k] = bv;
            p[bi] = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += wt[k];
        s = fmaxf(s, 6.103515625e-5f);
        for (int k = 0; k < K; ++k) wt[k] /= s;
    }
}

// ------------------------------------------------------------------ norme
// grid = gruppi; y = x / sqrt(mean(x^2) + eps) * w[g * w_stride + i]   (w opzionale). In-place consentito. smem: kRed
__global__ void k_rmsnorm_g(const float* x, const float* w, float* y, int n, int w_stride, float eps) {
    Q4_DYN_SMEM(float, sh);
    const int g = blockIdx.x;
    const float* xg = x + (size_t)g * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum(ss, sh);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[(size_t)g * n + i] = xg[i] * inv * (w ? w[(size_t)g * w_stride + i] : 1.0f);
}
// y = x / sqrt(sum(x^2) + eps) per gruppo (l2 norm del delta rule)
__global__ void k_l2norm_g(const float* x, float* y, int n, float eps) {
    Q4_DYN_SMEM(float, sh);
    const int g = blockIdx.x;
    const float* xg = x + (size_t)g * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum(ss, sh);
    const float inv = 1.0f / sqrtf(ss + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t)g * n + i] = xg[i] * inv;
}

// ------------------------------------------------------------------ hyper-connections
__global__ void k_bcast(const float* emb, float* res, int E, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E * hc) res[i] = emb[i % E];
}
// li[0:n_lo] -> lo = silu(li/hc);  li[n_lo:n_lo+n_inj] -> inj = li/hc
__global__ void k_hc_lo(const float* li, float* lo, float* inj, int n_lo, int n_inj, float inv_hc) {
    for (int i = threadIdx.x; i < n_lo + n_inj; i += blockDim.x) {
        const float v = li[i] * inv_hc;
        if (i < n_lo) lo[i] = silu(v);
        else inj[i - n_lo] = v;
    }
}
__global__ void k_hc_mix(const float* xn, const float* gate, float* cur, int E, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) a += xn[(size_t)s * E + d] * sigm(gate[(size_t)s * E + d]);
    cur[d] = a * (1.0f / (float)hc);
}
__global__ void k_hc_combine(float* res, const float* blk, const float* inj, int E, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    for (int s = 0; s < hc; ++s) res[(size_t)s * E + d] += 2.0f * sigm(inj[s]) * blk[d];
}

// ------------------------------------------------------------------ DeltaNet
__global__ void k_dn_gates(const float* ba, const float* dt_bias, const float* ssm_a, float* beta, float* g, int nv) {
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        beta[i] = sigm(ba[i]);
        const float a = ba[nv + i] + dt_bias[i];
        g[i] = (a > 20.0f ? a : logf(1.0f + expf(a))) * ssm_a[i];
    }
}
// conv causale depthwise + silu; stato = ultime kc-1 colonne PRE-conv, layout [(kc-1)][conv_dim]
__global__ void k_dn_conv(const float* qkv, const float* cw, float* st, float* out, int conv_dim, int kc) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float a = 0.0f;
    for (int i = 0; i < kc - 1; ++i) a += cw[(size_t)ch * kc + i] * st[(size_t)i * conv_dim + ch];
    a += cw[(size_t)ch * kc + (kc - 1)] * qkv[ch];
    out[ch] = silu(a);
    for (int i = 0; i + 1 < kc - 1; ++i) st[(size_t)i * conv_dim + ch] = st[(size_t)(i + 1) * conv_dim + ch];
    st[(size_t)(kc - 2) * conv_dim + ch] = qkv[ch];
}
// regola delta. grid = (ceil(S/rpb), nv), rpb = blockDim/32: un WARP per riga j dello stato S[hv][j][:], le lane scorrono i
// (accessi contigui = coalescenti), kv e output con riduzione di warp. smem: 2*S float
__global__ void k_dn_recur(float* S_state, const float* conv, const float* g, const float* beta, float* o, int nk, int S,
                           int key_dim) {
    Q4_DYN_SMEM(float, sm);
    float* qs = sm;
    float* ks = sm + S;
    const int hv = blockIdx.y, kh = hv % nk;
    const float* qd = conv + (size_t)kh * S;
    const float* kd = conv + key_dim + (size_t)kh * S;
    const float* vd = conv + 2 * key_dim + (size_t)hv * S;
    for (int i = threadIdx.x; i < S; i += blockDim.x) { qs[i] = qd[i]; ks[i] = kd[i]; }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    if (j >= S) return;
    const float decay = expf(g[hv]), bt = beta[hv], qscale = 1.0f / sqrtf((float)S);
    float* row = S_state + ((size_t)hv * S + j) * S;
    float kv = 0.0f;
    for (int i = lane; i < S; i += 32) {
        const float r = row[i] * decay;
        row[i] = r;
        kv += r * ks[i];
    }
    kv = warp_sum(kv);
    const float d = (vd[j] - kv) * bt;
    float a = 0.0f;
    for (int i = lane; i < S; i += 32) {
        const float r = row[i] + d * ks[i];
        row[i] = r;
        a += r * qs[i];
    }
    a = warp_sum(a);
    if (lane == 0) o[(size_t)hv * S + j] = a * qscale;
}
// rmsnorm per head * ssm_norm * sigmoid(z)
__global__ void k_dn_norm(const float* o, const float* z, const float* w, float* fin, int S, float eps) {
    Q4_DYN_SMEM(float, sh);
    const int hv = blockIdx.x;
    const float* oh = o + (size_t)hv * S;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) ss += oh[i] * oh[i];
    ss = block_sum(ss, sh);
    const float inv = 1.0f / sqrtf(ss / (float)S + eps);
    for (int j = threadIdx.x; j < S; j += blockDim.x) fin[(size_t)hv * S + j] = oh[j] * inv * w[j] * sigm(z[(size_t)hv * S + j]);
}

// ------------------------------------------------------------------ full attention
// grid = nh + nkv. Blocchi < nh: query (norm, rope, copia del gate). Altri: key (norm, rope -> cache) e value (-> cache).
// smem: (Dh + 32) float
__global__ void k_attn_prep(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                            float* q_out, float* gate_out, float* kcache, float* vcache, int nh, int Dh, int kvd, int rd,
                            int pos_arg, const int* dpos, float base, float eps) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;   // dpos != nullptr: modalita' graph (pos aggiornato in memoria device)
    float* vec = sm;
    float* red = sm + Dh;
    const int b = blockIdx.x;
    const float* src;
    const float* w;
    float* dst;
    if (b < nh) {
        src = qf + (size_t)b * 2 * Dh;
        w = qnw;
        dst = q_out + (size_t)b * Dh;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) gate_out[(size_t)b * Dh + d] = src[Dh + d];
    } else {
        const int kh = b - nh;
        src = kraw + (size_t)kh * Dh;
        w = knw;
        dst = kcache + (size_t)pos * kvd + (size_t)kh * Dh;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) vcache[(size_t)pos * kvd + (size_t)kh * Dh + d] = vraw[(size_t)kh * Dh + d];
    }
    float ss = 0.0f;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) ss += src[d] * src[d];
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / (float)Dh + eps);
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = src[d] * inv * w[d];
    __syncthreads();
    const int half = rd / 2;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        if (d < half) {
            const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
            const float c = cosf(th), s = sinf(th);
            dst[d] = vec[d] * c - vec[d + half] * s;
        } else if (d < rd) {
            const int i = d - half;
            const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
            const float c = cosf(th), s = sinf(th);
            dst[d] = vec[i] * s + vec[d] * c;
        } else {
            dst[d] = vec[d];
        }
    }
}
// decode di un token contro la cache [0..pos]. grid = nh. smem: scap + Dh + 32 float, con scap >= pos+1
// (senza graph scap = pos+1; con graph scap = limite del bucket di lunghezza, fisso per tutto il graph)

// constexpr int kAttnTile = 1024;   // punteggi per tile in shared (4 KB)
constexpr int kAttnChunk = 512;   // token per blocco nello split-K

// grid = (nh, ns). Ogni blocco fa l'attention su un chunk di token e scrive (max, somma, acc) parziali. smem: chunk + Dh + 32 float
__global__ void k_attn_part(const float* q, const float* kcache, const float* vcache, float* pm, float* pl, float* pacc,
                            int nh, int nkv, int Dh, int kvd, int pos_arg, const int* dpos, int ns, float scale) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;
    float* sc = sm;
    float* qs = sm + kAttnChunk;
    float* red = qs + Dh;
    const int h = blockIdx.x, s = blockIdx.y, kh = h / (nh / nkv);
    const int t0 = s * kAttnChunk;
    const size_t o = (size_t)h * ns + s;
    if (t0 > pos) {   // chunk vuoto (uniforme per tutto il blocco)
        if (threadIdx.x == 0) { pm[o] = -1e30f; pl[o] = 0.0f; }
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) pacc[o * Dh + d] = 0.0f;
        return;
    }
    const int n = (pos + 1 - t0 < kAttnChunk) ? (pos + 1 - t0) : kAttnChunk;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) qs[d] = q[(size_t)h * Dh + d];
    __syncthreads();
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float* kt = kcache + (size_t)(t0 + i) * kvd + (size_t)kh * Dh;
        float a = 0.0f;
        for (int d = 0; d < Dh; ++d) a += qs[d] * kt[d];
        sc[i] = a * scale;
        mx = fmaxf(mx, sc[i]);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { sc[i] = expf(sc[i] - mx); sum += sc[i]; }
    sum = block_sum(sum, red);
    __syncthreads();
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float a = 0.0f;
        for (int t = 0; t < n; ++t) a += sc[t] * vcache[(size_t)(t0 + t) * kvd + (size_t)kh * Dh + d];
        pacc[o * Dh + d] = a;
    }
    if (threadIdx.x == 0) { pm[o] = mx; pl[o] = sum; }
}

// come k_attn_part ma con la cache quantizzata Q8
__global__ void k_attn_part_q8(const float* q, const uint8_t* kq, const uint8_t* vq, float* pm, float* pl, float* pacc,
                               int nh, int nkv, int Dh, int pos_arg, const int* dpos, int ns, float scale, int seg) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;
    float* sc = sm;
    float* qs = sm + kAttnChunk;
    float* red = qs + Dh;
    const int h = blockIdx.x, s = blockIdx.y, kh = h / (nh / nkv);
    const int t0 = s * kAttnChunk;
    const size_t o = (size_t)h * ns + s;
    if (t0 > pos) {
        if (threadIdx.x == 0) { pm[o] = -1e30f; pl[o] = 0.0f; }
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) pacc[o * Dh + d] = 0.0f;
        return;
    }
    const int n = (pos + 1 - t0 < kAttnChunk) ? (pos + 1 - t0) : kAttnChunk;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) qs[d] = q[(size_t)h * Dh + d];
    __syncthreads();
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const uint8_t* kseg = kq + ((size_t)(t0 + i) * nkv + kh) * seg;
        const float ks = *(const float*)kseg;
        const int8_t* k8 = (const int8_t*)(kseg + 4);
        float a = 0.0f;
        for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)k8[d] * ks);
        sc[i] = a * scale;
        mx = fmaxf(mx, sc[i]);
    }
    mx = block_max(mx, red);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { sc[i] = expf(sc[i] - mx); sum += sc[i]; }
    sum = block_sum(sum, red);
    __syncthreads();
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float a = 0.0f;
        for (int t = 0; t < n; ++t) {
            const uint8_t* vseg = vq + ((size_t)(t0 + t) * nkv + kh) * seg;
            const float vs = *(const float*)vseg;
            const int8_t* v8 = (const int8_t*)(vseg + 4);
            a += sc[t] * ((float)v8[d] * vs);
        }
        pacc[o * Dh + d] = a;
    }
    if (threadIdx.x == 0) { pm[o] = mx; pl[o] = sum; }
}

// grid = nh. Combina i parziali di tutti i chunk. smem: ns + 32 float
__global__ void k_attn_comb(const float* pm, const float* pl, const float* pacc, const float* gate, float* out, int Dh, int ns) {
    Q4_DYN_SMEM(float, sm);
    float* w = sm;
    float* red = sm + ns;
    const int h = blockIdx.x;
    float mx = -1e30f;
    for (int s = threadIdx.x; s < ns; s += blockDim.x) mx = fmaxf(mx, pm[(size_t)h * ns + s]);
    mx = block_max(mx, red);
    float l = 0.0f;
    for (int s = threadIdx.x; s < ns; s += blockDim.x) {
        const size_t o = (size_t)h * ns + s;
        const float e = expf(pm[o] - mx);
        w[s] = e;
        l += pl[o] * e;
    }
    l = block_sum(l, red);
    __syncthreads();
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < ns; ++s) a += pacc[((size_t)h * ns + s) * Dh + d] * w[s];
        out[(size_t)h * Dh + d] = a / l * sigm(gate[(size_t)h * Dh + d]);
    }
}

// grid = nh. smem: tile + 2*Dh + 32 float. Softmax online (running max/sum), nessun limite su pos.
__global__ void k_attn_decode(const float* q, const float* kcache, const float* vcache, const float* gate, float* out,
                              int nh, int nkv, int Dh, int kvd, int pos_arg, const int* dpos, int tile, float scale) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;
    float* sc  = sm;            // [tile]
    float* qs  = sm + tile;     // [Dh]
    float* acc = qs + Dh;       // [Dh]
    float* red = acc + Dh;      // [32]
    const int h = blockIdx.x, kh = h / (nh / nkv);
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) { qs[d] = q[(size_t)h * Dh + d]; acc[d] = 0.0f; }
    __syncthreads();
    float m_run = -1e30f, l_run = 0.0f;   // uguali in tutti i thread (block_max/block_sum fanno broadcast)
    for (int t0 = 0; t0 <= pos; t0 += tile) {
        const int n = (pos + 1 - t0 < tile) ? (pos + 1 - t0) : tile;//const int n = min(tile, pos + 1 - t0);
        float mx = -1e30f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float* kt = kcache + (size_t)(t0 + i) * kvd + (size_t)kh * Dh;
            float a = 0.0f;
            for (int d = 0; d < Dh; ++d) a += qs[d] * kt[d];
            sc[i] = a * scale;
            mx = fmaxf(mx, sc[i]);
        }
        mx = block_max(mx, red);
        const float m_new = fmaxf(m_run, mx);
        const float corr = expf(m_run - m_new);
        float sum = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) { sc[i] = expf(sc[i] - m_new); sum += sc[i]; }
        sum = block_sum(sum, red);
        __syncthreads();
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            float a = acc[d] * corr;
            for (int t = 0; t < n; ++t) a += sc[t] * vcache[(size_t)(t0 + t) * kvd + (size_t)kh * Dh + d];
            acc[d] = a;
        }
        l_run = l_run * corr + sum;
        m_run = m_new;
        __syncthreads();
    }
    const float inv = 1.0f / l_run;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x)
        out[(size_t)h * Dh + d] = acc[d] * inv * sigm(gate[(size_t)h * Dh + d]);
}
// ------------------------------------------------------------------ KV quantizzato (Q8 per segment)
// Format per segment di SEG=Dh float: [float scale][int8 qs[SEG]] -> SEG+4 byte. scale = amax/127.
// Quantizza SEG floati (src) a dst; red: >=32 float di scratch. ALL the threadi computes the same amax.
__device__ void quant_seg(const float* src, uint8_t* dst, float* red, int SEG) {
    float amax = 0.0f;
    for (int i = threadIdx.x; i < SEG; i += blockDim.x) amax = fmaxf(amax, fabsf(src[i]));
    amax = block_max(amax, red);
    const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
    if (threadIdx.x == 0) { float* sf = (float*)dst; *sf = scale; }
    int8_t* qs = (int8_t*)(dst + 4);
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
        for (int i = threadIdx.x; i < SEG; i += blockDim.x) {
            float v = src[i] * inv;
            int q = (int)rintf(v);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            qs[i] = (int8_t)q;
        }
    } else {
        for (int i = threadIdx.x; i < SEG; i += blockDim.x) qs[i] = 0;
    }
}
// prep di KV quantizzato: grid = nh + nkv. Blocchi < nh: query (identico a k_attn_prep). Others: key (norm, rope ->
// quantize a kq) e value (vraw -> quantize a vq). smem: 2*Dh + 32 float (vec, vbuf, red).
__global__ void k_attn_prep_q8(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                               float* q_out, float* gate_out, uint8_t* kq, uint8_t* vq, int nh, int Dh, int kvd, int rd,
                               int pos_arg, const int* dpos, float base, float eps, int nkv, int seg) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;
    float* vec = sm;
    float* vbuf = sm + Dh;
    float* red = sm + 2 * Dh;
    const int b = blockIdx.x;
    const float* src;
    const float* w;
    if (b < nh) {
        src = qf + (size_t)b * 2 * Dh;
        w = qnw;
        float* dst = q_out + (size_t)b * Dh;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) gate_out[(size_t)b * Dh + d] = src[Dh + d];
        float ss = 0.0f;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) ss += src[d] * src[d];
        ss = block_sum(ss, red);
        const float inv = 1.0f / sqrtf(ss / (float)Dh + eps);
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = src[d] * inv * w[d];
        __syncthreads();
        const int half = rd / 2;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            if (d < half) {
                const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
                const float c = cosf(th), s = sinf(th);
                dst[d] = vec[d] * c - vec[d + half] * s;
            } else if (d < rd) {
                const int i = d - half;
                const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
                const float c = cosf(th), s = sinf(th);
                dst[d] = vec[i] * s + vec[d] * c;
            } else {
                dst[d] = vec[d];
            }
        }
        return;
    }
    const int kh = b - nh;
    // key: norm + rope -> vec, poi roped a vbuf (separate buffer: rope reads vec[d+half]), poi quantize a kq
    src = kraw + (size_t)kh * Dh;
    w = knw;
    {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) ss += src[d] * src[d];
        ss = block_sum(ss, red);
        const float inv = 1.0f / sqrtf(ss / (float)Dh + eps);
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = src[d] * inv * w[d];
    }
    __syncthreads();
    {
        const int half = rd / 2;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            if (d < half) {
                const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
                const float c = cosf(th), s = sinf(th);
                vbuf[d] = vec[d] * c - vec[d + half] * s;
            } else if (d < rd) {
                const int i = d - half;
                const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
                const float c = cosf(th), s = sinf(th);
                vbuf[d] = vec[i] * s + vec[d] * c;
            } else {
                vbuf[d] = vec[d];
            }
        }
    }
    __syncthreads();
    quant_seg(vbuf, kq + (size_t)(pos * nkv + kh) * seg, red, Dh);
    // value: vraw -> vec -> quantize a vq
    const float* vr = vraw + (size_t)kh * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = vr[d];
    __syncthreads();
    quant_seg(vec, vq + (size_t)(pos * nkv + kh) * seg, red, Dh);
}
// decode di un token against the quantized cache [0..pos]. grid = nh. smem: scap + Dh + 32 float.
// decode di un token contro la cache quantizzata [0..pos]. grid = nh.
// smem: tile + 2*Dh + 32 float. Softmax online: nessun limite su pos.
__global__ void k_attn_decode_q8(const float* q, const uint8_t* kq, const uint8_t* vq, const float* gate, float* out,
                                 int nh, int nkv, int Dh, int kvd, int pos_arg, const int* dpos, int tile, float scale,
                                 int seg) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;
    float* sc  = sm;            // [tile]
    float* qs  = sm + tile;     // [Dh]
    float* acc = qs + Dh;       // [Dh]
    float* red = acc + Dh;      // [32]
    const int h = blockIdx.x, kh = h / (nh / nkv);
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) { qs[d] = q[(size_t)h * Dh + d]; acc[d] = 0.0f; }
    __syncthreads();
    float m_run = -1e30f, l_run = 0.0f;   // identici in tutti i thread (block_max/block_sum fanno broadcast)
    for (int t0 = 0; t0 <= pos; t0 += tile) {
        const int n = (pos + 1 - t0 < tile) ? (pos + 1 - t0) : tile;
        float mx = -1e30f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint8_t* kseg = kq + ((size_t)(t0 + i) * nkv + kh) * seg;
            const float ks = *(const float*)kseg;
            const int8_t* k8 = (const int8_t*)(kseg + 4);
            float a = 0.0f;
            for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)k8[d] * ks);
            sc[i] = a * scale;
            mx = fmaxf(mx, sc[i]);
        }
        mx = block_max(mx, red);
        const float m_new = fmaxf(m_run, mx);
        const float corr = expf(m_run - m_new);
        float sum = 0.0f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) { sc[i] = expf(sc[i] - m_new); sum += sc[i]; }
        sum = block_sum(sum, red);
        __syncthreads();
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            float a = acc[d] * corr;
            for (int t = 0; t < n; ++t) {
                const uint8_t* vseg = vq + ((size_t)(t0 + t) * nkv + kh) * seg;
                const float vs = *(const float*)vseg;
                const int8_t* v8 = (const int8_t*)(vseg + 4);
                a += sc[t] * ((float)v8[d] * vs);
            }
            acc[d] = a;
        }
        l_run = l_run * corr + sum;
        m_run = m_new;
        __syncthreads();
    }
    const float inv = 1.0f / l_run;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x)
        out[(size_t)h * Dh + d] = acc[d] * inv * sigm(gate[(size_t)h * Dh + d]);
}
// ------------------------------------------------------------------ QSA indexer (stage 1: score only)
// Semantica letta da ref/qwen4exp.cpp build_qsa_sel. idx_dim = indexer_head_size (128), n_idx_h = indexer_n_head (4),
// kpool = indexer_kpool (4). Pooling PRECEDE norm e rope: la raw key ne get ne norm ne rope; la pooled key
// get mean over kpool raw, RMS-norm (idx_k_norm), rope at the position of the FIRST member of the block.
// q = idx_q_proj.cur -> per head RMS-norm (idx_q_norm) -> rope at the token position.
// score[p] = sum_h relu(q_h . pooled_p) * 1/sqrt(idx_dim), causally masked (a pool is visible if its first
// member position <= pos; the partial tail pool is handled by the caller, not here).

// norm + rope of the indexer query: grid = n_idx_h. Each block rmsnorms one idx_dim head then ropes at pos.
// smem: idx_dim + 32 float.
__global__ void k_idx_q(const float* qraw, const float* qn, float* q, int pos_arg, const int* dpos,
                        float base, float eps, int D, int rd) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;
    float* vec = sm;
    float* red = sm + D;
    const int h = blockIdx.x;
    const float* src = qraw + (size_t)h * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += src[d] * src[d];
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) vec[d] = src[d] * inv * qn[d];
    __syncthreads();
    {
        const int half = rd / 2;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = vec[d];
            if (d < half) {
                const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
                v = vec[d] * cosf(th) - vec[d + half] * sinf(th);
            } else if (d < rd) {
                const int i = d - half;
                const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
                v = vec[i] * sinf(th) + vec[d] * cosf(th);
            }
            q[(size_t)h * D + d] = v;
        }
    }
}

// build one pooled key: grid = number of pools to (re)build this step (0 or 1 for decode). blockIdx = pool index p.
// mean of the kpool raw keys in raw_cache[p*kpool .. p*kpool+kpool), RMS-norm (kn), rope at pos = p*kpool.
// smem: D + D + 32 float (acc, tmp, red).
__global__ void k_idx_pool(const float* raw_cache, const float* kn, float* pooled, int p0,
                           float base, float eps, int D, int rd, int kpool) {
    Q4_DYN_SMEM(float, sm);
    float* acc = sm;
    float* tmp = sm + D;
    float* red = sm + 2 * D;
    const int p = p0 + blockIdx.x;
    const int pos = p * kpool;   // position of the first member
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc[d] = 0.0f;
    __syncthreads();
    for (int m = 0; m < kpool; ++m) {
        const float* src = raw_cache + (size_t)(p * kpool + m) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) acc[d] += src[d];
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc[d] /= (float)kpool;
    __syncthreads();
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += acc[d] * acc[d];
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) tmp[d] = acc[d] * inv * kn[d];
    __syncthreads();
    {
        const int half = rd / 2;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = tmp[d];
            if (d < half) {
                const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
                v = tmp[d] * cosf(th) - tmp[d + half] * sinf(th);
            } else if (d < rd) {
                const int i = d - half;
                const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
                v = tmp[i] * sinf(th) + tmp[d] * cosf(th);
            }
            pooled[(size_t)p * D + d] = v;
        }
    }
}

// score of every pool against the query: grid = n_pool. score[p] = sum_h relu(q_h . pooled_p) * scale.
// a pool is causally visible when its first member (p*kpool) <= pos; invisible -> -inf (matches the reference
// rectified-sum: a visible score is >= 0, an invisible one is -inf). smem: D + 32 float.
__global__ void k_idx_score(const float* q, const float* pooled, float* score, int pos_arg, const int* dpos,
                            int n_idx_h, int D, int kpool, float scale) {
    Q4_DYN_SMEM(float, sm);
    const int pos = dpos ? *dpos : pos_arg;
    float* red = sm;
    const int p = blockIdx.x;
    if (p * kpool > pos) { if (threadIdx.x == 0) score[p] = -INFINITY; return; }
    const float* pp = pooled + (size_t)p * D;
    float acc = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = q + (size_t)h * D;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dot += qh[d] * pp[d];
        dot = block_sum(dot, red);
        acc += fmaxf(dot, 0.0f);
    }
    if (threadIdx.x == 0) score[p] = acc * scale;
}

// ------------------------------------------------------------------ PLE
// grid = hc stream. gated[s] = value * sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6))), sc = <norm(key[s]), norm(res[s])> / sqrt(E)
__global__ void k_ple_gate(const float* key, const float* value, const float* res, const float* nk, const float* nq,
                           float* gated, int E, float eps) {
    Q4_DYN_SMEM(float, sh);
    const int s = blockIdx.x;
    const float* kk = key + (size_t)s * E;
    const float* rr = res + (size_t)s * E;
    float a = 0.0f, b = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x) { a += kk[d] * kk[d]; b += rr[d] * rr[d]; }
    a = block_sum(a, sh);
    b = block_sum(b, sh);
    const float ik = 1.0f / sqrtf(a / (float)E + eps), iq = 1.0f / sqrtf(b / (float)E + eps);
    float dot = 0.0f;
    for (int d = threadIdx.x; d < E; d += blockDim.x)
        dot += (kk[d] * ik * nk[(size_t)s * E + d]) * (rr[d] * iq * nq[(size_t)s * E + d]);
    dot = block_sum(dot, sh);
    const float sc = dot / sqrtf((float)E);
    const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float gate = sigm(sgn * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    for (int d = threadIdx.x; d < E; d += blockDim.x) gated[(size_t)s * E + d] = value[d] * gate;
}
// conv depthwise causale (kernel kern, dilatazione dil) con anello di L = (kern-1)*dil colonne; t = posizione
__global__ void k_ple_conv(const float* norm, const float* cw, float* ring, float* out, int HC, int kern, int dil, int L, int t_arg,
                           const int* dpos) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= HC) return;
    const int t = dpos ? *dpos : t_arg;
    float a = 0.0f;
    for (int k = 0; k < kern; ++k) {
        float x;
        if (k == kern - 1) {
            x = norm[ch];
        } else {
            const int tt = t - (kern - 1 - k) * dil;
            x = ring[(size_t)(((tt % L) + L) % L) * HC + ch];
        }
        a += cw[(size_t)ch * kern + k] * x;
    }
    out[ch] = silu(a);
    ring[(size_t)(t % L) * HC + ch] = norm[ch];
}
__global__ void k_add2(float* r, const float* a, const float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] += a[i] + b[i];
}

// ------------------------------------------------------------------ MTP
// out[s * 2E + i] = (i < E) ? en[i] : hn[s * E + (i - E)]   -> per ogni stream s il vettore [e_norm ; h_norm_s] per eh_proj
__global__ void k_mtp_cat(const float* en, const float* hn, float* out, int E, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * E * hc) return;
    const int s = i / (2 * E), j = i % (2 * E);
    out[i] = j < E ? en[j] : hn[(size_t)s * E + (j - E)];
}


// ================================================================== PREFILL PARALLELO SUI TOKEN
// Versioni "batched" dei kernel per-token usati da prefill(): un solo lancio per chunk (blockIdx.y / grid.x = token t).
// Ogni (t, gruppo) esegue ESATTAMENTE la stessa aritmetica del kernel per-token corrispondente (stesso ordine di somma):
// i risultati sono bit-identici al percorso vecchio, tranne l'attention (softmax online, vedi k_attn_pf).
// Abilitati da prefill() con Q4_PF_HC / Q4_PF_DN / Q4_PF_ATT (default 1); 0 = percorso per-token originale.

// ---- Stadio 1: hyper-connections / norme. Layout token-major: res/xn/gate [T][hc*E], cur/blk [T][E], inj [T][hc]
// grid = (groups, T). x,y: [T][groups*n]. Come k_rmsnorm_g per ogni (t, g).
__global__ void k_rmsnorm_gb(const float* x, const float* w, float* y, int n, int w_stride, float eps) {
    Q4_DYN_SMEM(float, sh);
    const int g = blockIdx.x;
    const size_t base = ((size_t)blockIdx.y * gridDim.x + g) * n;
    const float* xg = x + base;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum(ss, sh);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[base + i] = xg[i] * inv * (w ? w[(size_t)g * w_stride + i] : 1.0f);
}
// grid = T. Come k_hc_lo per token: li [T][n_lo+n_inj] -> lo [T][n_lo], inj [T][n_inj]
__global__ void k_hc_lo_b(const float* li, float* lo, float* inj, int n_lo, int n_inj, float inv_hc) {
    const size_t t = blockIdx.x;
    const float* l = li + t * (size_t)(n_lo + n_inj);
    float* o = lo + t * (size_t)n_lo;
    float* j = inj + t * (size_t)n_inj;
    for (int i = threadIdx.x; i < n_lo + n_inj; i += blockDim.x) {
        const float v = l[i] * inv_hc;
        if (i < n_lo) o[i] = silu(v);
        else j[i - n_lo] = v;
    }
}
// grid = (cdiv(E, blockDim), T). Come k_hc_mix per token.
__global__ void k_hc_mix_b(const float* xn, const float* gate, float* cur, int E, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    const size_t t = blockIdx.y;
    const float* x = xn + t * (size_t)hc * E;
    const float* gt = gate + t * (size_t)hc * E;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) a += x[(size_t)s * E + d] * sigm(gt[(size_t)s * E + d]);
    cur[t * (size_t)E + d] = a * (1.0f / (float)hc);
}
// grid = (cdiv(E, blockDim), T). Come k_hc_combine per token: res [T][hc*E] += 2*sigm(inj[t][s]) * blk[t][d]
__global__ void k_hc_combine_b(float* res, const float* blk, const float* inj, int E, int hc) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    const size_t t = blockIdx.y;
    float* r = res + t * (size_t)hc * E;
    const float b = blk[t * (size_t)E + d];
    const float* ij = inj + t * (size_t)hc;
    for (int s = 0; s < hc; ++s) r[(size_t)s * E + d] += 2.0f * sigm(ij[s]) * b;
}
// grid = (cdiv(E*hc, blockDim), T). res [T][hc*E] = emb [T][E] replicato hc volte.
__global__ void k_bcast_b(const float* emb, float* res, int E, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E * hc) return;
    const size_t t = blockIdx.y;
    res[t * (size_t)E * hc + i] = emb[t * (size_t)E + (i % E)];
}

// ---- Stadio 2: DeltaNet su un chunk di T token
// grid = T. Come k_dn_gates per token: ba [T][2nv] -> beta,g [T][nv]
__global__ void k_dn_gates_b(const float* ba, const float* dt_bias, const float* ssm_a, float* beta, float* g, int nv) {
    const size_t t = blockIdx.x;
    const float* b = ba + t * (size_t)2 * nv;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        beta[t * nv + i] = sigm(b[i]);
        const float a = b[nv + i] + dt_bias[i];
        g[t * nv + i] = (a > 20.0f ? a : logf(1.0f + expf(a))) * ssm_a[i];
    }
}
// Conv causale depthwise + silu su T token. Un thread per canale scorre i token in ordine con la finestra (kc-1 colonne
// PRE-conv) in registri: stessa somma di k_dn_conv (colonne vecchie in ordine crescente, poi quella corrente), poi
// riscrive lo stato. Richiede kc-1 <= 7. qkv: [T][qkv_stride] (si usano i primi conv_dim), out: [T][conv_dim].
__global__ void k_dn_conv_b(const float* qkv, const float* cw, float* st, float* out, int conv_dim, int kc, int T, int qkv_stride) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    float w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = (i < kc - 1) ? st[(size_t)i * conv_dim + ch] : 0.0f;
    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = (i < kc - 1) ? cw[(size_t)ch * kc + i] : 0.0f;
    const float clast = cw[(size_t)ch * kc + (kc - 1)];
    for (int t = 0; t < T; ++t) {
        const float x = qkv[(size_t)t * qkv_stride + ch];
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (i < kc - 1) a += c[i] * w[i];
        a += clast * x;
        out[(size_t)t * conv_dim + ch] = silu(a);
#pragma unroll
        for (int i = 0; i < 7; ++i) if (i < kc - 1) w[i] = (i + 1 < kc - 1) ? w[i + 1] : x;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < kc - 1) st[(size_t)i * conv_dim + ch] = w[i];
}
// grid = (groups, T). Come k_l2norm_g per token; x/y: token t a partire da x + t*stride (in-place ok)
__global__ void k_l2norm_gb(const float* x, float* y, int n, float eps, int stride) {
    Q4_DYN_SMEM(float, sh);
    const size_t off = (size_t)blockIdx.y * stride + (size_t)blockIdx.x * n;
    const float* xg = x + off;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    ss = block_sum(ss, sh);
    const float inv = 1.0f / sqrtf(ss + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[off + i] = xg[i] * inv;
}
// Regola delta per T token consecutivi in UN lancio. Le righe j dello stato S[hv][j][:] sono indipendenti tra loro:
// ogni warp ne possiede una (S/32 elementi per lane, in registri) e la porta avanti per tutti i T token, senza barriere
// e senza rileggere/riscrivere lo stato dalla memoria a ogni token. Stesso ordine di somma di k_dn_recur (lane stride 32,
// poi warp_sum). grid = (ceil(S/(blockDim/32)), nv). Richiede S%32==0 e S<=256. conv: [T][conv_stride], g/beta: [T][nv],
// o: [T][o_stride] (o_stride = nv*S).
constexpr int kDnMaxM = 8;
__global__ void k_dn_recur_seq(float* S_state, const float* conv, const float* g, const float* beta, float* o, int nk, int S,
                               int key_dim, int T, int conv_stride, int nv, int o_stride) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int hv = blockIdx.y, kh = hv % nk;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    if (j >= S) return;   // uniforme per warp
    const int nm = S >> 5;
    float* row = S_state + ((size_t)hv * S + j) * S;
    float r[kDnMaxM];
#pragma unroll
    for (int m = 0; m < kDnMaxM; ++m) r[m] = (m < nm) ? row[lane + 32 * m] : 0.0f;
    const float qscale = 1.0f / sqrtf((float)S);
    for (int t = 0; t < T; ++t) {
        const float* cv = conv + (size_t)t * conv_stride;
        const float* qd = cv + (size_t)kh * S;
        const float* kd = cv + key_dim + (size_t)kh * S;
        const float* vd = cv + 2 * key_dim + (size_t)hv * S;
        const float decay = expf(g[(size_t)t * nv + hv]), bt = beta[(size_t)t * nv + hv];
        float kv = 0.0f;
#pragma unroll
        for (int m = 0; m < kDnMaxM; ++m) {
            if (m < nm) {
                const float rr = r[m] * decay;
                r[m] = rr;
                kv += rr * kd[lane + 32 * m];
            }
        }
        kv = warp_sum(kv);
        const float d = (vd[j] - kv) * bt;
        float a = 0.0f;
#pragma unroll
        for (int m = 0; m < kDnMaxM; ++m) {
            if (m < nm) {
                const float rr = r[m] + d * kd[lane + 32 * m];
                r[m] = rr;
                a += rr * qd[lane + 32 * m];
            }
        }
        a = warp_sum(a);
        if (lane == 0) o[(size_t)t * o_stride + (size_t)hv * S + j] = a * qscale;
    }
#pragma unroll
    for (int m = 0; m < kDnMaxM; ++m) if (m < nm) row[lane + 32 * m] = r[m];
}
// grid = (nv, T). Come k_dn_norm per token: o [T][o_stride], z [T][z_stride] (z gia' offsettato), fin [T][o_stride]
__global__ void k_dn_norm_b(const float* o, const float* z, const float* w, float* fin, int S, float eps, int o_stride, int z_stride) {
    Q4_DYN_SMEM(float, sh);
    const int hv = blockIdx.x;
    const size_t t = blockIdx.y;
    const float* oh = o + t * o_stride + (size_t)hv * S;
    const float* zh = z + t * z_stride + (size_t)hv * S;
    float* fh = fin + t * o_stride + (size_t)hv * S;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) ss += oh[i] * oh[i];
    ss = block_sum(ss, sh);
    const float inv = 1.0f / sqrtf(ss / (float)S + eps);
    for (int j = threadIdx.x; j < S; j += blockDim.x) fh[j] = oh[j] * inv * w[j] * sigm(zh[j]);
}

// ---- Stadio 3: full attention su un chunk
// prep batched (F32): grid = (nh + nkv, T). Come k_attn_prep al token t (posizione pos0 + t). qf [T][2*nh*Dh], kraw/vraw
// [T][kvd], q_out/gate_out [T][nh*Dh]. smem: (Dh + 32) float
__global__ void k_attn_prep_b(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                              float* q_out, float* gate_out, float* kcache, float* vcache, int nh, int Dh, int kvd, int rd,
                              int pos0, float base, float eps) {
    Q4_DYN_SMEM(float, sm);
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    qf += (size_t)t * 2 * nh * Dh;
    kraw += (size_t)t * kvd;
    vraw += (size_t)t * kvd;
    q_out += (size_t)t * nh * Dh;
    gate_out += (size_t)t * nh * Dh;
    float* vec = sm;
    float* red = sm + Dh;
    const int b = blockIdx.x;
    const float* src;
    const float* w;
    float* dst;
    if (b < nh) {
        src = qf + (size_t)b * 2 * Dh;
        w = qnw;
        dst = q_out + (size_t)b * Dh;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) gate_out[(size_t)b * Dh + d] = src[Dh + d];
    } else {
        const int kh = b - nh;
        src = kraw + (size_t)kh * Dh;
        w = knw;
        dst = kcache + (size_t)pos * kvd + (size_t)kh * Dh;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) vcache[(size_t)pos * kvd + (size_t)kh * Dh + d] = vraw[(size_t)kh * Dh + d];
    }
    float ss = 0.0f;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) ss += src[d] * src[d];
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / (float)Dh + eps);
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = src[d] * inv * w[d];
    __syncthreads();
    const int half = rd / 2;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        if (d < half) {
            const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
            const float c = cosf(th), s = sinf(th);
            dst[d] = vec[d] * c - vec[d + half] * s;
        } else if (d < rd) {
            const int i = d - half;
            const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
            const float c = cosf(th), s = sinf(th);
            dst[d] = vec[i] * s + vec[d] * c;
        } else {
            dst[d] = vec[d];
        }
    }
}
// prep batched (KV Q8): come k_attn_prep_q8 al token t. smem: 2*Dh + 32 float
__global__ void k_attn_prep_q8_b(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                                 float* q_out, float* gate_out, uint8_t* kq, uint8_t* vq, int nh, int Dh, int kvd, int rd,
                                 int pos0, float base, float eps, int nkv, int seg) {
    Q4_DYN_SMEM(float, sm);
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    qf += (size_t)t * 2 * nh * Dh;
    kraw += (size_t)t * kvd;
    vraw += (size_t)t * kvd;
    q_out += (size_t)t * nh * Dh;
    gate_out += (size_t)t * nh * Dh;
    float* vec = sm;
    float* vbuf = sm + Dh;
    float* red = sm + 2 * Dh;
    const int b = blockIdx.x;
    const float* src;
    const float* w;
    if (b < nh) {
        src = qf + (size_t)b * 2 * Dh;
        w = qnw;
        float* dst = q_out + (size_t)b * Dh;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) gate_out[(size_t)b * Dh + d] = src[Dh + d];
        float ss = 0.0f;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) ss += src[d] * src[d];
        ss = block_sum(ss, red);
        const float inv = 1.0f / sqrtf(ss / (float)Dh + eps);
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = src[d] * inv * w[d];
        __syncthreads();
        const int half = rd / 2;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            if (d < half) {
                const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
                const float c = cosf(th), s = sinf(th);
                dst[d] = vec[d] * c - vec[d + half] * s;
            } else if (d < rd) {
                const int i = d - half;
                const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
                const float c = cosf(th), s = sinf(th);
                dst[d] = vec[i] * s + vec[d] * c;
            } else {
                dst[d] = vec[d];
            }
        }
        return;
    }
    const int kh = b - nh;
    src = kraw + (size_t)kh * Dh;
    w = knw;
    {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) ss += src[d] * src[d];
        ss = block_sum(ss, red);
        const float inv = 1.0f / sqrtf(ss / (float)Dh + eps);
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = src[d] * inv * w[d];
    }
    __syncthreads();
    {
        const int half = rd / 2;
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            if (d < half) {
                const float th = (float)pos * powf(base, -2.0f * (float)d / (float)rd);
                const float c = cosf(th), s = sinf(th);
                vbuf[d] = vec[d] * c - vec[d + half] * s;
            } else if (d < rd) {
                const int i = d - half;
                const float th = (float)pos * powf(base, -2.0f * (float)i / (float)rd);
                const float c = cosf(th), s = sinf(th);
                vbuf[d] = vec[i] * s + vec[d] * c;
            } else {
                vbuf[d] = vec[d];
            }
        }
    }
    __syncthreads();
    quant_seg(vbuf, kq + ((size_t)pos * nkv + kh) * seg, red, Dh);
    const float* vr = vraw + (size_t)kh * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = vr[d];
    __syncthreads();
    quant_seg(vec, vq + ((size_t)pos * nkv + kh) * seg, red, Dh);
}

// Attention causale di prefill, tutti i token del chunk in un lancio. Un blocco = (kv-head, token): le G = nh/nkv teste
// query che condividono quel kv-head (GQA) leggono ogni riga K/V UNA volta sola (convertita una volta) invece di G volte.
// Softmax online (max/somma correnti per testa), nessuno scratch split-K per token. Token t -> posizione pos0 + t, vede le
// chiavi [0..pos0+t]. Richiede G<=kMaxG, Dh%4==0. q/gate/out: [T][nh*Dh]; la testa h = kh*G + g.
// grid = (nkv, T). smem: G*(tile + 2*Dh) + 32 float.
constexpr int kMaxG = 8;
__global__ void k_attn_pf(const float* q, const float* kcache, const float* vcache, const float* gate, float* out,
                          int nh, int nkv, int Dh, int kvd, int pos0, int tile, float scale) {
    Q4_DYN_SMEM(float, sm);
    const int G = nh / nkv;
    const int kh = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    float* sc = sm;               // [G][tile]
    float* qs = sm + G * tile;    // [G][Dh]
    float* acc = qs + G * Dh;     // [G][Dh]
    float* red = acc + G * Dh;    // [32]
    const size_t tok = (size_t)t * nh * Dh;
    for (int i = threadIdx.x; i < G * Dh; i += blockDim.x) { qs[i] = q[tok + (size_t)kh * G * Dh + i]; acc[i] = 0.0f; }
    __syncthreads();
    float m_run[kMaxG], l_run[kMaxG];
#pragma unroll
    for (int g = 0; g < kMaxG; ++g) { m_run[g] = -1e30f; l_run[g] = 0.0f; }
    for (int t0 = 0; t0 <= pos; t0 += tile) {
        const int n = (pos + 1 - t0 < tile) ? (pos + 1 - t0) : tile;
        float mx[kMaxG];
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) mx[g] = -1e30f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float4* kt4 = (const float4*)(kcache + (size_t)(t0 + i) * kvd + (size_t)kh * Dh);
            float a[kMaxG];
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) a[g] = 0.0f;
            for (int d4 = 0; d4 < (Dh >> 2); ++d4) {
                const float4 kv4 = kt4[d4];
                const float kvv[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int g = 0; g < kMaxG; ++g)
                        if (g < G) a[g] += qs[g * Dh + 4 * d4 + k] * kvv[k];
                }
            }
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) {
                if (g < G) {
                    const float s = a[g] * scale;
                    sc[g * tile + i] = s;
                    mx[g] = fmaxf(mx[g], s);
                }
            }
        }
        float m_new[kMaxG], corr[kMaxG], sum[kMaxG];
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
            sum[g] = 0.0f;
            if (g < G) {
                mx[g] = block_max(mx[g], red);
                m_new[g] = fmaxf(m_run[g], mx[g]);
                corr[g] = expf(m_run[g] - m_new[g]);
            } else {
                m_new[g] = 0.0f; corr[g] = 0.0f;
            }
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) {
                if (g < G) {
                    const float e = expf(sc[g * tile + i] - m_new[g]);
                    sc[g * tile + i] = e;
                    sum[g] += e;
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) if (g < G) sum[g] = block_sum(sum[g], red);
        __syncthreads();
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            float a[kMaxG];
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) a[g] = (g < G) ? acc[g * Dh + d] * corr[g] : 0.0f;
            for (int j = 0; j < n; ++j) {
                const float v = vcache[(size_t)(t0 + j) * kvd + (size_t)kh * Dh + d];
#pragma unroll
                for (int g = 0; g < kMaxG; ++g) if (g < G) a[g] += sc[g * tile + j] * v;
            }
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) if (g < G) acc[g * Dh + d] = a[g];
        }
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) if (g < G) { l_run[g] = l_run[g] * corr[g] + sum[g]; m_run[g] = m_new[g]; }
        __syncthreads();
    }
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
            if (g < G) {
                const size_t o = tok + (size_t)(kh * G + g) * Dh + d;
                out[o] = acc[g * Dh + d] * (1.0f / l_run[g]) * sigm(gate[o]);
            }
        }
    }
}
// come k_attn_pf con la cache quantizzata Q8 (seg = Dh + 4 byte: [float scale][int8 q[Dh]]). Richiede seg%4==0.
__global__ void k_attn_pf_q8(const float* q, const uint8_t* kq, const uint8_t* vq, const float* gate, float* out,
                             int nh, int nkv, int Dh, int pos0, int tile, float scale, int seg) {
    Q4_DYN_SMEM(float, sm);
    const int G = nh / nkv;
    const int kh = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    float* sc = sm;
    float* qs = sm + G * tile;
    float* acc = qs + G * Dh;
    float* red = acc + G * Dh;
    const size_t tok = (size_t)t * nh * Dh;
    for (int i = threadIdx.x; i < G * Dh; i += blockDim.x) { qs[i] = q[tok + (size_t)kh * G * Dh + i]; acc[i] = 0.0f; }
    __syncthreads();
    float m_run[kMaxG], l_run[kMaxG];
#pragma unroll
    for (int g = 0; g < kMaxG; ++g) { m_run[g] = -1e30f; l_run[g] = 0.0f; }
    for (int t0 = 0; t0 <= pos; t0 += tile) {
        const int n = (pos + 1 - t0 < tile) ? (pos + 1 - t0) : tile;
        float mx[kMaxG];
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) mx[g] = -1e30f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint8_t* kseg = kq + ((size_t)(t0 + i) * nkv + kh) * seg;
            const float ks = *(const float*)kseg;
            const int* k4 = (const int*)(kseg + 4);
            float a[kMaxG];
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) a[g] = 0.0f;
            for (int d4 = 0; d4 < (Dh >> 2); ++d4) {
                const int wq = k4[d4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float kvv = (float)(int8_t)(wq >> (8 * k)) * ks;
#pragma unroll
                    for (int g = 0; g < kMaxG; ++g)
                        if (g < G) a[g] += qs[g * Dh + 4 * d4 + k] * kvv;
                }
            }
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) {
                if (g < G) {
                    const float s = a[g] * scale;
                    sc[g * tile + i] = s;
                    mx[g] = fmaxf(mx[g], s);
                }
            }
        }
        float m_new[kMaxG], corr[kMaxG], sum[kMaxG];
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
            sum[g] = 0.0f;
            if (g < G) {
                mx[g] = block_max(mx[g], red);
                m_new[g] = fmaxf(m_run[g], mx[g]);
                corr[g] = expf(m_run[g] - m_new[g]);
            } else {
                m_new[g] = 0.0f; corr[g] = 0.0f;
            }
        }
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) {
                if (g < G) {
                    const float e = expf(sc[g * tile + i] - m_new[g]);
                    sc[g * tile + i] = e;
                    sum[g] += e;
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) if (g < G) sum[g] = block_sum(sum[g], red);
        __syncthreads();
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            float a[kMaxG];
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) a[g] = (g < G) ? acc[g * Dh + d] * corr[g] : 0.0f;
            for (int j = 0; j < n; ++j) {
                const uint8_t* vseg = vq + ((size_t)(t0 + j) * nkv + kh) * seg;
                const float vs = *(const float*)vseg;
                const float v = (float)((const int8_t*)(vseg + 4))[d] * vs;
#pragma unroll
                for (int g = 0; g < kMaxG; ++g) if (g < G) a[g] += sc[g * tile + j] * v;
            }
#pragma unroll
            for (int g = 0; g < kMaxG; ++g) if (g < G) acc[g * Dh + d] = a[g];
        }
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) if (g < G) { l_run[g] = l_run[g] * corr[g] + sum[g]; m_run[g] = m_new[g]; }
        __syncthreads();
    }
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
#pragma unroll
        for (int g = 0; g < kMaxG; ++g) {
            if (g < G) {
                const size_t o = tok + (size_t)(kh * G + g) * Dh + d;
                out[o] = acc[g * Dh + d] * (1.0f / l_run[g]) * sigm(gate[o]);
            }
        }
    }
}
}  // namespace gk

// ====================================================================== host
namespace gdet {
struct Dev {
    uint8_t* p = nullptr;
    int type = 0, K = 0;
    int64_t rows = 0, rb = 0;
};

inline unsigned cdiv(int64_t a, int64_t b) { return (unsigned)((a + b - 1) / b); }
// byte di shared per x con padding (4 float ogni 32, piu' margine)
inline size_t xs_bytes(int K) { return (size_t)(K + ((K >> 5) << 2) + 16) * sizeof(float); }
// unita' di lavoro per riga (stessa suddivisione di row_dot) e lane per riga: potenza di 2 <= unita', max 32
inline int work_units(int type, int K) {
    switch (type) {
        case 8: case 20: return K / 32;
        case 12: case 13: return (K / 256) * 4;
        case 14: return (K / 256) * 2;
        default: return K;
    }
}
// Q4_NL_THRESH: con >= soglia unita' per riga si usa il warp intero (comportamento originale); 1<<30 = sempre
inline int nl_thresh() {
    static const int t = [] { const char* e = getenv("Q4_NL_THRESH"); return e ? atoi(e) : 16; }();
    return t;
}
inline int pick_nl(int type, int K) {
    const int u = work_units(type, K);
    if (u >= nl_thresh()) return 32;
    int nl = 32;
    while (nl > 1 && nl > u) nl >>= 1;
    return nl;
}
// Q4_MV_MINBLK: numero minimo di blocchi per una matvec (default 0 = sempre il blocco massimo: i blocchi piccoli
// sono risultati PIU' LENTI, 115 -> 97 tok/s con 256).
// Riduce il blocco (maxblk, maxblk/2, ... fino a 64 thread) finche' la griglia ha almeno MINBLK blocchi.
inline int mv_minblk() {
    static const int t = [] { const char* e = getenv("Q4_MV_MINBLK"); return e ? atoi(e) : 0; }();
    return t;
}
inline int mv_block(int64_t rows, int nl, int maxblk) {
    const int mb = mv_minblk();
    int blk = maxblk;
    if (mb > 0)
        while (blk > 64 && (int64_t)cdiv(rows, (blk / 32) * (32 / nl)) < mb) blk >>= 1;
    return blk;
}
}  // namespace gdet
using gdet::Dev;
using gdet::cdiv;
using gdet::pick_nl;
using gdet::xs_bytes;
using gdet::mv_block;

struct GpuForward::Impl {
    const Model& m;
    const Hparams& h;
    int max_ctx, pos = 0;
    int E, HC, kc, key_dim, val_dim, conv_dim, qh, kvd;

    // memoria
    std::vector<void*> dev_allocs;       // da liberare con dfree
    // libera un blocco e lo toglie da dev_allocs (altrimenti il distruttore fa double free)
    void release(void* ptr) {
        if (!ptr) return;
        dev_allocs.erase(std::remove(dev_allocs.begin(), dev_allocs.end(), ptr), dev_allocs.end());
        dfree(ptr);
    }
    std::vector<void*> host_allocs;      // da liberare con hostfree
    size_t dense_bytes = 0, exp_dev_bytes = 0, exp_host_bytes = 0, kv_host_bytes = 0, kv_q8_bytes = 0;
    int n_res = 0, n_spill = 0;
    bool kv_host = false;   // KV cache (kcache/vcache) in host pinned RAM (zero-copy) statt VRAM
    bool kv_q8 = false;     // KV cache quantizzato Q8 per segment (head_dim): 1 float scale + int8 per element
    double expert_vram_gb = -1.0;  // stored for runtime rebalance
    int kv_seg = 0;         // byte di un segment = head_dim + 4
    std::vector<uint8_t*> kq8, vq8;   // per layer full: [max_ctx * n_head_kv * kv_seg]
    // QSA indexer caches (only for full-attention layers):
    //   idx_raw[il]: [max_ctx * idx_dim] raw indexer key per token (no norm, no rope).
    //   idx_pool[il]: [ceil(max_ctx/kpool) * idx_dim] pooled key per block (mean -> norm -> rope at first member).
    std::vector<float*> idx_raw, idx_pool;
    int idx_dim = 0, idx_n_head = 0, idx_kpool = 0, idx_top_k = 0;
    size_t idx_bytes = 0;
    bool qsa_on = false;   // Q4_QSA=1: build the indexer caches and score (stage 1; selection/attention still dense)
    // bulk-upload --mmap: ONE cudaMemcpyAsync of the whole GGUF into a single device buffer, then
    // repoint quantized tensors to it. bulk_dev = device buffers mirroring each mmap (for dev_ptr test).
    // bulk_host_reg = host mmaps registered with cudaHostRegister (need cudaHostUnregister on cleanup).
    bool bulk_vram = false;
    // Q4_DENSE_ON_RAM=1: lae lae pesi densi (non-esperti) del tronco in host pinned RAM (zero-copy
    // via PCIe, UVA alias) statt VRAM. Default 0 = VRAM (behavior atual).
    bool dense_on_ram = false;
    std::vector<std::pair<const uint8_t*, size_t>> bulk_dev;
    std::vector<std::pair<void*, size_t>> bulk_host_reg;
    bool dev_ptr(const void* p) const {
        for (size_t i = 0; i < bulk_dev.size(); ++i) {
            const uintptr_t a = (uintptr_t)bulk_dev[i].first;
            const uintptr_t b = a + bulk_dev[i].second;
            if ((uintptr_t)p >= a && (uintptr_t)p < b) return true;
        }
        return false;
    }

    struct LayerDev {
        float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
        Dev hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
        // deltanet
        Dev qkv_gate, beta_alpha, ssm_out;
        float *conv1d = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
        // attention
        Dev attn_q, attn_k, attn_v, attn_o;
        float *qn = nullptr, *kn = nullptr;
        // QSA indexer (only for full-attention layers)
        Dev idx_q, idx_k;
        float *iqn = nullptr, *ikn = nullptr;
        // ple
        Dev ple_key, ple_value;
        float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr;
        // moe
        Dev gate_inp, gate_shexp, up_shexp, down_shexp, gate_inp_shexp;
        const uint8_t** gtab = nullptr;
        const uint8_t** utab = nullptr;
        const uint8_t** dtab = nullptr;
        int tg = 0, tu = 0, td = 0;
        int64_t rbg = 0, rbu = 0, rbd = 0;
        // expert placement tracking (for runtime rebalance)
        const uint8_t* exp_src[3];       // original GGUF tensor data (source for re-copy)
        int64_t exp_per[3];              // bytes per expert per tensor
        uint8_t* exp_dev[3];             // current device block (nullptr if none)
        uint8_t* exp_host[3];            // current host pinned block (nullptr if none)
        std::vector<uint8_t> exp_slot[3]; // 1=device, 0=host per expert
        // MTP (solo blocco n_layer)
        Dev eh_proj, hh_down, hh_up;
        float *enorm = nullptr, *hnorm = nullptr, *hh_norm = nullptr;
    };
    std::vector<LayerDev> ld;
    Dev out_down, out_up, out_w;
    float* out_hc_norm = nullptr;

    // stati
    std::vector<float*> st_conv, st_ssm, kcache, vcache;
    float* ple_ring = nullptr;
    float* ple_cw = nullptr;
    int ple_L = 0;
    long long prev1 = -1, prev2 = -1;

    // opzioni (variabili d'ambiente, lette nel costruttore): Q4_FUSE=1 matvec fuse; Q4_GRAPH=1 CUDA graph per bucket di pos.
    // Con Q4_GRAPH nell'emulatore non c'e' cattura: si esegue lo stesso codice (pos da memoria, shared a bucket) in modo diretto.
    bool fuse = false, graph_on = false;
    int* d_pos = nullptr;     // posizione corrente sul device (usata solo con graph_on)
    int scap = 0;             // capacita' (in float) della parte "score" della shared di k_attn_decode
    static constexpr int kBucket = 256;
#ifndef Q4_CUDA_EMU
    cudaStream_t gstream = nullptr;
    std::vector<cudaGraphExec_t> gexec;   // un graph per bucket di lunghezza (pos / kBucket)
#endif

    // scratch device
    float *d_emb, *d_res, *d_xn, *d_li, *d_lo, *d_inj, *d_gate, *d_cur, *d_blk, *d_qkvz, *d_ba, *d_beta, *d_g, *d_conv,
        *d_o, *d_fin, *d_qf, *d_q, *d_gattn, *d_kraw, *d_vraw, *d_att, *d_rl, *d_hgu, *d_oexp, *d_gs, *d_us, *d_osh,
        *d_sg, *d_ple_emb, *d_key, *d_value, *d_gated, *d_norm, *d_convp, *d_logits, *d_wts;
    int* d_ids;
    float *d_pm = nullptr, *d_pl = nullptr, *d_pacc = nullptr;   // parziali dello split-K dell'attention
    int attn_ns = 0;
    // QSA indexer scratch: raw key (idx_dim), query (n_idx_h*idx_dim), score (n_pool_cap).
    float *d_iqraw = nullptr, *d_iq = nullptr, *d_iscore = nullptr;
    std::vector<float> h_emb, h_ple_emb, h_logits, h_wts;
    std::vector<int32_t> h_ids;

    // batched prefill scratch (port from Strata): [chunk_max * size] buffers, allocated lazily
    bool pb_alloc = false;
    int pb_cs = 0;  // chunk size allocated
    float *pb_emb = nullptr, *pb_res = nullptr, *pb_xn = nullptr, *pb_cur = nullptr, *pb_blk = nullptr;
    float *pb_li = nullptr, *pb_lo = nullptr, *pb_inj = nullptr, *pb_gate = nullptr;
    float *pb_qkvz = nullptr, *pb_ba = nullptr, *pb_beta = nullptr, *pb_g = nullptr;
    float *pb_conv = nullptr, *pb_o = nullptr, *pb_fin = nullptr;
    float *pb_qf = nullptr, *pb_q = nullptr, *pb_gattn = nullptr, *pb_kraw = nullptr, *pb_vraw = nullptr, *pb_att = nullptr;
    float *pb_rl = nullptr, *pb_hgu = nullptr, *pb_oexp = nullptr, *pb_gs = nullptr, *pb_us = nullptr, *pb_osh = nullptr, *pb_sg = nullptr;
    float *pb_wts = nullptr;
    int *pb_ids = nullptr;
    float *pb_ple = nullptr;
    // embeddings del WHOLE prompt in VRAM: lae uploadada once (bulk H2D) before the chunk loop,
    // then the chunk loop reads from here. Avoids one H2D sync per chunk.
    float *pb_prompt_emb = nullptr;
    int pb_prompt_n = 0;  // riga de' pb_prompt_emb ([pb_prompt_n * E])

    // MTP (Q4_MTP_GPU=1): il blocco di draft e' il layer di indice n_layer (ld/kcache/vcache/kq8/vq8/d_ids hanno n_layer+1 voci).
    // Usa gli stessi scratch del tronco (d_res ecc.): il residuo del tronco va copiato in d_tres a fine step().
    bool mtp_on = false;
    int mtp_il = -1, mtp_pos = 0;
    float *d_tres = nullptr, *d_men = nullptr, *d_mhn = nullptr, *d_meh = nullptr, *d_mlogits = nullptr;
    std::vector<float> h_tres, h_mlogits;
    // Esegue il blocco di draft. Preserva pos/graph_on/scap del tronco.
    const float* mtp_run(int token, bool want_logits = true) {
        const LayerDev& L = ld[mtp_il];
        if (mtp_pos >= max_ctx) throw std::runtime_error("mtp context full");
        if (token < 0 || token >= h.n_vocab) throw std::runtime_error("mtp token fuori vocabolario");
        const int save_pos = pos, save_scap = scap;
        const bool save_graph = graph_on;
        pos = mtp_pos;               // full_attn/k_attn_prep leggono "pos": qui e' la posizione nella cache di draft
        scap = mtp_pos + 1;
        graph_on = false;            // niente d_pos/graph per il draft (lanci diretti sullo stream di default)
        try {
            dequant_tensor_row(*m.tok_embd, token, h_emb.data());
            h2d(d_emb, h_emb.data(), (size_t)E * sizeof(float));
            Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_emb, L.enorm, d_men, E, 0, h.rms_eps);        // e_norm
            Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_tres, L.hnorm, d_mhn, HC, 0, h.rms_eps);      // h_norm: UNA rms su hc*E
            Q4_LAUNCH(gk::k_mtp_cat, cdiv(2 * E * h.hc, kSmBlock), kSmBlock, 0, d_men, d_mhn, d_meh, E, h.hc);
            for (int s = 0; s < h.hc; ++s) mv(L.eh_proj, d_meh + (size_t)s * 2 * E, d_res + (size_t)s * E, E);   // res[s] = eh_proj @ [e ; h_s]

            hc_mix(L.hc_attn_norm, &L.hc_attn_di, nullptr, L.hc_attn_up, d_cur, d_inj);
            full_attn(mtp_il);
            hc_combine();
            hc_mix(L.hc_ffn_norm, &L.hc_ffn_di, nullptr, L.hc_ffn_up, d_cur, d_inj);
            moe(mtp_il);
            hc_combine();
            // warm-up (want_logits=false): serve solo la K/V del blocco (scritta in full_attn); testa LM e d2h dei logits si saltano
            if (want_logits) {
                hc_mix(L.hh_norm, nullptr, &L.hh_down, L.hh_up, d_cur, nullptr);
                mv(out_w, d_cur, d_mlogits, h.n_vocab);
                d2h(h_mlogits.data(), d_mlogits, (size_t)h.n_vocab * sizeof(float));
            }
        } catch (...) {
            pos = save_pos; scap = save_scap; graph_on = save_graph;
            throw;
        }
        pos = save_pos; scap = save_scap; graph_on = save_graph;
        ++mtp_pos;
        return want_logits ? h_mlogits.data() : nullptr;
    }

    Impl(const Model& mm, int ctx, bool kvh, bool kq8, bool bulk) : m(mm), h(mm.hp), max_ctx(ctx), kv_host(kvh), kv_q8(kq8), bulk_vram(bulk) {}

    // ---------------------------------------------------------------- upload
    float* dalloc_f(size_t n) {
        void* p = dmalloc(n * sizeof(float));
        dzero(p, n * sizeof(float));
        dev_allocs.push_back(p);
        return (float*)p;
    }
    // host pinned + mappata (zero-copy via PCIe): la GPU legge/lae lae memoria RAM con lo
    // same puntatore (UVA). Returne la device pointer; la host pointer e' tracked in host_allocs.
    float* hostalloc_f(size_t n) {
        void* dptr = nullptr;
        void* hp = hostalloc_mapped(n * sizeof(float), &dptr);
        host_allocs.push_back(hp);
        memset(hp, 0, n * sizeof(float));
        return (float*)dptr;
    }
    Dev up(const TensorInfo* t) {
        Dev d;
        // bulk-upload --mmap: la tensor data e' gia' in VRAM (repointed by the single cudaMemcpyAsync).
        // Wrap it directly: no new alloc, no H2D copy.
        if (bulk_vram && dev_ptr(t->data)) {
            d.p = (uint8_t*)t->data;
        } else if (dense_on_ram) {
            // Q4_DENSE_ON_RAM: lae lae pesi densi in host pinned RAM (zero-copy via PCIe, UVA alias).
            // Free VRAM at the cost of PCIe traffic per access.
            void* dptr = nullptr;
            void* hp = hostalloc_mapped(t->nbytes, &dptr);
            host_allocs.push_back(hp);
            memcpy(hp, t->data, t->nbytes);
            dense_bytes += t->nbytes;
            d.p = (uint8_t*)dptr;
        } else {
            void* p = dmalloc(t->nbytes);
            dev_allocs.push_back(p);
            h2d(p, t->data, t->nbytes);
            dense_bytes += t->nbytes;
            d.p = (uint8_t*)p;
        }
        d.type = (int)t->type;
        d.K = (int)t->ne[0];
        d.rows = t->nelems() / t->ne[0];
        d.rb = dtype_row_bytes(t->type, t->ne[0]);
        return d;
    }
    float* upvec(const TensorInfo* t) {   // qualsiasi tipo -> float32 sul device
        std::vector<float> v = load_f32(*t);
        float* p;
        if (dense_on_ram) {
            // Q4_DENSE_ON_RAM: lae lae vec densi in host pinned RAM (zero-copy via PCIe, UVA alias).
            void* dptr = nullptr;
            void* hp = hostalloc_mapped(v.size() * sizeof(float), &dptr);
            host_allocs.push_back(hp);
            memcpy(hp, v.data(), v.size() * sizeof(float));
            dense_bytes += v.size() * sizeof(float);
            p = (float*)dptr;
        } else {
            p = dalloc_f(v.size());
            h2d(p, v.data(), v.size() * sizeof(float));
            dense_bytes += v.size() * sizeof(float);
        }
        return p;
    }

    // ---------------------------------------------------------------- lancio
    void mv(const Dev& w, const float* x, float* y, int64_t rows, int64_t row0 = 0) {
        const int nl = pick_nl(w.type, w.K), blk = mv_block(rows, nl, kMvBlock), rpb = (blk / 32) * (32 / nl);
        Q4_LAUNCH(gk::k_matvec, cdiv(rows, rpb), blk, xs_bytes(w.K), w.type, w.p + row0 * w.rb, w.rb, w.K,
                  (int)rows, x, y, nl);
    }

    // Un gruppo di matvec indipendenti sullo stesso x. Fuse (<=4 segmenti, stesso K) o, altrimenti, lanci separati.
    struct Seg { const Dev* w; float* y; int64_t rows; };
    void mv_group(const Seg* sg, int n, const float* x) {
        bool ok = fuse && n >= 2 && n <= 4;
        for (int i = 1; i < n && ok; ++i) ok = sg[i].w->K == sg[0].w->K;
        if (!ok) {
            for (int i = 0; i < n; ++i) mv(*sg[i].w, x, sg[i].y, sg[i].rows);
            return;
        }
        gk::MvMulti mm;
        memset(&mm, 0, sizeof(mm));
        mm.n = n;
        int blocks = 0;
        for (int i = 0; i < n; ++i) {
            const int nl = pick_nl(sg[i].w->type, sg[i].w->K), rpb = (kMvBlock / 32) * (32 / nl);
            mm.s[i] = gk::MvSeg{sg[i].w->p, sg[i].y, sg[i].w->rb, sg[i].w->type, (int)sg[i].rows, nl, blocks};
            blocks += (int)cdiv(sg[i].rows, rpb);
        }
        const int K = sg[0].w->K;
        Q4_LAUNCH(gk::k_matvec_multi, blocks, kMvBlock, xs_bytes(K), mm, K, x);
    }

    void hc_mix(const float* wn, const Dev* wdi, const Dev* wdown, const Dev& wup, float* cur, float* inj) {
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, d_res, wn, d_xn, E, E, h.rms_eps);
        const int n_inj = wdi ? h.hc : 0;
        mv(wdi ? *wdi : *wdown, d_xn, d_li, h.hc_low_rank + n_inj);
        Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, d_li, d_lo, inj, h.hc_low_rank, n_inj, 1.0f / (float)h.hc);
        mv(wup, d_lo, d_gate, HC);
        Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0, d_xn, d_gate, cur, E, h.hc);
    }
    void hc_combine() {
        Q4_LAUNCH(gk::k_hc_combine, cdiv(E, kSmBlock), kSmBlock, 0, d_res, d_blk, d_inj, E, h.hc);
    }

    void deltanet(int il) {
        const LayerDev& L = ld[il];
        const int S = h.ssm_state, nk = h.ssm_n_group, nv = h.ssm_dt_rank;
        {
            const Seg sg[2] = {{&L.qkv_gate, d_qkvz, conv_dim + val_dim}, {&L.beta_alpha, d_ba, 2 * nv}};
            mv_group(sg, 2, d_cur);
        }
        Q4_LAUNCH(gk::k_dn_gates, 1, kSmBlock, 0, d_ba, L.dt_bias, L.ssm_a, d_beta, d_g, nv);
        Q4_LAUNCH(gk::k_dn_conv, cdiv(conv_dim, kSmBlock), kSmBlock, 0, d_qkvz, L.conv1d, st_conv[il], d_conv, conv_dim, kc);
        Q4_LAUNCH(gk::k_l2norm_g, 2 * nk, kSmBlock, gk::kRed, d_conv, d_conv, S, h.rms_eps);   // q e k sono contigui
        Q4_LAUNCH(gk::k_dn_recur, dim3(cdiv(S, kSmBlock / 32), nv), kSmBlock, (size_t)2 * S * sizeof(float), st_ssm[il], d_conv,
                  d_g, d_beta, d_o, nk, S, key_dim);
        Q4_LAUNCH(gk::k_dn_norm, nv, kSmBlock, gk::kRed, d_o, d_qkvz + conv_dim, L.ssm_norm, d_fin, S, h.rms_eps);
        mv(L.ssm_out, d_fin, d_blk, E);
    }

    // QSA indexer (stage 1: raw key + pooled key + score). Direct exec only (graph_on=false): the pool
    // build and the cache offset depend on the host pos. The selection/attention stay dense (unchanged).
    void qsa_indexer(int il) {
        const LayerDev& L = ld[il];
        const int D = idx_dim, nh_i = idx_n_head, kp = idx_kpool;
        // raw key: project cur and write DIRECTLY into the cache cell (no norm, no rope).
        mv(L.idx_k, d_cur, idx_raw[il] + (size_t)pos * D, D);
        // build the pooled key only when a block of kp cells just completed (pos+1 == multiple of kp).
        if ((pos + 1) % kp == 0) {
            const int p = pos / kp;
            Q4_LAUNCH(gk::k_idx_pool, 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float), idx_raw[il], L.ikn,
                      idx_pool[il], p, h.rope_base, h.rms_eps, D, h.rope_dim, kp);
        }
        // query: project cur into scratch, then per-head RMS-norm + rope at pos.
        mv(L.idx_q, d_cur, d_iqraw, (int64_t)nh_i * D);
        Q4_LAUNCH(gk::k_idx_q, nh_i, kSmBlock, (size_t)(D + 32) * sizeof(float), d_iqraw, L.iqn, d_iq,
                  pos, nullptr, h.rope_base, h.rms_eps, D, h.rope_dim);
        // score of every live pool against the query (causal self-mask inside the kernel).
        const int n_pool = (pos + kp) / kp;   // ceil((pos+1)/kp)
        Q4_LAUNCH(gk::k_idx_score, n_pool, kSmBlock, (size_t)(D + 32) * sizeof(float), d_iq, idx_pool[il],
                  d_iscore, pos, nullptr, nh_i, D, kp, 1.0f / sqrtf((float)D));
    }

    void full_attn(int il) {
        const LayerDev& L = ld[il];
        const int Dh = h.head_dim, nh = h.n_head, nkv = h.n_head_kv;
        if (qsa_on && !graph_on) qsa_indexer(il);
        {
            const Seg sg[3] = {{&L.attn_q, d_qf, 2 * qh}, {&L.attn_k, d_kraw, kvd}, {&L.attn_v, d_vraw, kvd}};
            mv_group(sg, 3, d_cur);
        }
        const int* dp = graph_on ? d_pos : nullptr;
        if (kv_q8) {
            Q4_LAUNCH(gk::k_attn_prep_q8, nh + nkv, kSmBlock, (size_t)(2 * Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                      d_q, d_gattn, kq8[il], vq8[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps, nkv, kv_seg);
            Q4_LAUNCH(gk::k_attn_part_q8, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kq8[il], vq8[il],
                      d_pm, d_pl, d_pacc, nh, nkv, Dh, pos, dp, attn_ns, 1.0f / sqrtf((float)Dh), kv_seg);
            Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns);
        } else {
            Q4_LAUNCH(gk::k_attn_prep, nh + nkv, kSmBlock, (size_t)(Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                      d_q, d_gattn, kcache[il], vcache[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps);
            Q4_LAUNCH(gk::k_attn_part, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kcache[il], vcache[il],
                      d_pm, d_pl, d_pacc, nh, nkv, Dh, kvd, pos, dp, attn_ns, 1.0f / sqrtf((float)Dh));
            Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns);
        }
        mv(L.attn_o, d_att, d_blk, E);
    }

    void moe(int il) {
        const LayerDev& L = ld[il];
        const int NE = h.n_expert, K = h.n_expert_used, FF = h.n_ff_exp, FS = h.n_ff_shexp;
        int* ids = d_ids + (size_t)il * K;
        float* wts = d_wts + (size_t)il * K;
        {
            // gate_inp e i tre pesi shared-expert leggono lo stesso x e sono indipendenti dal router: un solo lancio
            const Seg sg[4] = {{&L.gate_inp, d_rl, NE}, {&L.gate_shexp, d_gs, FS}, {&L.up_shexp, d_us, FS},
                               {&L.gate_inp_shexp, d_sg, 1}};
            mv_group(sg, 4, d_cur);
        }
        Q4_LAUNCH(gk::k_router_topk, 1, kSmBlock, (size_t)(NE + 96) * sizeof(float), d_rl, NE, K, ids, wts);
        const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E)), nld = pick_nl(L.td, FF);
        const int rpbg = (kMvBlock / 32) * (32 / nlg), rpbd = (kMvBlock / 32) * (32 / nld);
        Q4_LAUNCH(gk::k_moe_gate_up, dim3(cdiv(FF, rpbg), K), kMvBlock, xs_bytes(E), L.tg, L.tu, L.gtab, L.utab,
                  ids, E, FF, L.rbg, L.rbu, d_cur, d_hgu, nlg);
        Q4_LAUNCH(gk::k_moe_down, dim3(cdiv(E, rpbd), K), kMvBlock, xs_bytes(FF), L.td, L.dtab, ids, FF, E,
                  L.rbd, d_hgu, d_oexp, nld);
        Q4_LAUNCH(gk::k_silu_mul, cdiv(FS, kSmBlock), kSmBlock, 0, d_gs, d_us, FS);
        mv(L.down_shexp, d_gs, d_osh, E);
        Q4_LAUNCH(gk::k_moe_combine, cdiv(E, kSmBlock), kSmBlock, 0, d_oexp, wts, d_osh, d_sg, d_blk, E, K);
    }

    void ple_block(int il) {
        const LayerDev& L = ld[il];
        {
            const Seg sg[2] = {{&L.ple_key, d_key, HC}, {&L.ple_value, d_value, E}};
            mv_group(sg, 2, d_ple_emb);
        }
        Q4_LAUNCH(gk::k_ple_gate, h.hc, kSmBlock, gk::kRed, d_key, d_value, d_res, L.ple_nk, L.ple_nq, d_gated, E, h.rms_eps);
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, d_gated, L.ple_nc, d_norm, E, E, h.rms_eps);
        Q4_LAUNCH(gk::k_ple_conv, cdiv(HC, kSmBlock), kSmBlock, 0, d_norm, ple_cw, ple_ring, d_convp, HC, h.ple_conv_kernel,
                  h.ple_ngram, ple_L, pos, graph_on ? d_pos : nullptr);
        Q4_LAUNCH(gk::k_add2, cdiv(HC, kSmBlock), kSmBlock, 0, d_res, d_gated, d_convp, HC);
    }

    // Tutti i lanci di un token (dal broadcast dell'embedding ai logits). Solo kernel: nessuna copia/sync, quindi
    // catturabile in un graph. Embedding, ple_gather e upload di d_pos stanno in step(), prima di questo.
    // on_layer != nullptr (debug) fa sync + copia per layer: mai insieme alla cattura.
    void body(const std::function<void(int, const float*)>* on_layer, bool head = true) {
        std::vector<float> dbg;
        Q4_LAUNCH(gk::k_bcast, cdiv(HC, kSmBlock), kSmBlock, 0, d_emb, d_res, E, h.hc);
        for (int il = 0; il < h.n_layer; ++il) {
            LayerDev& D = ld[il];
            if (il == h.ple_layer) ple_block(il);

            hc_mix(D.hc_attn_norm, &D.hc_attn_di, nullptr, D.hc_attn_up, d_cur, d_inj);
            if (h.recr(il)) deltanet(il);
            else full_attn(il);
            hc_combine();

            hc_mix(D.hc_ffn_norm, &D.hc_ffn_di, nullptr, D.hc_ffn_up, d_cur, d_inj);
            moe(il);
            hc_combine();

            if (on_layer && *on_layer) {
                dbg.resize((size_t)HC);
                dsync();
                d2h(dbg.data(), d_res, (size_t)HC * sizeof(float));
                (*on_layer)(il, dbg.data());
            }
        }
        if (!head) return;   // prefill senza logits
        hc_mix(out_hc_norm, nullptr, &out_down, out_up, d_cur, nullptr);
        mv(out_w, d_cur, d_logits, h.n_vocab);
    }

#ifndef Q4_CUDA_EMU
    // Esegue il token con un CUDA graph del bucket di pos (catturato alla prima volta che il bucket serve).
    void run_graph(bool head) {
        if (!gstream) ck(cudaStreamCreate(&gstream), "cudaStreamCreate");   // bloccante: ordinato con gli h2d/d2h di default
        const size_t bi = head ? 1 : 0;   // 0 = senza testa LM (prefill), 1 = con
        if (gexec.size() <= bi) gexec.resize(bi + 1, nullptr);
        if (!gexec[bi]) {
            q4::cur_stream() = gstream;
            ck(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
            try {
                body(nullptr, head);
            } catch (...) {
                cudaGraph_t gg = nullptr;
                cudaStreamEndCapture(gstream, &gg);
                if (gg) cudaGraphDestroy(gg);
                q4::cur_stream() = nullptr;
                throw;
            }
            cudaGraph_t g = nullptr;
            const cudaError_t e = cudaStreamEndCapture(gstream, &g);
            q4::cur_stream() = nullptr;
            ck(e, "EndCapture");
            const cudaError_t e2 = cudaGraphInstantiateWithFlags(&gexec[bi], g, 0);
            cudaGraphDestroy(g);
            if (e2 != cudaSuccess) {
                // No headroom for the graph exec (concurrent daemons / tight VRAM). Degrade
                // gracefully: drop the graph and run the same body directly on the default stream.
                cudaGetLastError();
                fprintf(stderr, "[gpu] Q4_GRAPH: instantiate failed (OOM); fallback direct exec\n");
                graph_on = false;
                q4::cur_stream() = nullptr;
                body(nullptr, head);
                return;
            }
        }
        ck(cudaGraphLaunch(gexec[bi], gstream), "GraphLaunch");
    }
#endif

    // Snapshot dello stato ricorrente e delle cache QSA.
    std::vector<float*> sn_conv, sn_ssm;
    std::vector<std::vector<float>> sn_idx_raw, sn_idx_pool;
    float* sn_ple = nullptr;
    bool sn_allocated = false;
    int sn_pos = -1, sn_mtp_pos = 0;
    long long sn_prev1 = -1, sn_prev2 = -1;

    size_t conv_elems() const {
        return (size_t)(kc - 1) * conv_dim;
    }

    size_t ssm_elems() const {
        return (size_t)h.ssm_dt_rank * h.ssm_state * h.ssm_state;
    }

    size_t state_base_floats() const {
        size_t n = 0;
        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) n += conv_elems();
            if (st_ssm[i]) n += ssm_elems();
        }
        if (ple_ring) n += (size_t)ple_L * HC;
        return n;
    }

    size_t qsa_raw_live_floats() const {
        if (!qsa_on || pos <= 0 || idx_dim <= 0) return 0;
        size_t n = 0;
        for (float* p : idx_raw) if (p) n += (size_t)pos * idx_dim;
        return n;
    }

    size_t qsa_pool_live_floats() const {
        if (!qsa_on || pos <= 0 || idx_dim <= 0 || idx_kpool <= 0) return 0;
        const size_t pools = (size_t)pos / (size_t)idx_kpool;
        size_t n = 0;
        for (float* p : idx_pool) if (p) n += pools * idx_dim;
        return n;
    }

    size_t state_floats() const {
        return state_base_floats()
             + qsa_raw_live_floats()
             + qsa_pool_live_floats();
    }

    bool allocate_snapshot_() {
        if (sn_allocated) return true;

        sn_conv.assign(st_conv.size(), nullptr);
        sn_ssm.assign(st_ssm.size(), nullptr);

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) sn_conv[i] = dalloc_f(conv_elems());
            if (st_ssm[i]) sn_ssm[i] = dalloc_f(ssm_elems());
        }

        if (ple_ring) sn_ple = dalloc_f((size_t)ple_L * HC);

        sn_allocated = true;
        return true;
    }

    bool save_state_() {
        if (pos < 0 || pos > max_ctx) return false;
        if (!allocate_snapshot_()) return false;

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i])
                d2d(sn_conv[i], st_conv[i], conv_elems() * sizeof(float));
            if (st_ssm[i])
                d2d(sn_ssm[i], st_ssm[i], ssm_elems() * sizeof(float));
        }

        if (ple_ring)
            d2d(sn_ple, ple_ring, (size_t)ple_L * HC * sizeof(float));

        if (qsa_on) {
            const size_t raw_n = (size_t)pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)pos / idx_kpool * idx_dim : 0;

            sn_idx_raw.assign(idx_raw.size(), {});
            sn_idx_pool.assign(idx_pool.size(), {});

            for (size_t i = 0; i < idx_raw.size(); ++i) {
                if (idx_raw[i] && raw_n) {
                    sn_idx_raw[i].resize(raw_n);
                    d2h(sn_idx_raw[i].data(), idx_raw[i],
                        raw_n * sizeof(float));
                }
            }

            for (size_t i = 0; i < idx_pool.size(); ++i) {
                if (idx_pool[i] && pool_n) {
                    sn_idx_pool[i].resize(pool_n);
                    d2h(sn_idx_pool[i].data(), idx_pool[i],
                        pool_n * sizeof(float));
                }
            }
        }

        dsync();
        sn_pos = pos;
        sn_mtp_pos = mtp_pos;
        sn_prev1 = prev1;
        sn_prev2 = prev2;
        return true;
    }

    bool restore_state_(int n) {
        if (!sn_allocated || sn_pos < 0 || sn_pos != n) return false;

        // Validare completa prima di modificare lo stato GPU.
        if (qsa_on) {
            if (sn_idx_raw.size() != idx_raw.size() ||
                sn_idx_pool.size() != idx_pool.size()) return false;

            const size_t raw_n = (size_t)sn_pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0
                ? (size_t)sn_pos / idx_kpool * idx_dim
                : 0;

            for (size_t i = 0; i < idx_raw.size(); ++i) {
                const size_t expected = idx_raw[i] ? raw_n : 0;
                if (sn_idx_raw[i].size() != expected) return false;
            }

            for (size_t i = 0; i < idx_pool.size(); ++i) {
                const size_t expected = idx_pool[i] ? pool_n : 0;
                if (sn_idx_pool[i].size() != expected) return false;
            }
        }

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i])
                d2d(st_conv[i], sn_conv[i], conv_elems() * sizeof(float));
            if (st_ssm[i])
                d2d(st_ssm[i], sn_ssm[i], ssm_elems() * sizeof(float));
        }

        if (ple_ring)
            d2d(ple_ring, sn_ple, (size_t)ple_L * HC * sizeof(float));

        if (qsa_on) {
            const size_t raw_n = (size_t)sn_pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)sn_pos / idx_kpool * idx_dim : 0;

            for (size_t i = 0; i < idx_raw.size(); ++i)
                if (idx_raw[i] && raw_n)
                    h2d(idx_raw[i], sn_idx_raw[i].data(),
                        raw_n * sizeof(float));

            for (size_t i = 0; i < idx_pool.size(); ++i)
                if (idx_pool[i] && pool_n)
                    h2d(idx_pool[i], sn_idx_pool[i].data(),
                        pool_n * sizeof(float));
        }

        dsync();
        pos = sn_pos;
        mtp_pos = sn_mtp_pos;
        prev1 = sn_prev1;
        prev2 = sn_prev2;
        return true;
    }

    bool state_get_(StateBlob& o) {
        if (pos < 0 || pos > max_ctx) return false;

        o.data.resize(state_base_floats());
        float* p = o.data.data();

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) {
                d2h(p, st_conv[i], conv_elems() * sizeof(float));
                p += conv_elems();
            }
            if (st_ssm[i]) {
                d2h(p, st_ssm[i], ssm_elems() * sizeof(float));
                p += ssm_elems();
            }
        }

        if (ple_ring)
            d2h(p, ple_ring, (size_t)ple_L * HC * sizeof(float));

        o.qsa_raw.clear();
        o.qsa_pool.clear();
        o.qsa_max_ctx = 0;
        o.qsa_idx_dim = 0;
        o.qsa_kpool = 0;

        if (qsa_on) {
            o.qsa_max_ctx = max_ctx;
            o.qsa_idx_dim = idx_dim;
            o.qsa_kpool = idx_kpool;

            o.qsa_raw.resize(qsa_raw_live_floats());
            o.qsa_pool.resize(qsa_pool_live_floats());

            float* rp = o.qsa_raw.data();
            float* pp = o.qsa_pool.data();

            const size_t raw_n = (size_t)pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)pos / idx_kpool * idx_dim : 0;

            for (float* src : idx_raw) {
                if (src && raw_n) {
                    d2h(rp, src, raw_n * sizeof(float));
                    rp += raw_n;
                }
            }

            for (float* src : idx_pool) {
                if (src && pool_n) {
                    d2h(pp, src, pool_n * sizeof(float));
                    pp += pool_n;
                }
            }
        }

        dsync();
        o.pos = pos;
        o.mtp_pos = mtp_pos;
        o.prev1 = prev1;
        o.prev2 = prev2;
        return true;
    }

    bool state_put_(const StateBlob& in) {
        if (in.pos < 0 || in.pos > max_ctx) return false;
        if (in.data.size() != state_base_floats()) return false;

        if (qsa_on) {
            if (in.qsa_max_ctx != max_ctx ||
                in.qsa_idx_dim != idx_dim ||
                in.qsa_kpool != idx_kpool) return false;

            const size_t raw_n = (size_t)in.pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)in.pos / idx_kpool * idx_dim : 0;

            size_t expected_raw = 0, expected_pool = 0;
            for (float* src : idx_raw) if (src) expected_raw += raw_n;
            for (float* src : idx_pool) if (src) expected_pool += pool_n;

            if (in.qsa_raw.size() != expected_raw ||
                in.qsa_pool.size() != expected_pool) return false;
        } else {
            if (!in.qsa_raw.empty() || !in.qsa_pool.empty() ||
                in.qsa_max_ctx || in.qsa_idx_dim || in.qsa_kpool)
                return false;
        }

        const float* p = in.data.data();

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) {
                h2d(st_conv[i], p, conv_elems() * sizeof(float));
                p += conv_elems();
            }
            if (st_ssm[i]) {
                h2d(st_ssm[i], p, ssm_elems() * sizeof(float));
                p += ssm_elems();
            }
        }

        if (ple_ring)
            h2d(ple_ring, p, (size_t)ple_L * HC * sizeof(float));

        if (qsa_on) {
            const size_t raw_n = (size_t)in.pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)in.pos / idx_kpool * idx_dim : 0;

            const float* rp = in.qsa_raw.data();
            const float* pp = in.qsa_pool.data();

            for (float* dst : idx_raw) {
                if (dst && raw_n) {
                    h2d(dst, rp, raw_n * sizeof(float));
                    rp += raw_n;
                }
            }

            for (float* dst : idx_pool) {
                if (dst && pool_n) {
                    h2d(dst, pp, pool_n * sizeof(float));
                    pp += pool_n;
                }
            }
        }

        dsync();
        pos = in.pos;
        mtp_pos = in.mtp_pos;
        prev1 = in.prev1;
        prev2 = in.prev2;
        return true;
    }
    void reset_states_() {
        for (float* p : st_conv) if (p) dzero(p, (size_t)(kc - 1) * conv_dim * sizeof(float));
        for (float* p : st_ssm) if (p) dzero(p, (size_t)h.ssm_dt_rank * h.ssm_state * h.ssm_state * sizeof(float));
        if (ple_ring) dzero(ple_ring, (size_t)ple_L * HC * sizeof(float));
        pos = 0;
        mtp_pos = 0;
        prev1 = prev2 = -1;
    }
    ~Impl() {
#ifndef Q4_CUDA_EMU
        for (cudaGraphExec_t e : gexec) if (e) cudaGraphExecDestroy(e);
        if (gstream) cudaStreamDestroy(gstream);
#endif
        for (void* p : dev_allocs) dfree(p);
        for (void* p : host_allocs) hostfree(p);
        // bulk-upload --mmap: unpin the registered host mmaps (the GGUFFile munmaps them later).
        // Real CUDA only: the emulator has no pinned-memory runtime (bulk_host_reg stays empty).
#ifndef Q4_CUDA_EMU
        for (auto& r : bulk_host_reg) cudaHostUnregister(r.first);
#endif
    }

    // n-gram hashing e lookup della tabella PLE: sull'host (la tabella da 11.5 GB resta nel mmap)
    void ple_gather(int token) {
        const int n_gram = h.ple_ngram, per = h.ple_heads_per_ngram;
        const long long eos = (long long)h.ple_eos;
        std::vector<long long> ctx(n_gram);
        ctx[0] = token;
        const long long prev[2] = {prev1, prev2};
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            const long long t = (cut || s > 2) ? -1 : prev[s - 1];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * h.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * h.ple_mult[j];
            for (int gi = 0; gi < per; ++gi) {
                const int hi = (n - 2) * per + gi;
                const uint64_t row = mixed % h.ple_vocab[hi] + h.ple_offsets[hi];
                dequant_tensor_row(*m.ple_table, (int64_t)row, h_ple_emb.data() + (size_t)hi * h.ple_head_dim);
            }
        }
        h2d(d_ple_emb, h_ple_emb.data(), h_ple_emb.size() * sizeof(float));
    }
};

// ---------------------------------------------------------------------- costruttore
GpuForward::GpuForward(const Model& m, int max_ctx, double expert_vram_gb, const std::string& expert_list, bool kv_host, bool kv_q8, bool bulk_vram) : p_(new Impl(m, max_ctx, kv_host, kv_q8, bulk_vram)) {
    Impl& I = *p_;
    I.expert_vram_gb = expert_vram_gb;
    const Hparams& h = I.h;
    try {
        // --- bulk-upload --mmap: ONE cudaMemcpyAsync of the whole GGUF into a single device buffer,
        // then repoint every quantized tensor to it. cudaHostRegister the mmap (page-aligned) so the
        // single H2D is a fast pinned DMA. token_embd / per_layer_token_embd + F32 stay on host (dequant).
        // Real CUDA only: the emulator has no pinned-memory / async-copy runtime.
#ifndef Q4_CUDA_EMU
        if (I.bulk_vram) {
            if (!m.src_) throw std::runtime_error("--mmap requires a GGUFFile-backed model");
            const int nsh = m.src_->n_shards();
            for (int s = 0; s < nsh; ++s) {
                uint64_t sz = 0, ds = 0;
                const uint8_t* host = m.src_->shard_mmap(s, &sz, &ds);
                // cudaHostRegister requires ptr AND size to be page-aligned. The mmap base is
                // page-aligned but the file size is not, so round the size up to the page boundary.
                // The mapped region already covers those pages (mmap rounds up internally), so
                // registering the padded span is safe; we still copy only the real bytes.
                const size_t page = 4096;
                const size_t reg_sz = (size_t)((sz + page - 1) / page * page);
                // Pinning is only a zero-copy optimization: on file-backed MAP_PRIVATE pages the
                // driver may reject cudaHostRegister. Treat it as best-effort; if it fails we skip
                // pinning and the cudaMemcpyAsync below still works on pageable host memory.
                cudaError_t reg_err = cudaHostRegister((void*)host, reg_sz, cudaHostRegisterDefault);
                if (reg_err == cudaSuccess) {
                    I.bulk_host_reg.push_back(std::make_pair((void*)host, reg_sz));
                } else {
                    cudaGetErrorString(reg_err); // swallow: pinning optional
                    cudaGetLastError();          // clear the sticky error
                }
                // ONE device buffer mirroring the whole mmap, filled by a single async copy
                void* dev = nullptr;
                ck(cudaMalloc(&dev, (size_t)sz), "bulk cudaMalloc");
                ck(cudaMemcpyAsync(dev, host, (size_t)sz, cudaMemcpyHostToDevice, 0), "bulk memcpyAsync");
                I.dev_allocs.push_back(dev);
                I.bulk_dev.push_back(std::make_pair((const uint8_t*)dev, (size_t)sz));
                // repoint quantized tensors of this shard to the device buffer. The underlying GGUFFile
                // object is non-const (owned by the caller); const_cast is legal here.
                static const std::vector<std::string> kSkip = {"token_embd.weight", "per_layer_token_embd.weight"};
                const_cast<GGUFFile*>(m.src_)->repoint_shard_to_device(s, (const uint8_t*)dev, ds, kSkip);
                I.dense_bytes += (size_t)sz;  // the whole mmap now lives in VRAM
            }
            // wait for the copies to finish before any kernel reads the device weights
            ck(cudaDeviceSynchronize(), "bulk memcpy wait");
        }
#endif
        I.E = h.n_embd;
        I.HC = h.hc_dim();
        I.kc = h.ssm_conv;
        I.key_dim = h.ssm_state * h.ssm_n_group;
        I.val_dim = h.ssm_state * h.ssm_dt_rank;
        I.conv_dim = 2 * I.key_dim + I.val_dim;
        I.qh = h.head_dim * h.n_head;
        I.kvd = h.head_dim * h.n_head_kv;
        I.kv_seg = h.head_dim + 4;   // byte di un Q8 segment: float scale + int8[head_dim]
        I.idx_dim = h.idx_head_size;
        I.idx_n_head = h.idx_n_head;
        I.idx_kpool = h.idx_kpool;
        I.idx_top_k = h.idx_top_k;
        if (h.ssm_dt_rank % h.ssm_n_group != 0) throw std::runtime_error("v heads non multiplo delle k heads");
        if (h.ple_layer >= 0 && h.ple_ngram > 3) throw std::runtime_error("PLE con ngram > 3 non supportato");
        const int E = I.E, HC = I.HC, NV = h.ssm_dt_rank, S = h.ssm_state, K = h.n_expert_used, NL = h.n_layer;
        {
            const char* ef = getenv("Q4_FUSE");
            const char* eg = getenv("Q4_GRAPH");
            I.fuse = ef && atoi(ef) != 0;
            I.graph_on = eg && atoi(eg) != 0;
            const char* eq = getenv("Q4_QSA");
            I.qsa_on = eq && atoi(eq) != 0;
            const char* ed = getenv("Q4_DENSE_ON_RAM");
            I.dense_on_ram = ed && atoi(ed) != 0;
            if (I.fuse || I.graph_on || I.qsa_on || I.dense_on_ram)
                fprintf(stderr, "[gpu] Q4_FUSE=%d Q4_GRAPH=%d Q4_QSA=%d Q4_DENSE_ON_RAM=%d\n",
                        (int)I.fuse, (int)I.graph_on, (int)I.qsa_on, (int)I.dense_on_ram);
            const char* em = getenv("Q4_MTP_GPU");
            if (em && atoi(em) != 0) {
                const bool has = h.n_nextn > 0 && h.n_layer_all > h.n_layer && m.layers[h.n_layer].nextn_eh_proj &&
                                 m.layers[h.n_layer].nextn_enorm && m.layers[h.n_layer].nextn_hnorm &&
                                 m.layers[h.n_layer].nextn_hc_head_norm && m.layers[h.n_layer].nextn_hc_head_down &&
                                 m.layers[h.n_layer].nextn_hc_head_up && !h.recr(h.n_layer);
                if (has) { I.mtp_on = true; I.mtp_il = h.n_layer; fprintf(stderr, "[gpu] Q4_MTP_GPU=1: blocco MTP sul device\n"); }
                else fprintf(stderr, "[gpu] Q4_MTP_GPU=1 ma il modello non ha il blocco MTP: ignorato\n");
            }
        }
        const int NLm = NL + (I.mtp_on ? 1 : 0);   // layer del tronco + eventuale blocco MTP
#ifndef Q4_CUDA_EMU
        cudaSetDeviceFlags(cudaDeviceMapHost);   // ignorato se il contesto esiste gia'
#endif
        // --- pesi densi (non-esperti) del tronco
        I.ld.resize(NLm);
        for (int il = 0; il < NLm; ++il) {
            const Layer& L = m.layers[il];
            Impl::LayerDev& D = I.ld[il];
            if (il >= NL) {   // blocco MTP: pesi nextn
                D.eh_proj = I.up(L.nextn_eh_proj);
                D.hh_down = I.up(L.nextn_hc_head_down);
                D.hh_up = I.up(L.nextn_hc_head_up);
                D.enorm = I.upvec(L.nextn_enorm);
                D.hnorm = I.upvec(L.nextn_hnorm);
                D.hh_norm = I.upvec(L.nextn_hc_head_norm);
            }
            D.hc_attn_norm = I.upvec(L.hc_attn_norm);
            D.hc_ffn_norm = I.upvec(L.hc_ffn_norm);
            D.hc_attn_di = I.up(L.hc_attn_down_inject);
            D.hc_attn_up = I.up(L.hc_attn_up);
            D.hc_ffn_di = I.up(L.hc_ffn_down_inject);
            D.hc_ffn_up = I.up(L.hc_ffn_up);
            if (h.recr(il)) {
                D.qkv_gate = I.up(L.attn_qkv_gate);
                D.beta_alpha = I.up(L.ssm_beta_alpha);
                D.ssm_out = I.up(L.ssm_out);
                D.conv1d = I.upvec(L.ssm_conv1d);
                D.dt_bias = I.upvec(L.ssm_dt_bias);
                D.ssm_a = I.upvec(L.ssm_a);
                D.ssm_norm = I.upvec(L.ssm_norm);
            } else {
                D.attn_q = I.up(L.attn_q);
                D.attn_k = I.up(L.attn_k);
                D.attn_v = I.up(L.attn_v);
                D.attn_o = I.up(L.attn_output);
                D.qn = I.upvec(L.attn_q_norm);
                D.kn = I.upvec(L.attn_k_norm);
                if (I.qsa_on) {
                    D.idx_q = I.up(L.idx_q_proj);
                    D.idx_k = I.up(L.idx_k_proj);
                    D.iqn = I.upvec(L.idx_q_norm);
                    D.ikn = I.upvec(L.idx_k_norm);
                }
            }
            if (il == h.ple_layer) {
                D.ple_key = I.up(L.ple_key);
                D.ple_value = I.up(L.ple_value);
                D.ple_nk = I.upvec(L.ple_norm_key);
                D.ple_nq = I.upvec(L.ple_norm_query);
                D.ple_nc = I.upvec(L.ple_norm_conv);
                I.ple_cw = I.upvec(L.ple_conv1d);
            }
            D.gate_inp = I.up(L.ffn_gate_inp);
            D.gate_shexp = I.up(L.ffn_gate_shexp);
            D.up_shexp = I.up(L.ffn_up_shexp);
            D.down_shexp = I.up(L.ffn_down_shexp);
            D.gate_inp_shexp = I.up(L.ffn_gate_inp_shexp);
        }
        I.out_hc_norm = I.upvec(m.out_hc_norm);
        I.out_down = I.up(m.out_hc_down);
        I.out_up = I.up(m.out_hc_up);
        I.out_w = I.up(m.output ? m.output : m.tok_embd);

        // --- stati e scratch
        I.st_conv.assign(NLm, nullptr);
        I.st_ssm.assign(NLm, nullptr);
        I.kcache.assign(NLm, nullptr);
        I.vcache.assign(NLm, nullptr);
        I.kq8.assign(NLm, nullptr);
        I.vq8.assign(NLm, nullptr);
        I.idx_raw.assign(NLm, nullptr);
        I.idx_pool.assign(NLm, nullptr);
        for (int il = 0; il < NLm; ++il) {
            if (h.recr(il)) {
                I.st_conv[il] = I.dalloc_f((size_t)(I.kc - 1) * I.conv_dim);
                I.st_ssm[il] = I.dalloc_f((size_t)NV * S * S);
            } else if (I.kv_q8) {
                // KV cache quantizzato Q8 per segment (head_dim): 1 float scale + int8[head_dim] = head_dim+4 byte.
                // Halte la VRAM (~3.7x) vs fp32; negligible error on attention.
                const size_t nseg = (size_t)max_ctx * h.n_head_kv;
                const size_t nbytes = nseg * (size_t)I.kv_seg;
                if (kv_host) {
                    // Q8 + host: il KV quantizzato sta in RAM pinned+mappata (zero-copy via PCIe): ~3.7x meno RAM e meno
                    // traffico PCIe per token rispetto al KV fp32 in host.
                    void* dk = nullptr; void* dv = nullptr;
                    void* hk = hostalloc_mapped(nbytes, &dk); I.host_allocs.push_back(hk); memset(hk, 0, nbytes);
                    void* hv = hostalloc_mapped(nbytes, &dv); I.host_allocs.push_back(hv); memset(hv, 0, nbytes);
                    I.kq8[il] = (uint8_t*)dk;
                    I.vq8[il] = (uint8_t*)dv;
                    I.kv_host_bytes += 2 * nbytes;
                } else {
                    void* kp = dmalloc(nbytes); dzero(kp, nbytes); I.dev_allocs.push_back(kp);
                    void* vp = dmalloc(nbytes); dzero(vp, nbytes); I.dev_allocs.push_back(vp);
                    I.kq8[il] = (uint8_t*)kp;
                    I.vq8[il] = (uint8_t*)vp;
                }
                I.kv_q8_bytes += 2 * nbytes;
            } else if (kv_host) {
                // KV cache in host pinned RAM (zero-copy via PCIe): free VRAM, pay PCIe traffic per token.
                const size_t nkv = (size_t)max_ctx * I.kvd;
                I.kcache[il] = I.hostalloc_f(nkv);
                I.vcache[il] = I.hostalloc_f(nkv);
                I.kv_host_bytes += 2 * nkv * sizeof(float);
            } else {
                I.kcache[il] = I.dalloc_f((size_t)max_ctx * I.kvd);
                I.vcache[il] = I.dalloc_f((size_t)max_ctx * I.kvd);
            }
            // QSA indexer caches (full-attention layers only): raw key per token + pooled key per block.
            if (!h.recr(il) && I.qsa_on) {
                const int n_pool_cap = (max_ctx + I.idx_kpool - 1) / I.idx_kpool;
                I.idx_raw[il] = I.dalloc_f((size_t)max_ctx * I.idx_dim);
                I.idx_pool[il] = I.dalloc_f((size_t)n_pool_cap * I.idx_dim);
                I.idx_bytes += (size_t)(max_ctx + n_pool_cap) * I.idx_dim * sizeof(float);
            }
        }
        if (h.ple_layer >= 0) {
            I.ple_L = (h.ple_conv_kernel - 1) * h.ple_ngram;
            I.ple_ring = I.dalloc_f((size_t)I.ple_L * HC);
            I.h_ple_emb.assign((size_t)h.ple_head_dim * h.ple_n_heads, 0.0f);
        }
        const int FF = h.n_ff_exp, FS = h.n_ff_shexp, NE = h.n_expert;
        I.d_emb = I.dalloc_f(E);       I.d_res = I.dalloc_f(HC);      I.d_xn = I.dalloc_f(HC);
        I.d_li = I.dalloc_f(h.hc_low_rank + h.hc);                      I.d_lo = I.dalloc_f(h.hc_low_rank);
        I.d_inj = I.dalloc_f(h.hc);    I.d_gate = I.dalloc_f(HC);     I.d_cur = I.dalloc_f(E);
        I.d_blk = I.dalloc_f(E);       I.d_qkvz = I.dalloc_f(I.conv_dim + I.val_dim);
        I.d_ba = I.dalloc_f(2 * NV);   I.d_beta = I.dalloc_f(NV);     I.d_g = I.dalloc_f(NV);
        I.d_conv = I.dalloc_f(I.conv_dim);                              I.d_o = I.dalloc_f(I.val_dim);
        I.d_fin = I.dalloc_f(I.val_dim);                                I.d_qf = I.dalloc_f(2 * I.qh);
        I.d_q = I.dalloc_f(I.qh);      I.d_gattn = I.dalloc_f(I.qh);  I.d_kraw = I.dalloc_f(I.kvd);
        I.d_vraw = I.dalloc_f(I.kvd);  I.d_att = I.dalloc_f(I.qh);    I.d_rl = I.dalloc_f(NE);
        I.d_hgu = I.dalloc_f((size_t)K * FF);                           I.d_oexp = I.dalloc_f((size_t)K * E);
        I.d_gs = I.dalloc_f(FS);       I.d_us = I.dalloc_f(FS);       I.d_osh = I.dalloc_f(E);
        I.d_sg = I.dalloc_f(1);
        I.d_pos = (int*)I.dalloc_f(1);
        I.d_ple_emb = I.dalloc_f(std::max<size_t>(1, I.h_ple_emb.size()));
        I.d_key = I.dalloc_f(HC);      I.d_value = I.dalloc_f(E);     I.d_gated = I.dalloc_f(HC);
        I.d_norm = I.dalloc_f(HC);     I.d_convp = I.dalloc_f(HC);    I.d_logits = I.dalloc_f(h.n_vocab);
        I.d_wts = I.dalloc_f((size_t)NLm * K);
        I.d_ids = (int*)I.dalloc_f((size_t)NLm * K);
        I.attn_ns = (max_ctx + gk::kAttnChunk - 1) / gk::kAttnChunk;
        I.d_pm = I.dalloc_f((size_t)h.n_head * I.attn_ns);
        I.d_pl = I.dalloc_f((size_t)h.n_head * I.attn_ns);
        I.d_pacc = I.dalloc_f((size_t)h.n_head * I.attn_ns * h.head_dim);
        // QSA indexer scratch: raw key (idx_dim), query (n_idx_h*idx_dim), score (n_pool_cap).
        if (I.qsa_on) {
            const int n_pool_cap = (max_ctx + I.idx_kpool - 1) / I.idx_kpool;
            I.d_iqraw = I.dalloc_f((size_t)I.idx_n_head * I.idx_dim);   // k_idx_q legge nh_i*D float
            I.d_iq = I.dalloc_f((size_t)I.idx_n_head * I.idx_dim);
            I.d_iscore = I.dalloc_f((size_t)n_pool_cap);
        }
        if (I.mtp_on) {
            I.d_tres = I.dalloc_f(HC);     I.d_men = I.dalloc_f(E);     I.d_mhn = I.dalloc_f(HC);
            I.d_meh = I.dalloc_f((size_t)2 * E * h.hc);                  I.d_mlogits = I.dalloc_f(h.n_vocab);
            I.h_tres.assign(HC, 0.0f);
            I.h_mlogits.assign(h.n_vocab, 0.0f);
        }
        I.h_emb.assign(E, 0.0f);
        I.h_logits.assign(h.n_vocab, 0.0f);
        I.h_wts.assign((size_t)NL * K, 0.0f);
        I.h_ids.assign((size_t)NL * K, 0);

        // --- esperti: i primi layer in VRAM, gli altri in host pinned+mappato (letti via PCIe)
        size_t budget;
        if (expert_vram_gb >= 0) {
            budget = (size_t)(expert_vram_gb * 1e9);
        } else {
            size_t f = 0, t = 0;
            dfree_info(&f, &t);
            // margine lasciato libero DOPO gli esperti (contesto, moduli, display); override: Q4_VRAM_MARGIN_MB
            const char* env = getenv("Q4_VRAM_MARGIN_MB");
            size_t margin = (size_t)(env ? atoi(env) : 256) << 20;
            // Q4_GRAPH=1: cudaGraphInstantiateWithFlags serve extra device memory per bucket
            // (graph exec + internal scratch). Without headroom the instantiate OOMs. Reserve a
            // graph budget unless the user already raised the margin above it.
            if (I.graph_on) {
                const char* genv = getenv("Q4_GRAPH_MARGIN_MB");
                const size_t gm = (size_t)(genv ? atoi(genv) : 1024) << 20;
                if (margin < gm) margin = gm;
            }
            budget = f > margin ? f - margin : 0;
        }
        // If a calibration list is given, promote in VRAM ONLY the experts actually used; the rest
        // stay in host pinned (zero-copy via PCIe). Without a list, want = all (layer fallback).
        ExpertList elist;
        const bool has_list = !expert_list.empty();
        if (has_list) {
            if (!expert_list_load(expert_list, elist))
                throw std::runtime_error("cannot load expert list: " + expert_list);
            if (elist.n_layer != NL || elist.n_expert != NE)
                throw std::runtime_error("expert list dims mismatch (layer/expert)");
        }
        size_t used = 0;
        for (int il = 0; il < NLm; ++il) {
            const Layer& L = m.layers[il];
            Impl::LayerDev& D = I.ld[il];
            const TensorInfo* tt[3] = {L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps};
            std::vector<uint8_t> want((size_t)NE, 0);
            if (has_list && il < NL) {   // il == NL (blocco MTP): nessuna calibrazione, prende cio' che resta del budget
                for (int e = 0; e < NE; ++e) want[e] = elist.used[il][e];
            } else {
                for (int e = 0; e < NE; ++e) want[e] = 1;
            }
            int n_dev_layer = 0, n_host_layer = 0;
            for (int k = 0; k < 3; ++k) {
                const int64_t per_expert = tt[k]->nbytes / tt[k]->ne[2];
                std::vector<const uint8_t*> tab((size_t)NE, nullptr);
                if (I.bulk_vram) {
                    // bulk-upload --mmap: la tensor data e' gia' in VRAM (repointed by the single
                    // cudaMemcpyAsync). All experts device-resident: build the pointer table directly,
                    // no per-expert alloc/copy.
                    for (int e = 0; e < NE; ++e) tab[e] = tt[k]->data + (size_t)e * per_expert;
                    if (k == 0) { n_dev_layer = NE; n_host_layer = 0; }
                    I.exp_dev_bytes += tt[k]->nbytes;
                } else {
                    // Decide which experts of THIS tensor fit the VRAM budget (greedy by id).
                    std::vector<uint8_t> dev_slot((size_t)NE, 0);
                    size_t n_dev = 0;
                    for (int e = 0; e < NE; ++e) {
                        if (want[e] && used + per_expert <= budget) { dev_slot[e] = 1; ++n_dev; used += per_expert; }
                    }
                    // Count this layer by the ACTUAL placement of the gate tensor (k==0).
                    if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
                    const size_t n_host = (size_t)NE - n_dev;
                    uint8_t* dev = nullptr;
                    uint8_t* host_devptr = nullptr;
                    if (n_dev) {
                        dev = (uint8_t*)dmalloc(n_dev * per_expert);
                        I.dev_allocs.push_back(dev);
                    }
                    uint8_t* hp = nullptr;
                    if (n_host) {
                        void* dptr = nullptr;
                        void* hptr = hostalloc_mapped(n_host * per_expert, &dptr);
                        hp = (uint8_t*)hptr;
                        I.host_allocs.push_back(hptr);
                        host_devptr = (uint8_t*)dptr;
                    }
                    size_t di = 0, hi = 0;
                    for (int e = 0; e < NE; ++e) {
                        if (dev_slot[e]) {
                            h2d(dev + di * per_expert, tt[k]->data + (size_t)e * per_expert, per_expert);
                            tab[e] = dev + di * per_expert;
                            ++di;
                            I.exp_dev_bytes += per_expert;
                        } else {
                            memcpy(host_devptr + hi * per_expert, tt[k]->data + (size_t)e * per_expert, per_expert);
                            tab[e] = host_devptr + hi * per_expert;
                            ++hi;
                            I.exp_host_bytes += per_expert;
                        }
                    }
                    D.exp_src[k] = tt[k]->data;
                    D.exp_per[k] = per_expert;
                    D.exp_dev[k] = dev;
                    D.exp_host[k] = hp;
                    D.exp_slot[k] = std::move(dev_slot);
                }
                const uint8_t** dt = (const uint8_t**)dmalloc(NE * sizeof(void*));
                I.dev_allocs.push_back((void*)dt);
                h2d((void*)dt, tab.data(), NE * sizeof(void*));
                if (k == 0) D.gtab = dt; else if (k == 1) D.utab = dt; else D.dtab = dt;
            }
            D.tg = (int)tt[0]->type; D.tu = (int)tt[1]->type; D.td = (int)tt[2]->type;
            D.rbg = dtype_row_bytes(tt[0]->type, tt[0]->ne[0]);
            D.rbu = dtype_row_bytes(tt[1]->type, tt[1]->ne[0]);
            D.rbd = dtype_row_bytes(tt[2]->type, tt[2]->ne[0]);
            if (n_dev_layer) ++I.n_res;
            if (n_host_layer) ++I.n_spill;
        }
        I.reset_states_();
    } catch (...) {
        delete p_;
        p_ = nullptr;
        throw;
    }
}

GpuForward::~GpuForward() { delete p_; }

void GpuForward::reset() { p_->reset_states_(); }
int GpuForward::pos() const { return p_->pos; }

// ---------------------------------------------------------------------- rebalance_experts
// Runtime expert promotion: given a new ExpertList (most-used experts), move experts between
// VRAM and host pinned RAM. Frees old blocks, allocates new ones, copies data from the
// original GGUF source, updates pointer tables. Skips bulk_vram (--mmap) mode.
void GpuForward::rebalance_experts(const ExpertList& elist, const std::vector<std::vector<int>>& priority) {
    Impl& I = *p_;
    if (I.bulk_vram) return;  // all in VRAM, nothing to rebalance
    const Hparams& h = I.h;
    const int NL = h.n_layer, NE = h.n_expert;
    const int NLm = NL + (I.mtp_on ? 1 : 0);
    // recompute budget
    size_t budget;
    if (I.expert_vram_gb >= 0) {
        budget = (size_t)(I.expert_vram_gb * 1e9);
    } else {
        size_t f = 0, t = 0;
        dfree_info(&f, &t);
        const char* env = getenv("Q4_VRAM_MARGIN_MB");
        size_t margin = (size_t)(env ? atoi(env) : 256) << 20;
        if (I.graph_on) {
            const char* genv = getenv("Q4_GRAPH_MARGIN_MB");
            const size_t gm = (size_t)(genv ? atoi(genv) : 1024) << 20;
            if (margin < gm) margin = gm;
        }
        budget = f > margin ? f - margin : 0;
    }
    // subtract non-expert device usage already accounted (dense weights, states, etc.)
    // The constructor budget was computed BEFORE expert allocation, so we use the same formula.
    // However, we must subtract what's already used by non-expert device allocations.
    // The free VRAM now already accounts for those, so dfree_info gives us the correct remaining.
    size_t used = 0;
    I.exp_dev_bytes = 0;
    I.exp_host_bytes = 0;
    I.n_res = 0;
    I.n_spill = 0;
    for (int il = 0; il < NLm; ++il) {
        Impl::LayerDev& D = I.ld[il];
        int n_dev_layer = 0, n_host_layer = 0;
        for (int k = 0; k < 3; ++k) {
            const int64_t per_expert = D.exp_per[k];
            if (per_expert == 0) continue;  // no experts in this layer
            // determine want
            std::vector<uint8_t> want((size_t)NE, 0);
            if (il < NL) {
                for (int e = 0; e < NE; ++e) want[e] = elist.used[il][e];
            } else {
                for (int e = 0; e < NE; ++e) want[e] = 1;
            }
            // compute new dev_slot: sort by priority (usage count desc), then greedy fill
            std::vector<uint8_t> new_slot((size_t)NE, 0);
            size_t n_dev = 0;
            {
                std::vector<int> order((size_t)NE);
                for (int e = 0; e < NE; ++e) order[e] = e;
                // sort: want first, then by priority desc
                const std::vector<int>& pri = (il < (int)priority.size()) ? priority[il] : std::vector<int>();
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    if (want[a] != want[b]) return want[a] > want[b];
                    int pa = (!pri.empty() && a < (int)pri.size()) ? pri[a] : 0;
                    int pb = (!pri.empty() && b < (int)pri.size()) ? pri[b] : 0;
                    if (pa != pb) return pa > pb;
                    return a < b;
                });
                for (int e : order) {
                    if (want[e] && used + (size_t)per_expert <= budget) {
                        new_slot[e] = 1;
                        ++n_dev;
                        used += (size_t)per_expert;
                    }
                }
            }
            const size_t n_host = (size_t)NE - n_dev;
            // check if placement changed
            bool changed = false;
            for (int e = 0; e < NE; ++e) {
                if (D.exp_slot[k][e] != new_slot[e]) { changed = true; break; }
            }
            if (!changed) {
                // same placement: just account bytes
                if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
                I.exp_dev_bytes += n_dev * (size_t)per_expert;
                I.exp_host_bytes += n_host * (size_t)per_expert;
                continue;
            }
            // free old blocks
            if (D.exp_dev[k]) { I.release(D.exp_dev[k]); D.exp_dev[k] = nullptr; }
            if (D.exp_host[k]) {
                void* old = D.exp_host[k];
                I.host_allocs.erase(std::remove(I.host_allocs.begin(), I.host_allocs.end(), old), I.host_allocs.end());
                hostfree(old);
                D.exp_host[k] = nullptr;
            }
            // allocate new blocks
            uint8_t* dev = nullptr;
            uint8_t* hp = nullptr;
            uint8_t* host_devptr = nullptr;
            if (n_dev) {
                dev = (uint8_t*)dmalloc(n_dev * (size_t)per_expert);
                I.dev_allocs.push_back(dev);
            }
            if (n_host) {
                void* dptr = nullptr;
                void* hptr = hostalloc_mapped(n_host * (size_t)per_expert, &dptr);
                hp = (uint8_t*)hptr;
                I.host_allocs.push_back(hptr);
                host_devptr = (uint8_t*)dptr;
            }
            // copy data from original source to new locations
            std::vector<const uint8_t*> tab((size_t)NE, nullptr);
            size_t di = 0, hi = 0;
            for (int e = 0; e < NE; ++e) {
                const uint8_t* src = D.exp_src[k] + (size_t)e * per_expert;
                if (new_slot[e]) {
                    h2d(dev + di * per_expert, src, (size_t)per_expert);
                    tab[e] = dev + di * per_expert;
                    ++di;
                } else {
                    memcpy(host_devptr + hi * per_expert, src, (size_t)per_expert);
                    tab[e] = host_devptr + hi * per_expert;
                    ++hi;
                }
            }
            // update pointer table in-place (reuse existing device allocation)
            const uint8_t** dt = (k == 0) ? D.gtab : (k == 1) ? D.utab : D.dtab;
            h2d((void*)dt, tab.data(), NE * sizeof(void*));
            // store new tracking
            D.exp_dev[k] = dev;
            D.exp_host[k] = hp;
            D.exp_slot[k] = std::move(new_slot);
            if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
            I.exp_dev_bytes += n_dev * (size_t)per_expert;
            I.exp_host_bytes += n_host * (size_t)per_expert;
        }
        if (n_dev_layer) ++I.n_res;
        if (n_host_layer) ++I.n_spill;
    }
}

void GpuForward::qsa_get_score(int il, float* out, int* n) const {
    (void)il;   // d_iscore e' scratch condiviso: contiene lo score dell'ULTIMO layer full eseguito (con MTP attivo,
                // dopo una mtp_step contiene invece quello del blocco di draft: leggere PRIMA di chiamarla)
    const Impl& I = *p_;
    if (!I.qsa_on || I.pos <= 0) { *n = 0; return; }
    const int kp = I.idx_kpool;
    const int np = (I.pos - 1 + kp) / kp;   // step() ha gia' incrementato pos: il kernel ha usato pos-1
    *n = np;
    d2h(out, I.d_iscore, (size_t)np * sizeof(float));
}

GpuForward::Stats GpuForward::stats() const {
    Stats st;
    st.layers_resident = p_->n_res;
    st.layers_spilled = p_->n_spill;
    st.expert_vram_gb = p_->exp_dev_bytes / 1e9;
    st.expert_pinned_gb = p_->exp_host_bytes / 1e9;
    st.dense_vram_gb = p_->dense_bytes / 1e9;
    st.kv_host_gb = p_->kv_host_bytes / 1e9;
    st.kv_q8_gb = p_->kv_q8_bytes / 1e9;
    st.kv_q8 = p_->kv_q8;
    return st;
}

const float* GpuForward::step(int token, bool want_logits) {
    Impl& I = *p_;
    const Hparams& h = I.h;
    if (token < 0 || token >= h.n_vocab) throw std::runtime_error("token fuori vocabolario");
    if (I.pos >= I.max_ctx) throw std::runtime_error("contesto pieno (max_ctx)");
    const int K = h.n_expert_used;

    dequant_tensor_row(*I.m.tok_embd, token, I.h_emb.data());
    h2d(I.d_emb, I.h_emb.data(), (size_t)I.E * sizeof(float));
    if (h.ple_layer >= 0) I.ple_gather(token);

    // capacita' della shared dei punteggi di k_attn_decode: con graph fissa per bucket di 256 posizioni (il graph e'
    // catturato una volta per bucket), altrimenti esattamente pos+1 come prima
    I.scap = I.graph_on ? std::min(I.max_ctx, (I.pos / Impl::kBucket + 1) * Impl::kBucket) : I.pos + 1;
    if (I.graph_on) h2d(I.d_pos, &I.pos, sizeof(int));

#ifndef Q4_CUDA_EMU
    if (I.graph_on && !on_layer) I.run_graph(want_logits);
    else
#endif
        I.body(on_layer ? &on_layer : nullptr, want_logits);
    // want_logits=false (prefill): niente testa LM ne' d2h dei logits. NB: senza d2h bloccante il token
    // non ha sync; l'ordine sullo stream di default e' comunque garantito dai lanci/copie successivi.
    if (want_logits)
        d2h(I.h_logits.data(), I.d_logits, (size_t)h.n_vocab * sizeof(float));   // unico sync per token

    if (on_route) {
        d2h(I.h_ids.data(), I.d_ids, I.h_ids.size() * sizeof(int32_t));
        d2h(I.h_wts.data(), I.d_wts, I.h_wts.size() * sizeof(float));
        for (int il = 0; il < h.n_layer; ++il) on_route(il, I.h_ids.data() + (size_t)il * K, I.h_wts.data() + (size_t)il * K, K);
    }
    if (I.mtp_on) d2d(I.d_tres, I.d_res, (size_t)I.HC * sizeof(float));   // residuo del tronco per il draft MTP
    I.prev2 = I.prev1;
    I.prev1 = token;
    ++I.pos;
    return want_logits ? I.h_logits.data() : nullptr;
}

// ---------------------------------------------------------------------- prefill (batched prompt, port from Strata)
// Process a chunk of prompt tokens at once: batched matvec for projections, sequential
// for DeltaNet state / causal attention / PLE. One sync at the end (last token's logits).
// chunk_size: internal chunk (0 = auto from Q4_PREFILL_CHUNK or 256).
const float* GpuForward::prefill(const int* tokens, int n, bool want_logits, int chunk_size) {
    Impl& I = *p_;
    const Hparams& h = I.h;
    if (n <= 0) return nullptr;
    if (I.pos + n > I.max_ctx) throw std::runtime_error("prefill: context overflow");

    // chunk size: env Q4_PREFILL_CHUNK or param or default 256
    static const int env_chunk = [] { const char* e = getenv("Q4_PREFILL_CHUNK"); return e ? atoi(e) : 0; }();
    const int CS = chunk_size > 0 ? chunk_size : (env_chunk > 0 ? env_chunk : 256);

    const int E = I.E, HC = I.HC, K = h.n_expert_used, NL = h.n_layer;
    const int FF = h.n_ff_exp, FS = h.n_ff_shexp, NE = h.n_expert;
    const int NV = h.ssm_dt_rank, S = h.ssm_state;
    const int conv_dim = I.conv_dim, val_dim = I.val_dim;
    const int qh = I.qh, kvd = I.kvd;
    const int hc_lr = h.hc_low_rank;

    // Percorsi paralleli sui token (default ON): un lancio per chunk invece di uno per token. Q4_PF_HC / Q4_PF_DN / Q4_PF_ATT=0
    // ripristinano il ciclo per token originale (oracolo di confronto e bisect). HC e DN sono bit-identici al vecchio percorso;
    // l'attention usa softmax online (stessa matematica, ordine di somma diverso dallo split-K: differenze ~1e-7 relative).
    static const bool pf_hc_env = [] { const char* e = getenv("Q4_PF_HC"); return !e || atoi(e) != 0; }();
    static const bool pf_dn_env = [] { const char* e = getenv("Q4_PF_DN"); return !e || atoi(e) != 0; }();
    static const bool pf_att_env = [] { const char* e = getenv("Q4_PF_ATT"); return !e || atoi(e) != 0; }();
    const bool pf_hc = pf_hc_env;
    const bool pf_dn = pf_dn_env && S % 32 == 0 && S <= 256 && I.kc >= 2 && I.kc - 1 <= 7;
    const int pf_G = h.n_head_kv > 0 ? h.n_head / h.n_head_kv : 0;
    const bool pf_att = pf_att_env && pf_G >= 1 && pf_G <= gk::kMaxG && h.n_head % h.n_head_kv == 0 && h.head_dim % 4 == 0 &&
                        (!I.kv_q8 || I.kv_seg % 4 == 0) &&
                        (size_t)(pf_G * (gk::kAttnChunk + 2 * h.head_dim) + 32) * sizeof(float) <= 48 * 1024;
    {
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr, "[prefill] parallelo sui token: hc=%d dn=%d att=%d (Q4_PF_HC/Q4_PF_DN/Q4_PF_ATT=0 per il percorso per-token)\n",
                    (int)pf_hc, (int)pf_dn, (int)pf_att);
        }
    }
    // kernel HC su T token: un lancio (pf_hc) oppure il ciclo per token originale
    auto hc_rmsnorm = [&](const float* nw, int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_rmsnorm_gb, dim3(h.hc, T), kSmBlock, gk::kRed, I.pb_res, nw, I.pb_xn, E, E, h.rms_eps);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed,
                          I.pb_res + (size_t)t * HC, nw, I.pb_xn + (size_t)t * HC, E, E, h.rms_eps);
        }
    };
    auto hc_lo_all = [&](int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_hc_lo_b, T, kSmBlock, 0, I.pb_li, I.pb_lo, I.pb_inj, hc_lr, h.hc, 1.0f / (float)h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, I.pb_li + (size_t)t * (hc_lr + h.hc),
                          I.pb_lo + (size_t)t * hc_lr, I.pb_inj + (size_t)t * h.hc,
                          hc_lr, h.hc, 1.0f / (float)h.hc);
        }
    };
    auto hc_mix_all = [&](int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_hc_mix_b, dim3(cdiv(E, kSmBlock), T), kSmBlock, 0, I.pb_xn, I.pb_gate, I.pb_cur, E, h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0,
                          I.pb_xn + (size_t)t * HC, I.pb_gate + (size_t)t * HC,
                          I.pb_cur + (size_t)t * E, E, h.hc);
        }
    };
    auto hc_combine_all = [&](int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_hc_combine_b, dim3(cdiv(E, kSmBlock), T), kSmBlock, 0, I.pb_res, I.pb_blk, I.pb_inj, E, h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_hc_combine, cdiv(E, kSmBlock), kSmBlock, 0,
                          I.pb_res + (size_t)t * HC, I.pb_blk + (size_t)t * E,
                          I.pb_inj + (size_t)t * h.hc, E, h.hc);
        }
    };

    // Proiezione batched Y[t][r] = W[r].X[t]. GEMM a tile se applicabile, altrimenti il vecchio k_matvec_batch.
    // Q4_PF_GEMM=0 ripristina sempre il vecchio percorso. Il GEMM NON e' bit-identico a row_dot (ordine di somma e
    // dequant diversi): attese differenze ~1e-6 relative.
    static const bool pf_gemm_env = [] { const char* e = getenv("Q4_PF_GEMM"); return !e || atoi(e) != 0; }();
    auto mvb = [&](const Dev& w, const float* x, float* y, int Kd, int rows, int T) {
        bool use_gemm = pf_gemm_env && T >= 16 && rows >= 16 && (Kd % 32) == 0 && (((uintptr_t)x & 15) == 0);
        switch (w.type) {
            case 0: case 1: case 30: case 8: case 20: break;
            case 12: case 13: case 14: if (Kd % 256 != 0) use_gemm = false; break;
            default: use_gemm = false; break;
        }
        if (use_gemm) {
            Q4_LAUNCH(gk::k_gemm_batch, dim3(cdiv(T, gk::kGemmBT), cdiv(rows, gk::kGemmBR)), gk::kGemmThreads,
                      gk::kGemmSmem, w.type, w.p, w.rb, Kd, rows, x, y, T);
        } else {
            const int nl = pick_nl(w.type, Kd);
            const int rpb = (kMvBlock / 32) * (32 / nl);
            Q4_LAUNCH(gk::k_matvec_batch, dim3(cdiv(rows, rpb), T), kMvBlock, xs_bytes(Kd),
                      w.type, w.p, w.rb, Kd, rows, x, y, T, nl);
        }
    };

    // batched scratch: allocate once, reuse across chunks
    // layout: [CS * size] for each buffer
    if (I.pb_alloc && I.pb_cs < CS) {
        float* pp_list[] = {I.pb_emb,I.pb_res,I.pb_xn,I.pb_cur,I.pb_blk,I.pb_li,I.pb_lo,I.pb_inj,I.pb_gate,I.pb_qkvz,I.pb_ba,I.pb_beta,I.pb_g,I.pb_conv,I.pb_o,I.pb_fin,I.pb_qf,I.pb_q,I.pb_gattn,I.pb_kraw,I.pb_vraw,I.pb_att,I.pb_rl,I.pb_hgu,I.pb_oexp,I.pb_gs,I.pb_us,I.pb_osh,I.pb_sg,I.pb_wts,I.pb_ple};
        for (int i = 0; i < 31; ++i) I.release(pp_list[i]);
        I.release(I.pb_ids);
        I.pb_alloc = false; I.pb_cs = 0;
    }
    if (!I.pb_alloc || I.pb_cs < CS) {
        auto palloc = [&](size_t n) -> float* {
            void* p = dmalloc(n * sizeof(float));
            I.dev_allocs.push_back(p);
            return (float*)p;
        };
        auto palloc_i = [&](size_t n) -> int* {
            void* p = dmalloc(n * sizeof(int));
            I.dev_allocs.push_back(p);
            return (int*)p;
        };
        I.pb_emb   = palloc((size_t)CS * E);
        I.pb_res   = palloc((size_t)CS * HC);
        I.pb_xn    = palloc((size_t)CS * HC);
        I.pb_cur   = palloc((size_t)CS * E);
        I.pb_blk   = palloc((size_t)CS * E);
        I.pb_li    = palloc((size_t)CS * (hc_lr + h.hc));
        I.pb_lo    = palloc((size_t)CS * hc_lr);
        I.pb_inj   = palloc((size_t)CS * h.hc);
        I.pb_gate  = palloc((size_t)CS * HC);
        I.pb_qkvz  = palloc((size_t)CS * (conv_dim + val_dim));
        I.pb_ba    = palloc((size_t)CS * 2 * NV);
        I.pb_beta  = palloc((size_t)CS * NV);
        I.pb_g     = palloc((size_t)CS * NV);
        I.pb_conv  = palloc((size_t)CS * conv_dim);
        I.pb_o     = palloc((size_t)CS * val_dim);
        I.pb_fin   = palloc((size_t)CS * val_dim);
        I.pb_qf    = palloc((size_t)CS * 2 * qh);
        I.pb_q     = palloc((size_t)CS * qh);
        I.pb_gattn = palloc((size_t)CS * qh);
        I.pb_kraw  = palloc((size_t)CS * kvd);
        I.pb_vraw  = palloc((size_t)CS * kvd);
        I.pb_att   = palloc((size_t)CS * qh);
        I.pb_rl    = palloc((size_t)CS * NE);
        I.pb_hgu   = palloc((size_t)CS * K * FF);
        I.pb_oexp  = palloc((size_t)CS * K * E);
        I.pb_gs    = palloc((size_t)CS * FS);
        I.pb_us    = palloc((size_t)CS * FS);
        I.pb_osh   = palloc((size_t)CS * E);
        I.pb_sg    = palloc((size_t)CS);
        I.pb_ids   = palloc_i((size_t)CS * NL * K);
        I.pb_wts   = palloc((size_t)CS * NL * K);
        I.pb_ple   = palloc((size_t)CS * std::max<size_t>(1, (size_t)h.ple_n_heads * h.ple_head_dim));
        I.pb_cs    = CS;
        I.pb_alloc = true;
    }

    // 1. dequant the WHOLE prompt on host, then upload to VRAM in ONE bulk H2D transfer.
    // The chunk loop below reads the embeddings from device memory (pb_prompt_emb), so there is
    // no per-chunk H2D sync. This is the "move all context to VRAM, then start the prefill" path.
    if (I.pb_prompt_n < n) {
        I.release(I.pb_prompt_emb);
        I.pb_prompt_emb = nullptr; I.pb_prompt_n = 0;   // se dmalloc lancia, niente puntatore appeso
        I.pb_prompt_emb = (float*)dmalloc((size_t)n * E * sizeof(float));
        I.dev_allocs.push_back((void*)I.pb_prompt_emb);
        I.pb_prompt_n = n;
    }
    {
        std::vector<float> h_emb_all((size_t)n * E, 0.0f);
        for (int t = 0; t < n; ++t) {
            const int tok = tokens[t];
            if (tok < 0 || tok >= h.n_vocab) throw std::runtime_error("prefill: token out of vocab");
            dequant_tensor_row(*I.m.tok_embd, tok, h_emb_all.data() + (size_t)t * E);
        }
        h2d(I.pb_prompt_emb, h_emb_all.data(), (size_t)n * E * sizeof(float));
    }

    for (int off = 0; off < n; off += CS) {
        const int T = std::min(CS, n - off);  // tokens in this chunk

        // embeddings del t-esim token di quest chunk, sull device
        const float* emb = I.pb_prompt_emb + (size_t)off * E;

        // 2. broadcast embeddings to residual [T * HC]
        // k_bcast: res[i] = emb[i % E] for i < E*hc. Batched: grid.y = T
        if (pf_hc) {
            Q4_LAUNCH(gk::k_bcast_b, dim3(cdiv(HC, kSmBlock), T), kSmBlock, 0, emb, I.pb_res, E, h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_bcast, cdiv(HC, kSmBlock), kSmBlock, 0,
                          emb + (size_t)t * E, I.pb_res + (size_t)t * HC, E, h.hc);
        }

        // 3. PLE gather (sequential per token, needs n-gram history)
        // done inside the layer loop below (at ple_layer)

        // 4. per-layer forward
        for (int il = 0; il < NL; ++il) {
            const Impl::LayerDev& L = I.ld[il];

            // PLE block (sequential: updates res per token with n-gram state)
            if (il == h.ple_layer) {
                const auto pos0 = I.pos;
                const auto p1 = I.prev1, p2 = I.prev2;
                const bool graph = I.graph_on;
                I.graph_on = false;   // ple_block deve usare la pos dell'host, non d_pos
                for (int t = 0; t < T; ++t) {
                    const int tok = tokens[off + t];
                    I.ple_gather(tok);  // uploads to d_ple_emb (single token)
                    // PLE uses d_res (single token): copy from batch
                    d2d(I.d_res, I.pb_res + (size_t)t * HC, (size_t)HC * sizeof(float));
                    I.ple_block(il);   // writes into d_res
                    d2d(I.pb_res + (size_t)t * HC, I.d_res, (size_t)HC * sizeof(float));
                    I.prev2 = I.prev1;
                    I.prev1 = tok;
                    ++I.pos;
                }
                // ripristina: gli altri layer e il passo 5 partono dall'inizio del chunk
                I.pos = pos0; I.prev1 = p1; I.prev2 = p2;
                I.graph_on = graph;
            }

            // --- HC attn mix (batched) ---
            hc_rmsnorm(L.hc_attn_norm, T);
            // batched projection: down_inject
            mvb(L.hc_attn_di, I.pb_xn, I.pb_li, HC, hc_lr + h.hc, T);
            hc_lo_all(T);
            // batched projection: up
            mvb(L.hc_attn_up, I.pb_lo, I.pb_gate, hc_lr, HC, T);
            hc_mix_all(T);

            // --- attention or deltanet ---
            if (h.recr(il)) {
                // batched projections
                mvb(L.qkv_gate,   I.pb_cur, I.pb_qkvz, E, conv_dim + val_dim, T);
                mvb(L.beta_alpha, I.pb_cur, I.pb_ba,   E, 2 * NV,             T);
                // DeltaNet parallelo sui token: gates/conv/l2norm/norm batched; la ricorrenza dello stato gira in UN kernel che
                // porta avanti ogni riga di stato per tutti i T token (niente copie d2d, niente lancio per token).
                if (pf_dn) {
                    Q4_LAUNCH(gk::k_dn_gates_b, T, kSmBlock, 0, I.pb_ba, L.dt_bias, L.ssm_a, I.pb_beta, I.pb_g, NV);
                    Q4_LAUNCH(gk::k_dn_conv_b, cdiv(conv_dim, kSmBlock), kSmBlock, 0,
                              I.pb_qkvz, L.conv1d, I.st_conv[il], I.pb_conv, conv_dim, I.kc, T, conv_dim + val_dim);
                    Q4_LAUNCH(gk::k_l2norm_gb, dim3(2 * h.ssm_n_group, T), kSmBlock, gk::kRed,
                              I.pb_conv, I.pb_conv, S, h.rms_eps, conv_dim);
                    Q4_LAUNCH(gk::k_dn_recur_seq, dim3(cdiv(S, kSmBlock / 32), NV), kSmBlock, 0,
                              I.st_ssm[il], I.pb_conv, I.pb_g, I.pb_beta, I.pb_o, h.ssm_n_group, S, I.key_dim,
                              T, conv_dim, NV, val_dim);
                    Q4_LAUNCH(gk::k_dn_norm_b, dim3(NV, T), kSmBlock, gk::kRed,
                              I.pb_o, I.pb_qkvz + conv_dim, L.ssm_norm, I.pb_fin, S, h.rms_eps, val_dim, conv_dim + val_dim);
                } else
                // percorso per-token originale (Q4_PF_DN=0)
                for (int t = 0; t < T; ++t) {
                    d2d(I.d_ba, I.pb_ba + (size_t)t * 2 * NV, (size_t)2 * NV * sizeof(float));
                    Q4_LAUNCH(gk::k_dn_gates, 1, kSmBlock, 0, I.d_ba, L.dt_bias, L.ssm_a, I.d_beta, I.d_g, NV);
                    d2d(I.d_qkvz, I.pb_qkvz + (size_t)t * (conv_dim + val_dim), (size_t)(conv_dim + val_dim) * sizeof(float));
                    Q4_LAUNCH(gk::k_dn_conv, cdiv(conv_dim, kSmBlock), kSmBlock, 0,
                              I.d_qkvz, L.conv1d, I.st_conv[il], I.d_conv, conv_dim, I.kc);
                    Q4_LAUNCH(gk::k_l2norm_g, 2 * h.ssm_n_group, kSmBlock, gk::kRed, I.d_conv, I.d_conv, S, h.rms_eps);
                    Q4_LAUNCH(gk::k_dn_recur, dim3(cdiv(S, kSmBlock / 32), NV), kSmBlock, (size_t)2 * S * sizeof(float),
                              I.st_ssm[il], I.d_conv, I.d_g, I.d_beta, I.d_o, h.ssm_n_group, S, I.key_dim);
                    d2d(I.d_qkvz + conv_dim, I.pb_qkvz + (size_t)t * (conv_dim + val_dim) + conv_dim, (size_t)val_dim * sizeof(float));
                    Q4_LAUNCH(gk::k_dn_norm, NV, kSmBlock, gk::kRed, I.d_o, I.d_qkvz + conv_dim, L.ssm_norm, I.d_fin, S, h.rms_eps);
                    d2d(I.pb_fin + (size_t)t * val_dim, I.d_fin, (size_t)val_dim * sizeof(float));
                }
                // batched ssm_out projection
                mvb(L.ssm_out, I.pb_fin, I.pb_blk, val_dim, E, T);
            } else {
                // batched QKV projections
                mvb(L.attn_q, I.pb_cur, I.pb_qf,   E, 2 * qh, T);
                mvb(L.attn_k, I.pb_cur, I.pb_kraw, E, kvd,    T);
                mvb(L.attn_v, I.pb_cur, I.pb_vraw, E, kvd,    T);
                // QSA prefill: riempie idx_raw e idx_pool per le posizioni [pos, pos+T) come fa qsa_indexer() nel decode.
                // k_matvec_batch scrive y[t*rows + r]: stesso layout di idx_raw (D float per token, contiguo).
                if (I.qsa_on) {
                    const int D = I.idx_dim, kp = I.idx_kpool;
                    mvb(L.idx_k, I.pb_cur, I.idx_raw[il] + (size_t)I.pos * D, E, D, T);
                    // pool completate in questo chunk: p in [pos/kp, (pos+T)/kp - 1]
                    const int p0 = I.pos / kp, p1 = (I.pos + T) / kp - 1;
                    if (p1 >= p0)
                        Q4_LAUNCH(gk::k_idx_pool, p1 - p0 + 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float),
                                  I.idx_raw[il], L.ikn, I.idx_pool[il], p0, h.rope_base, h.rms_eps, D, h.rope_dim, kp);
                }
                // Attention parallela sui token: 1) K/V (e query/gate) di tutti i T token in cache con un lancio, 2) attention
                // causale di tutti i token con un lancio (token t -> posizione I.pos + t, vede le chiavi [0..I.pos+t]).
                // Un blocco = (kv-head, token): le G teste GQA condividono la lettura della cache. Niente split-K/scratch per token.
                if (pf_att) {
                    const float att_scale = 1.0f / sqrtf((float)h.head_dim);
                    const size_t pf_smem = (size_t)(pf_G * (gk::kAttnChunk + 2 * h.head_dim) + 32) * sizeof(float);
                    if (I.kv_q8) {
                        Q4_LAUNCH(gk::k_attn_prep_q8_b, dim3(h.n_head + h.n_head_kv, T), kSmBlock,
                                  (size_t)(2 * h.head_dim + 32) * sizeof(float),
                                  I.pb_qf, I.pb_kraw, I.pb_vraw, L.qn, L.kn,
                                  I.pb_q, I.pb_gattn, I.kq8[il], I.vq8[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, I.pos,
                                  h.rope_base, h.rms_eps, h.n_head_kv, I.kv_seg);
                        Q4_LAUNCH(gk::k_attn_pf_q8, dim3(h.n_head_kv, T), kSmBlock, pf_smem,
                                  I.pb_q, I.kq8[il], I.vq8[il], I.pb_gattn, I.pb_att,
                                  h.n_head, h.n_head_kv, h.head_dim, I.pos, gk::kAttnChunk, att_scale, I.kv_seg);
                    } else {
                        Q4_LAUNCH(gk::k_attn_prep_b, dim3(h.n_head + h.n_head_kv, T), kSmBlock,
                                  (size_t)(h.head_dim + 32) * sizeof(float),
                                  I.pb_qf, I.pb_kraw, I.pb_vraw, L.qn, L.kn,
                                  I.pb_q, I.pb_gattn, I.kcache[il], I.vcache[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, I.pos,
                                  h.rope_base, h.rms_eps);
                        Q4_LAUNCH(gk::k_attn_pf, dim3(h.n_head_kv, T), kSmBlock, pf_smem,
                                  I.pb_q, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                  h.n_head, h.n_head_kv, h.head_dim, kvd, I.pos, gk::kAttnChunk, att_scale);
                    }
                } else
                // percorso per-token originale (Q4_PF_ATT=0): causal attention token per token
                for (int t = 0; t < T; ++t) {
                    const int p = I.pos + t;  // position in KV cache
                    d2d(I.d_qf, I.pb_qf + (size_t)t * 2 * qh, (size_t)2 * qh * sizeof(float));
                    d2d(I.d_kraw, I.pb_kraw + (size_t)t * kvd, (size_t)kvd * sizeof(float));
                    d2d(I.d_vraw, I.pb_vraw + (size_t)t * kvd, (size_t)kvd * sizeof(float));
                    // attn_prep writes K/V to cache at position p
                    if (I.kv_q8) {
                        Q4_LAUNCH(gk::k_attn_prep_q8, h.n_head + h.n_head_kv, kSmBlock,
                                  (size_t)(2 * h.head_dim + 32) * sizeof(float),
                                  I.d_qf, I.d_kraw, I.d_vraw, L.qn, L.kn,
                                  I.d_q, I.d_gattn, I.kq8[il], I.vq8[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, p, nullptr,
                                  h.rope_base, h.rms_eps, h.n_head_kv, I.kv_seg);
                        const int ns = (p + gk::kAttnChunk) / gk::kAttnChunk;
                        Q4_LAUNCH(gk::k_attn_part_q8, dim3(h.n_head, ns), kSmBlock,
                                  (size_t)(gk::kAttnChunk + h.head_dim + 32) * sizeof(float),
                                  I.d_q, I.kq8[il], I.vq8[il], I.d_pm, I.d_pl, I.d_pacc,
                                  h.n_head, h.n_head_kv, h.head_dim, p, nullptr, ns,
                                  1.0f / sqrtf((float)h.head_dim), I.kv_seg);
                        Q4_LAUNCH(gk::k_attn_comb, h.n_head, kSmBlock, (size_t)(ns + 32) * sizeof(float),
                                  I.d_pm, I.d_pl, I.d_pacc, I.d_gattn, I.d_att, h.head_dim, ns);
                    } else {
                        Q4_LAUNCH(gk::k_attn_prep, h.n_head + h.n_head_kv, kSmBlock,
                                  (size_t)(h.head_dim + 32) * sizeof(float),
                                  I.d_qf, I.d_kraw, I.d_vraw, L.qn, L.kn,
                                  I.d_q, I.d_gattn, I.kcache[il], I.vcache[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, p, nullptr,
                                  h.rope_base, h.rms_eps);
                        const int ns = (p + gk::kAttnChunk) / gk::kAttnChunk;
                        Q4_LAUNCH(gk::k_attn_part, dim3(h.n_head, ns), kSmBlock,
                                  (size_t)(gk::kAttnChunk + h.head_dim + 32) * sizeof(float),
                                  I.d_q, I.kcache[il], I.vcache[il], I.d_pm, I.d_pl, I.d_pacc,
                                  h.n_head, h.n_head_kv, h.head_dim, kvd, p, nullptr, ns,
                                  1.0f / sqrtf((float)h.head_dim));
                        Q4_LAUNCH(gk::k_attn_comb, h.n_head, kSmBlock, (size_t)(ns + 32) * sizeof(float),
                                  I.d_pm, I.d_pl, I.d_pacc, I.d_gattn, I.d_att, h.head_dim, ns);
                    }
                    d2d(I.pb_att + (size_t)t * qh, I.d_att, (size_t)qh * sizeof(float));
                }
                // batched output projection
                mvb(L.attn_o, I.pb_att, I.pb_blk, qh, E, T);
            }

            // --- HC attn combine ---
            hc_combine_all(T);

            // --- HC ffn mix (batched) ---
            hc_rmsnorm(L.hc_ffn_norm, T);
            mvb(L.hc_ffn_di, I.pb_xn, I.pb_li, HC, hc_lr + h.hc, T);
            hc_lo_all(T);
            mvb(L.hc_ffn_up, I.pb_lo, I.pb_gate, hc_lr, HC, T);
            hc_mix_all(T);

            // --- MoE (batched projections, per-token routing/experts) ---
            mvb(L.gate_inp, I.pb_cur, I.pb_rl, E, NE, T);
            // shared expert: gate/up (valori grezzi; la silu*mul la fa k_silu_mul_batch piu' sotto)
            mvb(L.gate_shexp, I.pb_cur, I.pb_gs, E, FS, T);
            mvb(L.up_shexp,   I.pb_cur, I.pb_us, E, FS, T);
            mvb(L.gate_inp_shexp, I.pb_cur, I.pb_sg, E, 1, T);   // rows=1 => fallback automatico al vecchio kernel
            // Router batch: un lancio per l'intero chunk.
            {
                int* ids_base = I.pb_ids + (size_t)il * K;
                float* wts_base = I.pb_wts + (size_t)il * K;
                Q4_LAUNCH(gk::k_router_topk_batch, T, kSmBlock,
                          (size_t)(NE + 96) * sizeof(float),
                          I.pb_rl, NE, K, ids_base, wts_base, NL * K, T);
            }
            // MoE batched: tutti i token del chunk in un singolo lancio.
            {
                const int* ids_base = I.pb_ids + (size_t)il * K;
                const int ids_stride = NL * K;

                const float* wts_base = I.pb_wts + (size_t)il * K;
                const int wts_stride = NL * K;

                const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E));
                const int nld = pick_nl(L.td, FF);

                const int rpbg = (kMvBlock >> 5) * (32 / nlg);
                const int rpbd = (kMvBlock >> 5) * (32 / nld);

                Q4_LAUNCH(gk::k_moe_gate_up_batch,
                    dim3(cdiv(FF, rpbg), K, T),
                    kMvBlock, xs_bytes(E),
                    L.tg, L.tu, L.gtab, L.utab,
                    ids_base, ids_stride,
                    E, FF, L.rbg, L.rbu,
                    I.pb_cur, I.pb_hgu, nlg);


                Q4_LAUNCH(gk::k_silu_mul_batch,
                    dim3(cdiv(FS, kSmBlock), 1, T),
                    kSmBlock, 0,
                    I.pb_gs, I.pb_us, FS);

                // shared expert: down
                mvb(L.down_shexp, I.pb_gs, I.pb_osh, FS, E, T);

                Q4_LAUNCH(gk::k_moe_down_combine_batch,
                    dim3(cdiv(E, rpbd), 1, T),
                    kMvBlock, xs_bytes(FF),
                    L.td, L.dtab,
                    ids_base, ids_stride,
                    wts_base, wts_stride,
                    FF, E, K, L.rbd,
                    I.pb_hgu, I.pb_osh, I.pb_sg,
                    I.pb_blk, nld);
            }

            // --- HC ffn combine ---
            hc_combine_all(T);
        }

        // 5. advance position and PLE history for all tokens in chunk
        for (int t = 0; t < T; ++t) {
            I.prev2 = I.prev1;
            I.prev1 = tokens[off + t];
            ++I.pos;
        }
    }

    // 6. final LM head: only last token's residual
    if (!want_logits) return nullptr;
    // copy last token's residual to d_res for the output head
    d2d(I.d_res, I.pb_res + (size_t)((n - 1) % CS) * HC, (size_t)HC * sizeof(float));
    // HC output mix
    {
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, I.d_res, I.out_hc_norm, I.d_xn, E, E, h.rms_eps);
        I.mv(I.out_down, I.d_xn, I.d_li, hc_lr);
        Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, I.d_li, I.d_lo, nullptr, hc_lr, 0, 1.0f / (float)h.hc);
        I.mv(I.out_up, I.d_lo, I.d_gate, HC);
        Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0, I.d_xn, I.d_gate, I.d_cur, E, h.hc);
    }
    I.mv(I.out_w, I.d_cur, I.d_logits, h.n_vocab);
    d2h(I.h_logits.data(), I.d_logits, (size_t)h.n_vocab * sizeof(float));
    return I.h_logits.data();
}

// ---------------------------------------------------------------------- MTP
bool GpuForward::mtp_available() const { return p_->mtp_on; }
int GpuForward::mtp_pos() const { return p_->mtp_pos; }
bool GpuForward::save_state() { return p_->save_state_(); }
bool GpuForward::restore_state(int n) { return p_->restore_state_(n); }
size_t GpuForward::state_bytes() const {
return p_->state_floats() * sizeof(float); }
bool GpuForward::state_get(StateBlob& out) { return p_->state_get_(out); }
bool GpuForward::state_put(const StateBlob& in) { return p_->state_put_(in); }
void GpuForward::mtp_reset() {
    // la cache di draft non va azzerata: le posizioni > mtp_pos non vengono lette
    p_->mtp_pos = 0;
}
const float* GpuForward::trunk_res() {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("trunk_res: Q4_MTP_GPU non attivo");
    d2h(I.h_tres.data(), I.d_tres, (size_t)I.HC * sizeof(float));
    return I.h_tres.data();
}
const float* GpuForward::mtp_step(int token, const float* trunk_res_hc) {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("MTP non attivo (serve Q4_MTP_GPU=1 e un modello col blocco nextn)");
    if (trunk_res_hc && trunk_res_hc != I.h_tres.data()) h2d(I.d_tres, trunk_res_hc, (size_t)I.HC * sizeof(float));
    return I.mtp_run(token);
}

// Warm-up della K/V di draft senza testa LM ne' d2h dei logits. res: come mtp_step (nullptr = copia gia' sul device).
void GpuForward::mtp_warm(int token, const float* trunk_res_hc) {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("MTP non attivo (serve Q4_MTP_GPU=1 e un modello col blocco nextn)");
    if (trunk_res_hc && trunk_res_hc != I.h_tres.data()) h2d(I.d_tres, trunk_res_hc, (size_t)I.HC * sizeof(float));
    I.mtp_run(token, false);
}

void GpuForward::test_matvec(const TensorInfo& w, int64_t row0, int64_t nrows, const float* x, float* y) {
    const int64_t K = w.ne[0], rb = dtype_row_bytes(w.type, K);
    uint8_t* dw = (uint8_t*)dmalloc((size_t)(nrows * rb));
    float* dx = (float*)dmalloc((size_t)K * sizeof(float));
    float* dy = (float*)dmalloc((size_t)nrows * sizeof(float));
    h2d(dw, w.data + row0 * rb, (size_t)(nrows * rb));
    h2d(dx, x, (size_t)K * sizeof(float));
    const int nl = pick_nl((int)w.type, (int)K), rpb = (kMvBlock / 32) * (32 / nl);
    Q4_LAUNCH(gk::k_matvec, cdiv(nrows, rpb), kMvBlock, xs_bytes((int)K), (int)w.type, dw, rb, (int)K, (int)nrows, dx, dy, nl);
    d2h(y, dy, (size_t)nrows * sizeof(float));
    dfree(dw);
    dfree(dx);
    dfree(dy);
}

}  // namespace q4
