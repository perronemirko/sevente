// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_kernels.cu - TU dei kernel GPU (namespace gk). Compiled by nvcc (CUDA) or g++ (-DQ4_CUDA_EMU).
#include "cuda_rt.h"
#ifndef Q4_CUDA_EMU
#include <cuda_fp16.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "forward_cuda_kernels.h"
#include "iq3s_table_cuda.h"
namespace q4 {
namespace gk {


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
__device__ __forceinline__ float fp16d(uint16_t h) { return h2f(h); }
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
Q4_CONSTANT uint8_t kIq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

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
// type: id GGUF (0 F32, 1 F16, 30 BF16, 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1, 8 Q8_0, 9 Q8_1, 12 Q4_K, 13 Q5_K,
// 14 Q6_K, 20 IQ4_NL). Layout = dequant.cpp.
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
        case 2: {   // Q4_0: half d; uint8 qs[16] (18 B) -> unita' = bloque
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
                        a += (float)((int)(q & 0xF) - 8) * xl.v[k] + (float)((int)(q >> 4) - 8) * xh.v[k];
                    }
                }
                s += d * a;
            }
            break;
        }
        case 3: {   // Q4_1: half d; half m; uint8 qs[16] (20 B)
            const int nb = K / 32;
            for (int b = lane; b < nb; b += nl) {
                const uint8_t* p = row + (size_t)b * 20;
                const float d = h2f(ld16(p)), m = h2f(ld16(p + 2));
                uint32_t w[4];
                ldw<4>(p + 4, w);
                const F4* xb = xrow4(xs, b * 32);
                float a = 0.0f, sx = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const F4 xl = xb[i], xh = xb[i + 4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t q = (w[i] >> (8 * k)) & 0xFFu;
                        a += (float)(q & 0xF) * xl.v[k] + (float)(q >> 4) * xh.v[k];
                        sx += xl.v[k] + xh.v[k];
                    }
                }
                s += d * a + m * sx;
            }
            break;
        }
        case 6: {   // Q5_0: half d; uint32 qh (bit j = 5a bit di lo j, bit j+16 di hi j); uint8 qs[16]
            const int nb = K / 32;
            for (int b = lane; b < nb; b += nl) {
                const uint8_t* p = row + (size_t)b * 22;
                const float d = h2f(ld16(p));
                uint32_t hq, w[4];
                ldw<1>(p + 2, &hq);
                ldw<4>(p + 6, w);
                const F4* xb = xrow4(xs, b * 32);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const F4 xl = xb[i], xh = xb[i + 4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int j = i * 4 + k;   // byte di qs: bit j -> lo, bit j+16 -> hi
                        const uint32_t q = (w[i] >> (8 * k)) & 0xFFu;
                        const int lo = (int)(q & 0xF) + (((hq >> j) & 1u) ? 16 : 0) - 16;
                        const int hi = (int)(q >> 4) + ((((hq >> 16) >> j) & 1u) ? 16 : 0) - 16;
                        a += (float)lo * xl.v[k] + (float)hi * xh.v[k];
                    }
                }
                s += d * a;
            }
            break;
        }
        case 7: {   // Q5_1: half d; half m; uint32 qh; uint8 qs[16]
            const int nb = K / 32;
            for (int b = lane; b < nb; b += nl) {
                const uint8_t* p = row + (size_t)b * 24;
                const float d = h2f(ld16(p)), m = h2f(ld16(p + 2));
                uint32_t hq, w[4];
                ldw<1>(p + 4, &hq);
                ldw<4>(p + 8, w);
                const F4* xb = xrow4(xs, b * 32);
                float a = 0.0f, sx = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const F4 xl = xb[i], xh = xb[i + 4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int j = i * 4 + k;
                        const uint32_t q = (w[i] >> (8 * k)) & 0xFFu;
                        a += ((float)(q & 0xF) + (((hq >> j) & 1u) ? 16.0f : 0.0f)) * xl.v[k] +
                             ((float)(q >> 4) + ((((hq >> 16) >> j) & 1u) ? 16.0f : 0.0f)) * xh.v[k];
                        sx += xl.v[k] + xh.v[k];
                    }
                }
                s += d * a + m * sx;
            }
            break;
        }
        case 9: {   // Q8_1: half d; half s; int8 qs[32] (36 B)
            const int nb = K / 32;
            for (int b = lane; b < nb; b += nl) {
                const uint8_t* p = row + (size_t)b * 36;
                const float d = h2f(ld16(p));
                uint32_t w[8];
                ldw<8>(p + 4, w);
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
        case 11: {   // Q3_K: unita' = (blocco, gruppo da 16)
            const int nu = (K / 256) * 16;
            for (int u = lane; u < nu; u += nl) {
                const int b = u >> 4, g = u & 15;
                const uint8_t* p = row + (size_t)b * 110;
                const float d = h2f(ld16(p + 108));
                const uint8_t* hm = p;
                const uint8_t* q = p + 32;
                const uint8_t* sc = p + 96;
                const int lo = (sc[g % 8] >> ((g / 8) * 4)) & 0xF;
                const int hi = (sc[8 + g % 4] >> ((g / 4) * 2)) & 3;
                const float dl = d * (float)(lo | (hi << 4)) - d * 32.0f;
                float a = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int jj = g * 16 + j;
                    const int bb = jj / 128, s = (jj % 128) / 32, l = jj % 32;
                    const int ql = (q[bb * 32 + l] >> (s * 2)) & 3;
                    const int m = jj / 32, l2 = jj % 32;
                    const int qh = ((hm[l2] >> m) & 1) ^ 1;
                    a += (float)(ql - (qh << 2)) * xs[xphys(b * 256 + jj)];
                }
                s += dl * a;
            }
            break;
        }
        case 21: {   // IQ3_S: unita' = (blocco, gruppo da 32)
            const int nu = (K / 256) * 8;
            for (int u = lane; u < nu; u += nl) {
                const int b = u >> 3, half = u & 7;
                const uint8_t* p = row + (size_t)b * 110;
                const float d = h2f(ld16(p));
                // IQ3_S: qs[64] condiviso tra 8 halves -> ogni half usa qs[half*8:(half+1)*8]
                // qh[8]: ogni half usa qh[half*2:(half+1)*2]
                // signs[32]: ogni half usa signs[half*4:(half+1)*4]
                const uint8_t* qs = p + 2 + (size_t)half * 8;
                const uint8_t* qh = p + 66 + (size_t)half;  // ONE byte per half (CPU: qh += 2 per PAIR)
                const uint8_t* sgn = p + 74 + (size_t)half * 4;
                // scale: 4 bytes per blocco, ogni byte split in low/high nibble per due halves consecutive
                const int sidx = half >> 1;
                const uint8_t sb = *(const uint8_t*)(p + 106 + sidx);
                const float scale = d * (float)(1 + 2.0f * ((half & 1) ? (sb >> 4) : (sb & 0x0F)));
                float a = 0.0f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = iq3s_grid_c[qs[2 * l] | ((qh[0] << (8 - 2 * l)) & 256)];
                    const uint32_t g2 = iq3s_grid_c[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
                    const int base = b * 256 + half * 32 + l * 8;
                    for (int j = 0; j < 4; ++j) {
                        const float v1 = (float)((g1 >> (8 * j)) & 0xFF) * ((sgn[l] & kIq2xs[j]) ? -1.0f : 1.0f);
                        const float v2 = (float)((g2 >> (8 * j)) & 0xFF) * ((sgn[l] & kIq2xs[j + 4]) ? -1.0f : 1.0f);
                        a += v1 * xs[xphys(base + j)] + v2 * xs[xphys(base + j + 4)];
                    }
                }
                s += scale * a;
            }
            break;
        }
        case 23: {   // IQ4_XS: unita' = (blocco, grupo da 32)
            const int nu = (K / 256) * 8;
            for (int u = lane; u < nu; u += nl) {
                const int b = u >> 3, g = u & 7;
                const uint8_t* p = row + (size_t)b * 136;
                const float d = h2f(ld16(p));
                const uint16_t sh = ld16(p + 2);
                const uint8_t* sl = p + 4;
                const int lo = (sl[g / 2] >> ((g % 2) * 4)) & 0xF;
                const int hi = (sh >> (2 * g)) & 3;
                const float dl = d * (float)(lo | (hi << 4)) - d * 32.0f;
                uint32_t w[4];
                ldw<4>(p + 8 + g * 16, w);
                const F4* xb = xrow4(xs, b * 256 + g * 32);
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
                s += dl * a;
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

// Come k_matvec ma con offset di riga letto da device (graph mode): y[*dpos * row_stride + r].
// Usato da qsa_indexer per scrivere idx_raw[pos*D .. pos*D+D) senza dipendere da pos host.
__global__ void k_matvec_pos(int type, const uint8_t* w, int64_t row_bytes, int K, int rows,
                             const float* x, float* y, int nl, const int* dpos, int64_t row_stride) {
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
    if (sub == 0 && r < rows) y[(int64_t)(*dpos) * row_stride + r] = s;
}

// Matvec FUSA (Q4_FUSE=1): fino a 4 matvec indipendenti con lo stesso x e lo stesso K in un solo lancio. Ogni segmento ha
// tipo, puntatore, righe e nl propri; i blocchi della griglia sono assegnati ai segmenti in sequenza (b0 = primo blocco).
// Per ogni riga la somma e' identica a k_matvec (stesso row_dot, stesso nl): risultati bit-identici.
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
        case 2: {   // Q4_0
            const uint8_t* p = row + (size_t)(k0 >> 5) * 18;
            const float d = h2f(ld16(p));
            uint32_t w[2];
            ldw<2>(p + 2 + 8 * (part & 1), w);
            const int sh = (part >> 1) * 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = (w[i >> 2] >> (8 * (i & 3) + sh)) & 0xFu;
                o[i] = d * (float)((int)q - 8);
            }
            break;
        }
        case 3: {   // Q4_1
            const uint8_t* p = row + (size_t)(k0 >> 5) * 20;
            const float d = h2f(ld16(p)), m = h2f(ld16(p + 2));
            uint32_t w[2];
            ldw<2>(p + 4 + 8 * (part & 1), w);
            const int sh = (part >> 1) * 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = (w[i >> 2] >> (8 * (i & 3) + sh)) & 0xFu;
                o[i] = d * (float)q + m;
            }
            break;
        }
        case 6: {   // Q5_0
            const uint8_t* p = row + (size_t)(k0 >> 5) * 22;
            const float d = h2f(ld16(p));
            uint32_t hq, w[2];
            ldw<1>(p + 2, &hq);
            ldw<2>(p + 6 + 8 * (part & 1), w);
            const int sh = (part >> 1) * 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = 8 * part + i;   // element in block: qh bit e = 5a bit
                const uint32_t q = (w[i >> 2] >> (8 * (i & 3) + sh)) & 0xFu;
                const int hi = (int)((hq >> e) & 1u) << 4;
                o[i] = d * (float)((int)q + hi - 16);
            }
            break;
        }
        case 7: {   // Q5_1
            const uint8_t* p = row + (size_t)(k0 >> 5) * 24;
            const float d = h2f(ld16(p)), m = h2f(ld16(p + 2));
            uint32_t hq, w[2];
            ldw<1>(p + 4, &hq);
            ldw<2>(p + 8 + 8 * (part & 1), w);
            const int sh = (part >> 1) * 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = 8 * part + i;
                const uint32_t q = (w[i >> 2] >> (8 * (i & 3) + sh)) & 0xFu;
                const int hi = (int)((hq >> e) & 1u) << 4;
                o[i] = d * (float)((int)q + hi) + m;
            }
            break;
        }
        case 9: {   // Q8_1: half d; half s; int8 qs[32]
            const uint8_t* p = row + (size_t)(k0 >> 5) * 36;
            const float d = h2f(ld16(p));
            uint32_t w[2];
            ldw<2>(p + 4 + 8 * part, w);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int8_t q = (int8_t)(w[i >> 2] >> (8 * (i & 3)));
                o[i] = d * (float)q;
            }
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
        case 11: {  // Q3_K: slab = chunk c (0..3) da 32 della meta' nn (0..1) del blocco
            const int b = k0 >> 8, e = k0 & 255, nn = e >> 7, c = (e >> 5) & 3;
            const uint8_t* p = row + (size_t)b * 110;
            const float d = h2f(ld16(p + 108));
            const uint8_t* hm = p;
            const uint8_t* q = p + 32;
            const uint8_t* sc = p + 96;
            const int lo = (sc[c % 8] >> ((c / 8) * 4)) & 0xF;
            const int hi = (sc[8 + c % 4] >> ((c / 4) * 2)) & 3;
            const float dl = d * (float)(lo | (hi << 4)) - d * 32.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int jj = nn * 128 + c * 32 + 8 * part + i;
                const int bb = jj / 128, s = (jj % 128) / 32, l = jj % 32;
                const int ql = (q[bb * 32 + l] >> (s * 2)) & 3;
                const int m = jj / 32, l2 = jj % 32;
                const int qh = ((hm[l2] >> m) & 1) ^ 1;
                o[i] = dl * (float)(ql - (qh << 2));
            }
            break;
        }
        case 21: {  // IQ3_S: slab = meta' (0..1) di un gruppo da 32 (half)
            const int b = k0 >> 8, e = k0 & 255, half = e >> 5;
            const uint8_t* p = row + (size_t)b * 110;
            const float d = h2f(ld16(p));
            // qs: avanza di 8 byte per half (come CPU deq_iq3_s)
            const uint8_t* qs = p + 2 + half * 8;
            const uint8_t* qh = p + 66 + half;  // ONE byte per half (CPU: qh += 2 per PAIR of halves)
            const uint8_t* sgn = p + 74 + half * 4;
            // scale: 4 bytes per blocco, ogni byte split in low/high nibble per due halves (come CPU scales[ib32/2])
            const uint8_t* sc = p + 106;
            const int sidx = half >> 1;
            const float scale = d * (float)(1 + 2.0f * ((half & 1) ? (sc[sidx] >> 4) : (sc[sidx] & 0x0F)));
            // layout di 32 element di una half (cf. deq_iq3_s / row_dot): element l*8+j (j<4) -> g1 byte j,
            // element l*8+4+j -> g2 byte j. A slab da 8 = l = part, j = i & 3, g = (i < 4) ? g1 : g2.
            const int l = part;
            const uint32_t g1 = iq3s_grid_c[qs[2 * l] | ((qh[0] << (8 - 2 * l)) & 256)];
            const uint32_t g2 = iq3s_grid_c[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t g = (i < 4) ? g1 : g2;
                const float v = (float)((g >> (8 * (i & 3))) & 0xFF) * ((sgn[l] & kIq2xs[i]) ? -1.0f : 1.0f);
                o[i] = scale * v;
            }
            break;
        }
        case 23: {  // IQ4_XS: slab = meta' part (0..3) da 8 del grupo da 32 (g)
            const int b = k0 >> 8, e = k0 & 255, g = e >> 5;
            const uint8_t* p = row + (size_t)b * 136;
            const float d = h2f(ld16(p));
            const uint16_t sh = ld16(p + 2);
            const uint8_t* sl = p + 4;
            const uint8_t* q = p + 8;
            const int lo = (sl[g / 2] >> ((g % 2) * 4)) & 0xF;
            const int hi = (sh >> (2 * g)) & 3;
            const float dl = d * (float)(lo | (hi << 4)) - d * 32.0f;
            const int sh4 = (part >> 1) * 4, qb = g * 16 + (part & 1) * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                o[i] = dl * (float)kIq4[(q[qb + i] >> sh4) & 0xF];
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

// ------------------------------------------------------------------ MoE raggruppato per esperto (prefill)
// k_moe_bucket: ordina le coppie p = t*K + slot per esperto. 1 blocco, smem dinamica = T*K int.
//   eoff[NE+1]: prefisso per esperto; list[T*K]: le p ordinate per esperto (p crescente dentro l'esperto => deterministico);
//   tiles[i] = (esperto << 16) | indice del blocco da btm token dell'esperto (solo tile non vuote); ntiles[0] = quante.
__global__ void k_moe_bucket(const int* ids, int ids_stride, int T, int K, int NE, int btm,
                             int* eoff, int* list, int* tiles, int* ntiles) {
    Q4_DYN_SMEM(float, smf);
    int* sids = (int*)smf;
    const int tid = threadIdx.x, bd = blockDim.x, n = T * K;
    for (int p = tid; p < n; p += bd) sids[p] = ids[(size_t)(p / K) * ids_stride + (p % K)];
    __syncthreads();
    for (int e = tid; e < NE; e += bd) {
        int c = 0;
        for (int p = 0; p < n; ++p) c += (sids[p] == e) ? 1 : 0;
        eoff[e + 1] = c;
    }
    __syncthreads();
    if (tid == 0) {
        eoff[0] = 0;
        int nt = 0;
        for (int e = 0; e < NE; ++e) {
            const int c = eoff[e + 1];
            eoff[e + 1] = eoff[e] + c;
            for (int tt = 0; tt * btm < c; ++tt) tiles[nt++] = (e << 16) | tt;
        }
        ntiles[0] = nt;
    }
    __syncthreads();
    for (int e = tid; e < NE; e += bd) {
        int pos = eoff[e];
        for (int p = 0; p < n; ++p)
            if (sids[p] == e) list[pos++] = p;
    }
}

// gate+up raggruppati. grid = (ceil(FF/kGemmBR), max_tiles); block = kGemmThreads.
// smem: (2*kGemmBR + btm)*kGemmLD float + btm int. btm in {16,32,64}. Output: h[p*FF + r] = silu(g)*u (p = t*K + slot).
__global__ void k_moe_gate_up_grp(int tg, int tu, const uint8_t* const* gtab, const uint8_t* const* utab,
                                  const int* eoff, const int* list, const int* tiles, const int* ntiles,
                                  int K, int E, int FF, int64_t rbg, int64_t rbu, int btm,
                                  const float* x, float* h) {
    Q4_DYN_SMEM(float, sm);
    const int ti = blockIdx.y;
    if (ti >= ntiles[0]) return;   // uniforme per blocco
    const int te = tiles[ti], e = te >> 16, tt = te & 0xFFFF;
    const int off = eoff[e], ne = eoff[e + 1] - off;
    const int r0 = blockIdx.x * kGemmBR;
    float* Wg = sm;
    float* Wu = Wg + kGemmBR * kGemmLD;
    float* Xs = Wu + kGemmBR * kGemmLD;
    int* pidx = (int*)(Xs + btm * kGemmLD);
    const int tid = threadIdx.x;
    for (int i = tid; i < btm; i += blockDim.x) {
        const int q = tt * btm + i;
        pidx[i] = (q < ne) ? list[off + q] : -1;
    }
    const uint8_t* gw = gtab[e];
    const uint8_t* uw = utab[e];
    const int tx = tid & 15, ty = tid >> 4, jn = btm >> 4;
    float ag[4][4], au[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { ag[i][j] = 0.0f; au[i][j] = 0.0f; }
    __syncthreads();   // pidx pronto
    for (int k0 = 0; k0 < E; k0 += kGemmKS) {
        for (int idx = tid; idx < kGemmBR * 4; idx += blockDim.x) {
            const int dr = idx >> 2, dp = idx & 3;
            float vg[8], vu[8];
            if (r0 + dr < FF) {
                dq8(tg, gw + (int64_t)(r0 + dr) * rbg, k0, dp, vg);
                dq8(tu, uw + (int64_t)(r0 + dr) * rbu, k0, dp, vu);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { vg[i] = 0.0f; vu[i] = 0.0f; }
            }
            F4 a0, a1, b0, b1;
            a0.v[0] = vg[0]; a0.v[1] = vg[1]; a0.v[2] = vg[2]; a0.v[3] = vg[3];
            a1.v[0] = vg[4]; a1.v[1] = vg[5]; a1.v[2] = vg[6]; a1.v[3] = vg[7];
            b0.v[0] = vu[0]; b0.v[1] = vu[1]; b0.v[2] = vu[2]; b0.v[3] = vu[3];
            b1.v[0] = vu[4]; b1.v[1] = vu[5]; b1.v[2] = vu[6]; b1.v[3] = vu[7];
            F4* dg = (F4*)(Wg + dr * kGemmLD + 8 * dp);
            F4* du = (F4*)(Wu + dr * kGemmLD + 8 * dp);
            dg[0] = a0; dg[1] = a1;
            du[0] = b0; du[1] = b1;
        }
        for (int idx = tid; idx < btm * 8; idx += blockDim.x) {
            const int tl = idx >> 3, f = idx & 7;
            const int p = pidx[tl];
            F4 v;
            if (p >= 0) {
                v = *(const F4*)(x + (size_t)(p / K) * E + k0 + 4 * f);
            } else {
                v.v[0] = v.v[1] = v.v[2] = v.v[3] = 0.0f;
            }
            *(F4*)(Xs + tl * kGemmLD + 4 * f) = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kGemmKS; kk += 4) {
            F4 a[4], c[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = *(const F4*)(Wg + (tx + 16 * i) * kGemmLD + kk);
                c[i] = *(const F4*)(Wu + (tx + 16 * i) * kGemmLD + kk);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < jn) {
                    b[j] = *(const F4*)(Xs + (ty + 16 * j) * kGemmLD + kk);
                } else {
                    b[j].v[0] = b[j].v[1] = b[j].v[2] = b[j].v[3] = 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (j < jn) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            ag[i][j] += a[i].v[k] * b[j].v[k];
                            au[i][j] += c[i].v[k] * b[j].v[k];
                        }
                    }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + tx + 16 * i;
        if (r < FF) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < jn) {
                    const int p = pidx[ty + 16 * j];
                    if (p >= 0) h[(size_t)p * FF + r] = silu(ag[i][j]) * au[i][j];
                }
            }
        }
    }
}

// down raggruppato. grid = (ceil(E/kGemmBR), max_tiles); block = kGemmThreads.
// smem: (kGemmBR + btm)*kGemmLD float + btm int. Output grezzo: o[p*E + r] (la somma pesata la fa k_moe_combine_batch).
__global__ void k_moe_down_grp(int td, const uint8_t* const* dtab, const int* eoff, const int* list, const int* tiles,
                               const int* ntiles, int FF, int E, int64_t rbd, int btm, const float* h, float* o) {
    Q4_DYN_SMEM(float, sm);
    const int ti = blockIdx.y;
    if (ti >= ntiles[0]) return;
    const int te = tiles[ti], e = te >> 16, tt = te & 0xFFFF;
    const int off = eoff[e], ne = eoff[e + 1] - off;
    const int r0 = blockIdx.x * kGemmBR;
    float* Ws = sm;
    float* Xs = Ws + kGemmBR * kGemmLD;
    int* pidx = (int*)(Xs + btm * kGemmLD);
    const int tid = threadIdx.x;
    for (int i = tid; i < btm; i += blockDim.x) {
        const int q = tt * btm + i;
        pidx[i] = (q < ne) ? list[off + q] : -1;
    }
    const uint8_t* dw = dtab[e];
    const int tx = tid & 15, ty = tid >> 4, jn = btm >> 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    __syncthreads();
    for (int k0 = 0; k0 < FF; k0 += kGemmKS) {
        for (int idx = tid; idx < kGemmBR * 4; idx += blockDim.x) {
            const int dr = idx >> 2, dp = idx & 3;
            float v[8];
            if (r0 + dr < E) {
                dq8(td, dw + (int64_t)(r0 + dr) * rbd, k0, dp, v);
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
        for (int idx = tid; idx < btm * 8; idx += blockDim.x) {
            const int tl = idx >> 3, f = idx & 7;
            const int p = pidx[tl];
            F4 v;
            if (p >= 0) {
                v = *(const F4*)(h + (size_t)p * FF + k0 + 4 * f);
            } else {
                v.v[0] = v.v[1] = v.v[2] = v.v[3] = 0.0f;
            }
            *(F4*)(Xs + tl * kGemmLD + 4 * f) = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kGemmKS; kk += 4) {
            F4 a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = *(const F4*)(Ws + (tx + 16 * i) * kGemmLD + kk);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < jn) {
                    b[j] = *(const F4*)(Xs + (ty + 16 * j) * kGemmLD + kk);
                } else {
                    b[j].v[0] = b[j].v[1] = b[j].v[2] = b[j].v[3] = 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (j < jn) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) acc[i][j] += a[i].v[k] * b[j].v[k];
                    }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + tx + 16 * i;
        if (r < E) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < jn) {
                    const int p = pidx[ty + 16 * j];
                    if (p >= 0) o[(size_t)p * E + r] = acc[i][j];
                }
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
// rmsnorm per head * ssm_norm * sigmoid(z). qwen4exp: build_norm_gated usa ggml_sigmoid (ref qwen4exp.cpp);
// la variante _silu serve a qwen35moe, il cui build_norm_gated usa ggml_silu.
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
__global__ void k_dn_norm_silu(const float* o, const float* z, const float* w, float* fin, int S, float eps) {
    Q4_DYN_SMEM(float, sh);
    const int hv = blockIdx.x;
    const float* oh = o + (size_t)hv * S;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) ss += oh[i] * oh[i];
    ss = block_sum(ss, sh);
    const float inv = 1.0f / sqrtf(ss / (float)S + eps);
    for (int j = threadIdx.x; j < S; j += blockDim.x) fin[(size_t)hv * S + j] = oh[j] * inv * w[j] * silu(z[(size_t)hv * S + j]);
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

// Nibble d-sima de la payload pb (= segment + 4): byte d/2, meta la d%2. Used by the Q4 KV path.
__device__ __forceinline__ int q4_nib(const uint8_t* pb, int d) {
    return (pb[d >> 1] >> ((d & 1) << 2)) & 15;
}
// come k_attn_part ma con la cache quantizzata Q8 o Q4 (seg < Dh => Q4)
__global__ void k_attn_part_q8(const float* q, const uint8_t* kq, const uint8_t* vq, float* pm, float* pl, float* pacc,
                               int nh, int nkv, int Dh, int pos_arg, const int* dpos, int ns, float scale, int seg) {
    const bool q4 = seg < Dh;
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
        if (q4) { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)(q4_nib(kseg + 4, d) - 8) * ks); }
        else { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)k8[d] * ks); }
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
            a += sc[t] * (q4 ? ((float)(q4_nib(vseg + 4, d) - 8) * vs) : ((float)v8[d] * vs));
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

// Batched variant of k_attn_comb for prefill sparse attention (T tokens per head).
// grid = (nh, 1, T). blockIdx.x = head, blockIdx.z = token.
// pm/pl/pacc: [T][nh][ns], gate/out: [T][nh][Dh]
__global__ void k_attn_comb_batch(const float* pm, const float* pl, const float* pacc, const float* gate, float* out, int Dh, int ns) {
    Q4_DYN_SMEM(float, sm);
    float* w = sm;
    float* red = sm + ns;
    const int h = blockIdx.x;
    const int t = blockIdx.z;
    const size_t tnh = (size_t)t * gridDim.x;  // t * nh
    float mx = -1e30f;
    for (int s = threadIdx.x; s < ns; s += blockDim.x) mx = fmaxf(mx, pm[(tnh + h) * ns + s]);
    mx = block_max(mx, red);
    float l = 0.0f;
    for (int s = threadIdx.x; s < ns; s += blockDim.x) {
        const size_t o = (tnh + h) * ns + s;
        const float e = expf(pm[o] - mx);
        w[s] = e;
        l += pl[o] * e;
    }
    l = block_sum(l, red);
    __syncthreads();
    const float inv_l = (l != 0.0f) ? (1.0f / l) : 0.0f;   // l==0: tutte le celle maskate per questo token -> out=0
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < ns; ++s) a += pacc[((tnh + h) * ns + s) * Dh + d] * w[s];
        out[(tnh + h) * Dh + d] = a * inv_l * sigm(gate[(tnh + h) * Dh + d]);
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
// ------------------------------------------------------------------ KV quantizzato (Q8 o Q4 per segment)
// Q8: [float scale][int8 q[SEG]] -> seg = SEG+4 byte. scale = amax/127, value = q*scale.
// Q4: [float scale][nibble (SEG+1)/2 byte] -> seg = SEG/2+4 byte (SEG dispari). scale = amax/7,
//     value = (n-8)*scale, n in [0,15]. Discriminador runtime: seg < SEG => Q4 (SEG >= 128 => SEG/2+4 < SEG < SEG+4).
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
// Quantizza SEG floati (src) a dst in Q4: [float scale][nibble (SEG+1)/2 byte], scale = amax/7,
// value = (n-8)*scale. ALL the threadi computes the same amax (block_max broadcast).
__device__ void quant_seg_q4(const float* src, uint8_t* dst, float* red, int SEG) {
    float amax = 0.0f;
    for (int i = threadIdx.x; i < SEG; i += blockDim.x) amax = fmaxf(amax, fabsf(src[i]));
    amax = block_max(amax, red);
    const float scale = amax > 0.0f ? amax / 7.0f : 0.0f;
    if (threadIdx.x == 0) { float* sf = (float*)dst; *sf = scale; }
    uint8_t* qs = dst + 4;
    const int nb = (SEG + 1) / 2;
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
        for (int i = threadIdx.x; i < nb; i += blockDim.x) {
            uint8_t byte = 0x88u;   // nibble 8 => value 0
            for (int k = 0; k < 2; ++k) {
                const int d = 2 * i + k;
                if (d < SEG) {
                    float v = src[d] * inv;
                    int q = (int)rintf(v) + 8;
                    if (q > 15) q = 15; else if (q < 0) q = 0;
                    // CLEAR the nibble before writing: OR-ing into the 0x8 default would map
                    // q<8 (negative values) to q|8 = q+8, flipping negatives to positives.
                    byte = (uint8_t)((byte & ~(0x0F << (k * 4))) | (q << (k * 4)));
                }
            }
            qs[i] = byte;
        }
    } else {
        for (int i = threadIdx.x; i < nb; i += blockDim.x) qs[i] = 0x88u;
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
    if (seg < Dh) quant_seg_q4(vbuf, kq + (size_t)(pos * nkv + kh) * seg, red, Dh);
    else quant_seg(vbuf, kq + (size_t)(pos * nkv + kh) * seg, red, Dh);
    // value: vraw -> vec -> quantize a vq
    const float* vr = vraw + (size_t)kh * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = vr[d];
    __syncthreads();
    if (seg < Dh) quant_seg_q4(vec, vq + (size_t)(pos * nkv + kh) * seg, red, Dh);
    else quant_seg(vec, vq + (size_t)(pos * nkv + kh) * seg, red, Dh);
}
// decode di un token against the quantized cache [0..pos]. grid = nh. smem: scap + Dh + 32 float.
// decode di un token contro la cache quantizzata [0..pos]. grid = nh.
// smem: tile + 2*Dh + 32 float. Softmax online: nessun limite su pos.
__global__ void k_attn_decode_q8(const float* q, const uint8_t* kq, const uint8_t* vq, const float* gate, float* out,
                                 int nh, int nkv, int Dh, int kvd, int pos_arg, const int* dpos, int tile, float scale,
                                 int seg) {
    const bool q4 = seg < Dh;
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
            if (q4) { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)(q4_nib(kseg + 4, d) - 8) * ks); }
            else { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)k8[d] * ks); }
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
                a += sc[t] * (q4 ? ((float)(q4_nib(vseg + 4, d) - 8) * vs) : ((float)v8[d] * vs));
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
// dpos: if non-null, pos = *dpos (graph mode); pool is built only if (pos+1) % kpool == 0, else early-exit.
__global__ void k_idx_pool(const float* raw_cache, const float* kn, float* pooled, int p0,
                           float base, float eps, int D, int rd, int kpool, const int* dpos) {
    Q4_DYN_SMEM(float, sm);
    float* acc = sm;
    float* tmp = sm + D;
    float* red = sm + 2 * D;
    int p = p0 + blockIdx.x;
    int pos;
    if (dpos) {
        pos = *dpos;
        // graph mode: only build pool if this token completes a block
        if ((pos + 1) % kpool != 0) return;
        p = pos / kpool;
    } else {
        pos = p * kpool;   // position of the first member
    }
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
    if ((p + 1) * kpool > pos + 1) { if (threadIdx.x == 0) score[p] = -INFINITY; return; }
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

// Batched variant of k_idx_q (QSA per-token prefill): grid = (n_idx_h, T). Token t = blockIdx.y,
// head h = blockIdx.x. qraw: [T][nh_i*D] (raw projection of the chunk), q: [T][nh_i*D].
// Token t sta in pos0+t: RMS-norm per head + rope a pos0+t (come k_idx_q, ma per-token).
// smem: D + 32 float.
__global__ void k_idx_q_b(const float* qraw, const float* qn, float* q, int pos0,
                          float base, float eps, int D, int rd) {
    Q4_DYN_SMEM(float, sm);
    float* vec = sm;
    float* red = sm + D;
    const int h = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    const float* src = qraw + (size_t)t * (size_t)gridDim.x * D + (size_t)h * D;
    float* dst = q + (size_t)t * (size_t)gridDim.x * D + (size_t)h * D;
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
            dst[d] = v;
        }
    }
}

// Batched score (QSA per-token prefill): grid = (n_pool, B). score[t][p] = sum_h relu(q[t][h] . pooled[p]) * scale.
// q: [B][nh_i*D] (sub-batch di k_idx_q_b), pooled: [n_pool][D], score: [B][n_pool].
// Causal mask PER-TOKEN: il pool p e' visibile al token t (posizione pos0+t) solo se p*kpool <= pos0+t,
// altrimenti -inf (stessa semantica di k_idx_score: score visibile >= 0, invisibile -inf).
// smem: D + 32 float.
__global__ void k_idx_score_b(const float* q, const float* pooled, float* score, int pos0,
                              int n_idx_h, int D, int kpool, float scale) {
    Q4_DYN_SMEM(float, sm);
    float* red = sm;
    const int p = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    if ((p + 1) * kpool > pos + 1) { if (threadIdx.x == 0) score[(size_t)t * gridDim.x + p] = -INFINITY; return; }
    const float* pp = pooled + (size_t)p * D;
    const float* qt = q + (size_t)t * (size_t)n_idx_h * D;
    float acc = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = qt + (size_t)h * D;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) dot += qh[d] * pp[d];
        dot = block_sum(dot, red);
        acc += fmaxf(dot, 0.0f);
    }
    if (threadIdx.x == 0) score[(size_t)t * gridDim.x + p] = acc * scale;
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
// r[i] += a[i] + b[i]. Attenzione: se r == a il residuo viene contato DOPPIO
// (2*r + b): i call-site con aliasing devono usare k_res_add.
__global__ void k_add2(float* r, const float* a, const float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] += a[i] + b[i];
}
// res[i] += blk[i]: forma senza aliasing (sicura anche se res == a). Usata dal body di qwen3.6/qwen4.
__global__ void k_res_add(float* res, const float* blk, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) res[i] += blk[i];
}
// Batched version of k_res_add: res/blk [T][n], grid = (cdiv(n, blockDim), T). res[t*n+i] += blk[t*n+i].
// Usata dal prefill batched di qwen3.6 (single-stream: HC=0, residuo e' [T][E]).
__global__ void k_res_add_b(float* res, const float* blk, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t t = blockIdx.y;
    res[t * (size_t)n + i] += blk[t * (size_t)n + i];
}

// ------------------------------------------------------------------ MTP
// out[s * 2E + i] = (i < E) ? en[i] : hn[s * E + (i - E)]   -> per ogni stream s il vettore [e_norm ; h_norm_s] per eh_proj
__global__ void k_mtp_cat(const float* en, const float* hn, float* out, int E, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * E * hc) return;
    const int s = i / (2 * E), j = i % (2 * E);
    out[i] = j < E ? en[j] : hn[(size_t)s * E + (j - E)];
}

// MTP fusion: rmsnorm(enorm) + rmsnorm(hnorm) + concat in un solo kernel.
// Riduce 3 lanci (2 rmsnorm + 1 cat) a 1, migliorando la latenza per MTP draft.
// emb: [E] embedding token, enorm: [E] norm weight, tres: [HC] trunk residual, hnorm: [HC] norm weight
// en_out: [E] output rmsnorm(emb), hn_out: [HC] output rmsnorm(tres), cat_out: [hc * 2E] concatenazione
__global__ void k_mtp_norm_cat(const float* emb, const float* enorm, const float* tres, const float* hnorm,
                                float* en_out, float* hn_out, float* cat_out, int E, int HC, int hc, float eps) {
    // Fase 1: rmsnorm su emb -> en_out (E elementi)
    // Fase 2: rmsnorm su tres -> hn_out (HC elementi)
    // Fase 3: concat [en_out ; hn_out[s]] per ogni stream s -> cat_out
    // Usiamo shared memory per le riduzioni (macro Q4_DYN_SMEM per compatibilità emulatore)
    Q4_DYN_SMEM(float, sh);
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    
    // Fase 1: rmsnorm emb (un solo blocco, E elementi)
    if (bid == 0) {
        float ss = 0.0f;
        for (int i = tid; i < E; i += blockDim.x) ss += emb[i] * emb[i];
        ss = block_sum(ss, sh);
        const float inv = 1.0f / sqrtf(ss / (float)E + eps);
        for (int i = tid; i < E; i += blockDim.x)
            en_out[i] = emb[i] * inv * enorm[i];
    }
    
    // Fase 2: rmsnorm tres (un solo blocco, HC elementi)
    if (bid == 1) {
        float ss = 0.0f;
        for (int i = tid; i < HC; i += blockDim.x) ss += tres[i] * tres[i];
        ss = block_sum(ss, sh);
        const float inv = 1.0f / sqrtf(ss / (float)HC + eps);
        for (int i = tid; i < HC; i += blockDim.x)
            hn_out[i] = tres[i] * inv * hnorm[i];
    }
    
    // Fase 3: concat (tutti i blocchi lavorano insieme)
    // cat_out[s * 2E + j] = (j < E) ? en_out[j] : hn_out[s * E + (j - E)]
    const int total = 2 * E * hc;
    for (int i = bid * blockDim.x + tid; i < total; i += gridDim.x * blockDim.x) {
        const int s = i / (2 * E), j = i % (2 * E);
        cat_out[i] = j < E ? en_out[j] : hn_out[(size_t)s * E + (j - E)];
    }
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
__global__ void k_dn_norm_b_silu(const float* o, const float* z, const float* w, float* fin, int S, float eps, int o_stride, int z_stride) {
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
    for (int j = threadIdx.x; j < S; j += blockDim.x) fh[j] = oh[j] * inv * w[j] * silu(zh[j]);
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
    if (seg < Dh) quant_seg_q4(vbuf, kq + ((size_t)pos * nkv + kh) * seg, red, Dh);
    else quant_seg(vbuf, kq + ((size_t)pos * nkv + kh) * seg, red, Dh);
    const float* vr = vraw + (size_t)kh * Dh;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) vec[d] = vr[d];
    __syncthreads();
    if (seg < Dh) quant_seg_q4(vec, vq + ((size_t)pos * nkv + kh) * seg, red, Dh);
    else quant_seg(vec, vq + ((size_t)pos * nkv + kh) * seg, red, Dh);
}

// Attention causale di prefill, tutti i token del chunk in un lancio. Un blocco = (kv-head, token): le G = nh/nkv teste
// query che condividono quel kv-head (GQA) leggono ogni riga K/V UNA volta sola (convertita una volta) invece di G volte.
// Softmax online (max/somma correnti per testa), nessuno scratch split-K per token. Token t -> posizione pos0 + t, vede le
// chiavi [0..pos0+t]. Richiede G<=kMaxG, Dh%4==0. q/gate/out: [T][nh*Dh]; la testa h = kh*G + g.
// grid = (nkv, T). smem: G*(tile + 2*Dh) + 32 float.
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
// come k_attn_pf con la cache quantizzata Q8 (seg = Dh + 4 byte: [float scale][int8 q[Dh]]) o Q4
// (seg = Dh/2 + 4 byte: [float scale][nibble q[Dh]]). Richiede seg%4==0. Discriminador: seg < Dh => Q4.
__global__ void k_attn_pf_q8(const float* q, const uint8_t* kq, const uint8_t* vq, const float* gate, float* out,
                             int nh, int nkv, int Dh, int pos0, int tile, float scale, int seg) {
    const bool q4 = seg < Dh;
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
            if (q4) {   // Q4: 8 nibble for int word
                for (int d8 = 0; d8 < (Dh >> 3); ++d8) {
                    const int wq = k4[d8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float kvv = ((float)((wq >> (4 * k)) & 15) - 8.0f) * ks;
#pragma unroll
                        for (int g = 0; g < kMaxG; ++g)
                            if (g < G) a[g] += qs[g * Dh + 8 * d8 + k] * kvv;
                    }
                }
            } else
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
                const float v = q4 ? ((float)(q4_nib(vseg + 4, d) - 8)) * vs
                                   : (float)((const int8_t*)(vseg + 4))[d] * vs;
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

// ------------------------------------------------------------------ attention di prefill a tile (stile flash, esatta, FP32)
// Un blocco = (kv-head, kFlBR/G token consecutivi): le 64 righe query (token x teste GQA, r = tl*G + g) condividono ogni
// tile K/V da kFlBK chiavi, letta e dequantizzata UNA volta (il kernel k_attn_pf la rileggeva per ogni token). Per tile:
//   S[64][64] = Q K^T a slab di d (micro-tile 4x4 come il GEMM), softmax online per riga (max/somma correnti, rescale di O),
//   O[64][DH] += P V a slab di kFlVK chiavi. Causale: il token t del chunk (posizione pos0 + t) vede le chiavi [0..pos0+t].
// Richiede blockDim.x == 256, G divisore di 64, DH in {128, 256} (template), seg%4==0 (Q8). smem: ~35 KB.
// grid = (nkv, ceil(T/(kFlBR/G))). q/gate/out: [T][nh*DH]; la testa h = kh*G + g.
// (costanti kFl* in forward_cuda_kernels.h)
template <int DH, bool Q8>
__device__ __forceinline__ void attn_flash_body(float* sm, const float* q, const uint8_t* kq, const uint8_t* vq,
                                                const float* kf, const float* vf, const float* gate, float* out,
                                                int nh, int nkv, int T, int kvd, int pos0, float scale, int seg) {
    constexpr int DPT = DH / 16;   // colonne d per thread nella fase PV
    const int G = nh / nkv, TQ = kFlBR / G;
    const int kh = blockIdx.x, t0 = blockIdx.y * TQ;
    float* Qs = sm;                       // [kFlBR][kFlLD]  slab di Q
    float* Ks = Qs + kFlBR * kFlLD;       // [kFlBK][kFlLD]  slab di K dequantizzato
    float* Vs = sm;                       // alias di Qs/Ks nella fase PV: [kFlVK][DH]
    float* Ps = Ks + kFlBK * kFlLD;       // [kFlBR][kFlPS]  punteggi, poi probabilita'
    float* cs = Ps + kFlBR * kFlPS;       // [kFlBR] fattore di rescale per riga
    float* ls = cs + kFlBR;               // [kFlBR] somma finale per riga
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int tmax = (t0 + TQ < T) ? (t0 + TQ) : T;   // token validi del blocco: [t0, tmax)
    const int kmax = pos0 + tmax - 1;                 // ultima chiave visibile da qualche riga del blocco
    const int ntile = kmax / kFlBK + 1;
    float acc_o[4][DPT];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < DPT; ++e) acc_o[i][e] = 0.0f;
    float m_run = -1e30f, l_run = 0.0f;               // riga srow, replicati sui 4 thread del quartetto
    const int srow = tid >> 2, sq = tid & 3;
    for (int kt = 0; kt < ntile; ++kt) {
        const int k_base = kt * kFlBK;
        float as[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) as[i][j] = 0.0f;
        // ---- S = Q K^T
        for (int dc = 0; dc < DH; dc += kFlKS) {
            for (int idx = tid; idx < kFlBR * (kFlKS / 4); idx += 256) {
                const int r = idx >> 3, f = idx & 7;
                const int tl = r / G, g = r - tl * G;
                F4 v;
                if (t0 + tl < T) {
                    v = *(const F4*)(q + (size_t)(t0 + tl) * nh * DH + (size_t)(kh * G + g) * DH + dc + 4 * f);
                } else {
                    v.v[0] = v.v[1] = v.v[2] = v.v[3] = 0.0f;
                }
                *(F4*)(Qs + r * kFlLD + 4 * f) = v;
            }
            {
                const int key = tid >> 2, dp = tid & 3;
                const int kk = k_base + key;
                float vk[8];
                if (kk <= kmax) {
                    if (Q8) {
                        const uint8_t* ks = kq + ((size_t)kk * nkv + kh) * seg;
                        const float sc = *(const float*)ks;
                        if (seg < DH) {   // Q4: element d = dc + dp*8 + u
                            const uint8_t* pb = ks + 4;
#pragma unroll
                            for (int u = 0; u < 8; ++u) vk[u] = (float)(q4_nib(pb, dc + dp * 8 + u) - 8) * sc;
                        } else {
                            const int* w4 = (const int*)(ks + 4) + (dc >> 2) + dp * 2;
#pragma unroll
                            for (int u = 0; u < 2; ++u) {
                                const int w = w4[u];
#pragma unroll
                                for (int k = 0; k < 4; ++k) vk[u * 4 + k] = (float)(int8_t)(w >> (8 * k)) * sc;
                            }
                        }
                    } else {
                        const float4* p4 = (const float4*)(kf + (size_t)kk * kvd + (size_t)kh * DH + dc + dp * 8);
                        const float4 a0 = p4[0], a1 = p4[1];
                        vk[0] = a0.x; vk[1] = a0.y; vk[2] = a0.z; vk[3] = a0.w;
                        vk[4] = a1.x; vk[5] = a1.y; vk[6] = a1.z; vk[7] = a1.w;
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) vk[u] = 0.0f;
                }
                F4 k0, k1;
                k0.v[0] = vk[0]; k0.v[1] = vk[1]; k0.v[2] = vk[2]; k0.v[3] = vk[3];
                k1.v[0] = vk[4]; k1.v[1] = vk[5]; k1.v[2] = vk[6]; k1.v[3] = vk[7];
                F4* dk = (F4*)(Ks + key * kFlLD + dp * 8);
                dk[0] = k0; dk[1] = k1;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < kFlKS; kk += 4) {
                F4 a[4], b[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = *(const F4*)(Qs + (tx + 16 * i) * kFlLD + kk);
#pragma unroll
                for (int j = 0; j < 4; ++j) b[j] = *(const F4*)(Ks + (ty + 16 * j) * kFlLD + kk);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int k = 0; k < 4; ++k) as[i][j] += a[i].v[k] * b[j].v[k];
            }
            __syncthreads();
        }
        // ---- scala + maschera causale, in smem
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = tx + 16 * i;
            const int t = t0 + r / G;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = ty + 16 * j;
                const bool ok = (t < T) && (k_base + key <= pos0 + t);
                Ps[r * kFlPS + key] = ok ? as[i][j] * scale : -1e30f;
            }
        }
        __syncthreads();
        // ---- softmax online: 4 thread per riga, 16 chiavi ciascuno
        {
            float s[16];
            float mx = -1e30f;
#pragma unroll
            for (int u = 0; u < 16; ++u) { s[u] = Ps[srow * kFlPS + sq * 16 + u]; mx = fmaxf(mx, s[u]); }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float m_new = fmaxf(m_run, mx);
            const float corr = expf(m_run - m_new);
            float sum = 0.0f;
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                const float p = (s[u] > -1e29f) ? expf(s[u] - m_new) : 0.0f;
                Ps[srow * kFlPS + sq * 16 + u] = p;
                sum += p;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            l_run = l_run * corr + sum;
            m_run = m_new;
            if (sq == 0) cs[srow] = corr;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float c = cs[tx + 16 * i];
#pragma unroll
            for (int e = 0; e < DPT; ++e) acc_o[i][e] *= c;
        }
        // ---- O += P V, a slab di kFlVK chiavi
        for (int vc = 0; vc < kFlBK / kFlVK; ++vc) {
            {
                const int key = tid >> 4, s16 = tid & 15;
                const int kk = k_base + vc * kFlVK + key;
                float* dst = Vs + key * DH + s16 * DPT;
                if (kk <= kmax) {
                    if (Q8) {
                        const uint8_t* vs8 = vq + ((size_t)kk * nkv + kh) * seg;
                        const float sc = *(const float*)vs8;
                        if (seg < DH) {   // Q4: element d = s16*DPT + e
                            const uint8_t* pb = vs8 + 4;
#pragma unroll
                            for (int e = 0; e < DPT; ++e) dst[e] = (float)(q4_nib(pb, s16 * DPT + e) - 8) * sc;
                        } else {
                            const int* w4 = (const int*)(vs8 + 4) + s16 * (DPT / 4);
#pragma unroll
                            for (int u = 0; u < DPT / 4; ++u) {
                                const int w = w4[u];
#pragma unroll
                                for (int k = 0; k < 4; ++k) dst[u * 4 + k] = (float)(int8_t)(w >> (8 * k)) * sc;
                            }
                        }
                    } else {
                        const float4* p4 = (const float4*)(vf + (size_t)kk * kvd + (size_t)kh * DH + s16 * DPT);
#pragma unroll
                        for (int u = 0; u < DPT / 4; ++u) {
                            const float4 a0 = p4[u];
                            dst[u * 4] = a0.x; dst[u * 4 + 1] = a0.y; dst[u * 4 + 2] = a0.z; dst[u * 4 + 3] = a0.w;
                        }
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < DPT; ++e) dst[e] = 0.0f;
                }
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < kFlVK; ++kk) {
                float a[4], b[DPT];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = Ps[(tx + 16 * i) * kFlPS + vc * kFlVK + kk];
#pragma unroll
                for (int u = 0; u < DPT / 4; ++u) {
                    const F4 bv = *(const F4*)(Vs + kk * DH + ty * DPT + 4 * u);
                    b[u * 4] = bv.v[0]; b[u * 4 + 1] = bv.v[1]; b[u * 4 + 2] = bv.v[2]; b[u * 4 + 3] = bv.v[3];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int e = 0; e < DPT; ++e) acc_o[i][e] += a[i] * b[e];
            }
            __syncthreads();
        }
    }
    if (sq == 0) ls[srow] = l_run;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = tx + 16 * i;
        const int tl = r / G, g = r - tl * G;
        const int t = t0 + tl;
        if (t < T) {
            const float il = 1.0f / ls[r];
            const size_t o = (size_t)t * nh * DH + (size_t)(kh * G + g) * DH + (size_t)ty * DPT;
#pragma unroll
            for (int e = 0; e < DPT; ++e) out[o + e] = acc_o[i][e] * il * sigm(gate[o + e]);
        }
    }
}

#define Q4_FLASH_WRAP(NAME, DH, Q8)                                                                                    \
    __global__ void NAME(const float* q, const uint8_t* kq, const uint8_t* vq, const float* kf, const float* vf,      \
                         const float* gate, float* out, int nh, int nkv, int T, int kvd, int pos0, float scale,       \
                         int seg) {                                                                                    \
        Q4_DYN_SMEM(float, sm);                                                                                        \
        attn_flash_body<DH, Q8>(sm, q, kq, vq, kf, vf, gate, out, nh, nkv, T, kvd, pos0, scale, seg);                  \
    }
Q4_FLASH_WRAP(k_attn_flash_q8_256, 256, true)
Q4_FLASH_WRAP(k_attn_flash_q8_128, 128, true)
Q4_FLASH_WRAP(k_attn_flash_f32_256, 256, false)
Q4_FLASH_WRAP(k_attn_flash_f32_128, 128, false)
#undef Q4_FLASH_WRAP

#ifndef Q4_CUDA_EMU
// ------------------------------------------------------------------ attention di prefill con tensor core (Q4_PF_FLASH=2)
// Stessa suddivisione del flash FP32 (blocco = kv-head x 64/G token => 64 righe query, tile di chiavi), ma QK^T e PV con
// mma.sync m16n8k16 (fp16 in, FP32 accumulo). 8 warp: warp w -> righe 16*(w&3).., meta' ch=w>>2: ch sceglie 16 delle 32 chiavi
// del tile per S e la meta' di colonne d (DH/2) di O. Q resta in registri (frammenti A), softmax online in base 2 in FP32.
__device__ __forceinline__ uint32_t tc_pack2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    uint32_t r;
    memcpy(&r, &h, 4);
    return r;
}
__device__ __forceinline__ void tc_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tc_ldsm_x4_t(uint32_t* r, const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// tile di 32 chiavi [k_base, k_base+32) x DH, convertito in half nello smem dst [32][DH+8]; chiavi > kmax = 0
template <int DH, bool Q8>
__device__ __forceinline__ void tc_load_tile(uint16_t* dst_base, const uint8_t* q8p, const float* f32p, int k_base, int kmax,
                                             int nkv, int kh, int kvd, int seg, int tid) {
    constexpr int LD = DH + 8;
    const int key = tid >> 3, part = tid & 7;
    const int kk = k_base + key;
    uint32_t* dst = (uint32_t*)(dst_base + key * LD + part * (DH / 8));
    if (kk <= kmax) {
        if (Q8) {
            const uint8_t* s8 = q8p + ((size_t)kk * nkv + kh) * seg;
            const float sc = *(const float*)s8;
            if (seg < DH) {   // Q4: 4 nibble for word, element d = part*(DH/8) + 2*u + {0,1}
                const uint8_t* pb = s8 + 4;
                const int base = part * (DH / 8);
#pragma unroll
                for (int u = 0; u < DH / 16; ++u)
                    dst[u] = tc_pack2((float)(q4_nib(pb, base + 2 * u) - 8) * sc,
                                     (float)(q4_nib(pb, base + 2 * u + 1) - 8) * sc);
            } else {
                const int* w4 = (const int*)(s8 + 4) + part * (DH / 32);
#pragma unroll
                for (int u = 0; u < DH / 32; ++u) {
                    const int w = w4[u];
                    dst[u * 2]     = tc_pack2((float)(int8_t)(w) * sc, (float)(int8_t)(w >> 8) * sc);
                    dst[u * 2 + 1] = tc_pack2((float)(int8_t)(w >> 16) * sc, (float)(int8_t)(w >> 24) * sc);
                }
            }
        } else {
            const float4* p4 = (const float4*)(f32p + (size_t)kk * kvd + (size_t)kh * DH + part * (DH / 8));
#pragma unroll
            for (int u = 0; u < DH / 32; ++u) {
                const float4 a = p4[u];
                dst[u * 2]     = tc_pack2(a.x, a.y);
                dst[u * 2 + 1] = tc_pack2(a.z, a.w);
            }
        }
    } else {
#pragma unroll
        for (int u = 0; u < DH / 16; ++u) dst[u] = 0u;
    }
}
template <int DH, bool Q8>
__device__ __forceinline__ void attn_flash_tc_body(unsigned char* smb, const float* q, const uint8_t* kq, const uint8_t* vq,
                                                   const float* kf, const float* vf, const float* gate, float* out,
                                                   int nh, int nkv, int T, int kvd, int pos0, float scale, int seg) {
    constexpr int LD = DH + 8, NT = DH / 16, PLD = 40, SLD = 36;
    const int G = nh / nkv, TQ = 64 / G;
    const int kh = blockIdx.x, t0 = blockIdx.y * TQ;
    uint16_t* Ks = (uint16_t*)smb;                                        // [32][LD] half: K, poi V
    float* Ss = (float*)(smb + 32 * LD * 2);                              // [64][SLD] punteggi
    uint16_t* Ps = (uint16_t*)(smb + 32 * LD * 2 + 64 * SLD * 4);         // [64][PLD] probabilita' (half)
    float* cs = (float*)(smb + 32 * LD * 2 + 64 * SLD * 4 + 64 * PLD * 2);   // [64] rescale per riga
    float* ls = cs + 64;                                                  // [64] somma finale per riga
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rg = warp & 3, ch = warp >> 2, g = lane >> 2, tig = lane & 3;
    const int tmax = (t0 + TQ < T) ? (t0 + TQ) : T;
    const int kmax = pos0 + tmax - 1;
    const int ntile = kmax / 32 + 1;
    const float scl2 = scale * 1.4426950408889634f;
    // frammenti A di Q (righe rg*16+g e +8), tutto DH
    uint32_t qa[NT][4];
    {
        const int r0 = rg * 16 + g, r1 = r0 + 8;
        const int tl0 = r0 / G, g0 = r0 - tl0 * G, tl1 = r1 / G, g1 = r1 - tl1 * G;
        const bool v0 = t0 + tl0 < T, v1 = t0 + tl1 < T;
        const float* q0 = q + (size_t)(t0 + tl0) * nh * DH + (size_t)(kh * G + g0) * DH;
        const float* q1 = q + (size_t)(t0 + tl1) * nh * DH + (size_t)(kh * G + g1) * DH;
#pragma unroll
        for (int ks = 0; ks < NT; ++ks) {
            const int c = ks * 16 + 2 * tig;
            float2 a = make_float2(0.f, 0.f), b = a, cc = a, d = a;
            if (v0) { a = *(const float2*)(q0 + c); cc = *(const float2*)(q0 + c + 8); }
            if (v1) { b = *(const float2*)(q1 + c); d = *(const float2*)(q1 + c + 8); }
            qa[ks][0] = tc_pack2(a.x, a.y);
            qa[ks][1] = tc_pack2(b.x, b.y);
            qa[ks][2] = tc_pack2(cc.x, cc.y);
            qa[ks][3] = tc_pack2(d.x, d.y);
        }
    }
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    float m_run = -1e30f, l_run = 0.f;
    const int srow = tid >> 2, sq = tid & 3;
    for (int kt = 0; kt < ntile; ++kt) {
        const int k_base = kt * 32;
        tc_load_tile<DH, Q8>(Ks, kq, kf, k_base, kmax, nkv, kh, kvd, seg, tid);
        __syncthreads();
        // ---- S = Q K^T (16 righe x 16 chiavi per warp)
        float sacc[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) { sacc[i][0] = sacc[i][1] = sacc[i][2] = sacc[i][3] = 0.f; }
#pragma unroll
        for (int ks = 0; ks < NT; ++ks) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint16_t* bp = Ks + (ch * 16 + nt * 8 + g) * LD + ks * 16 + 2 * tig;
                tc_mma(sacc[nt], qa[ks], *(const uint32_t*)bp, *(const uint32_t*)(bp + 8));
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int r = rg * 16 + g + 8 * hh;
                const int t = t0 + r / G;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = ch * 16 + nt * 8 + 2 * tig + e;
                    const bool ok = (t < T) && (k_base + key <= pos0 + t);
                    Ss[r * SLD + key] = ok ? sacc[nt][hh * 2 + e] * scl2 : -1e30f;
                }
            }
        }
        __syncthreads();   // S completo; K non serve piu': Ks diventa V
        tc_load_tile<DH, Q8>(Ks, vq, vf, k_base, kmax, nkv, kh, kvd, seg, tid);
        // ---- softmax online (4 thread per riga, 8 chiavi ciascuno), base 2
        {
            float s[8];
            float mx = -1e30f;
#pragma unroll
            for (int u = 0; u < 8; ++u) { s[u] = Ss[srow * SLD + sq * 8 + u]; mx = fmaxf(mx, s[u]); }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float m_new = fmaxf(m_run, mx);
            const float corr = exp2f(m_run - m_new);
            float sum = 0.f;
            float p[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) { p[u] = (s[u] > -1e29f) ? exp2f(s[u] - m_new) : 0.f; sum += p[u]; }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            l_run = l_run * corr + sum;
            m_run = m_new;
            uint32_t* pd = (uint32_t*)(Ps + srow * PLD + sq * 8);
#pragma unroll
            for (int u = 0; u < 4; ++u) pd[u] = tc_pack2(p[2 * u], p[2 * u + 1]);
            if (sq == 0) cs[srow] = corr;
        }
        __syncthreads();
        {
            const float c0 = cs[rg * 16 + g], c1 = cs[rg * 16 + g + 8];
#pragma unroll
            for (int i = 0; i < NT; ++i) { acc[i][0] *= c0; acc[i][1] *= c0; acc[i][2] *= c1; acc[i][3] *= c1; }
        }
        // ---- O += P V (16 righe x DH/2 colonne per warp)
#pragma unroll
        for (int kst = 0; kst < 2; ++kst) {
            uint32_t a[4];
            const uint16_t* pa = Ps + (rg * 16 + g) * PLD + kst * 16 + 2 * tig;
            a[0] = *(const uint32_t*)pa;
            a[1] = *(const uint32_t*)(pa + 8 * PLD);
            a[2] = *(const uint32_t*)(pa + 8);
            a[3] = *(const uint32_t*)(pa + 8 * PLD + 8);
            const int mat = lane >> 3, rr = lane & 7;
            const int vkey = kst * 16 + (mat & 1) * 8 + rr;
#pragma unroll
            for (int jp = 0; jp < NT / 2; ++jp) {
                uint32_t b[4];
                tc_ldsm_x4_t(b, Ks + vkey * LD + ch * (DH / 2) + jp * 16 + (mat >> 1) * 8);
                tc_mma(acc[2 * jp], a, b[0], b[1]);
                tc_mma(acc[2 * jp + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    if (sq == 0) ls[srow] = l_run;
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int r = rg * 16 + g + 8 * hh;
        const int tl = r / G, gg = r - tl * G;
        const int t = t0 + tl;
        if (t < T) {
            const float il = 1.0f / ls[r];
            const size_t o = (size_t)t * nh * DH + (size_t)(kh * G + gg) * DH + (size_t)ch * (DH / 2) + 2 * tig;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const size_t oo = o + nt * 8;
                out[oo]     = acc[nt][hh * 2]     * il * sigm(gate[oo]);
                out[oo + 1] = acc[nt][hh * 2 + 1] * il * sigm(gate[oo + 1]);
            }
        }
    }
}
#define Q4_FLASH_TC_WRAP(NAME, DH, Q8)                                                                                 \
    __global__ void __launch_bounds__(256) NAME(const float* q, const uint8_t* kq, const uint8_t* vq, const float* kf, \
                         const float* vf, const float* gate, float* out, int nh, int nkv, int T, int kvd, int pos0,    \
                         float scale, int seg) {                                                                       \
        extern __shared__ __align__(16) unsigned char tc_smem_raw[];                                                   \
        attn_flash_tc_body<DH, Q8>(tc_smem_raw, q, kq, vq, kf, vf, gate, out, nh, nkv, T, kvd, pos0, scale, seg);      \
    }
Q4_FLASH_TC_WRAP(k_attn_flash_tc_q8_256, 256, true)
Q4_FLASH_TC_WRAP(k_attn_flash_tc_q8_128, 128, true)
Q4_FLASH_TC_WRAP(k_attn_flash_tc_f32_256, 256, false)
Q4_FLASH_TC_WRAP(k_attn_flash_tc_f32_128, 128, false)
#undef Q4_FLASH_TC_WRAP
#endif  // !Q4_CUDA_EMU

// ------------------------------------------------------------------ QSA stage 4/5: selection + sparse attention
// Semantica letta da ref/qwen4exp.cpp build_qsa_sel:
//   n_top_pool = min(n_pool, top_k / kpool); top-n_top_pool pools per token (unordered);
//   selection = the cells of the picked pools + the INCOMPLETE TAIL always kept;
//   n_sel = kpool*n_top_pool + kpool - 1 (costante: lae e' lae tetto).
// The reference uses ggml_top_k + a scatter with a "dump row" trick; a GPU kernel must not copy
// that trick. Here: histogram threshold selection (O(n_pool)) instead of n_top argmax passes
// (O(n_pool * n_top)), then a compaction of the selected cells.

// Threshold of the n_top-th largest score, via a 1024-bin histogram over [min,max].
// Writes sel[] = the pool indices selected (unordered, but deterministic: index order) and
// sel_n = how many. smem: 1024 float (histogram) + 32 float (reductions) = ~4.1 KB.
// smem layout: hist[1024] | red[32] (block reductions) | bcast[1] (threshold bin) | slot (int counter)
// dpos: if non-null, n_pool is computed device-side as min(n_pool_cap, (*dpos + kpool) / kpool).
__global__ void k_idx_topk(const float* score, int n_pool, int n_top, int* sel, int* sel_n,
                           const int* dpos, int kpool, int n_pool_cap) {
    Q4_DYN_SMEM(float, sm);
    float* red = sm;              // 32 float: block reductions + warp scan partials
    float* bcast = sm + 32;       // [1]: lo threshold, broadcast
    const int tid = threadIdx.x, bd = blockDim.x;
    // graph mode: compute n_pool from device pos (ternary, not min(): l'emulatore C++ non ha min(int,int))
    if (dpos) {
        const int pos = *dpos;
        const int live = (pos + kpool) / kpool;
        n_pool = live < n_pool_cap ? live : n_pool_cap;
    }
    if (n_pool <= n_top) {   // everything is selected: the dense path is already optimal
        if (tid == 0) {
            for (int i = 0; i < n_pool; ++i) sel[i] = i;
            *sel_n = n_pool;
        }
        return;
    }
    float mx = -1e30f, mn = 1e30f;
    for (int i = tid; i < n_pool; i += bd) { const float v = score[i]; mx = fmaxf(mx, v); mn = fminf(mn, v); }
    mx = block_max(mx, red);
    mn = -block_max(-mn, red);
    // clamp: con grid fissa (graph mode) i pool oltre la posizione live sono -INFINITY;
    // mn = -inf romperebbe la binary search (lo = -inf, mid = NaN).
    mn = fmaxf(mn, -1e30f);
    mx = fminf(mx, 1e30f);
    // Binary search on the value domain for thr = the n_top-th largest score. No atomics, no
    // histogram: the emulator (tests/emu_build.sh) has only block reductions, and a 1024-bin
    // histogram would need atomicAdd. 40 iterations = ~1e-12 relative precision, way past what
    // the selection needs (the reference top-k is unordered anyway).
    float lo = mn, hi = mx;
    for (int it = 0; it < 40; ++it) {
        const float mid = lo + 0.5f * (hi - lo);
        int cnt = 0;
        for (int i = tid; i < n_pool; i += bd) if (score[i] >= mid) ++cnt;
        // block_sum works on float: carry the count as float (exact up to 2^24)
        float cf = (float)cnt;
        cf = block_sum(cf, red);
        if (cf >= (float)n_top) lo = mid; else hi = mid;
    }
    if (tid == 0) bcast[0] = lo;
    __syncthreads();
    const float thr = bcast[0];
    // Deterministic compaction WITHOUT atomics and WITHOUT warp shuffles (the emulator in
    // tests/emu_build.sh provides only __shfl_xor_sync + block reductions): each thread counts
    // how many selected elements it owns, thread 0 does the exclusive scan over the blockDim
    // counters (128 adds, negligible), then each thread writes at its own base. O(n_pool) total.
    int mine = 0;
    for (int i = tid; i < n_pool; i += bd) if (score[i] >= thr) ++mine;
    int* cnts = (int*)(sm + 64);   // [bd] per-thread counters
    cnts[tid] = mine;
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int t = 0; t < bd; ++t) { const int c = cnts[t]; cnts[t] = run; run += c; }
    }
    __syncthreads();
    int out = cnts[tid];
    for (int i = tid; i < n_pool; i += bd) {
        if (score[i] >= thr) {
            if (out < n_top) sel[out] = i;
            ++out;
        }
    }
    __syncthreads();
    if (tid == 0) *sel_n = n_top;
}

// Batched top-k (QSA per-token prefill): grid = B, un blocco per token del sub-batch.
// score: [B][n_pool] (riga t = score + t*n_pool), sel: [B][n_top], sel_n: [B].
// Stessa binary search di k_idx_topk (niente atomics: solo block reductions), ma per riga.
// smem: kIdxTopkSmem (red[32] + bcast + cnts[bd]).
__global__ void k_idx_topk_b(const float* score, int n_pool, int n_top, int* sel, int* sel_n, int kpool) {
    Q4_DYN_SMEM(float, sm);
    float* red = sm;              // 32 float: block reductions
    float* bcast = sm + 32;       // [1]: lo threshold, broadcast
    const int tid = threadIdx.x, bd = blockDim.x;
    const int t = blockIdx.y;
    const float* row = score + (size_t)t * n_pool;
    int* out_sel = sel + (size_t)t * n_top;
    if (n_pool <= n_top) {   // tutto selezionato: il dense sarebbe gia' ottimale
        if (tid == 0) {
            for (int i = 0; i < n_pool; ++i) out_sel[i] = i;
            sel_n[t] = n_pool;
        }
        return;
    }
    float mx = -1e30f, mn = 1e30f;
    for (int i = tid; i < n_pool; i += bd) { const float v = row[i]; mx = fmaxf(mx, v); mn = fminf(mn, v); }
    mx = block_max(mx, red);
    mn = -block_max(-mn, red);
    mn = fmaxf(mn, -1e30f);
    mx = fminf(mx, 1e30f);
    float lo = mn, hi = mx;
    for (int it = 0; it < 40; ++it) {
        const float mid = lo + 0.5f * (hi - lo);
        int cnt = 0;
        for (int i = tid; i < n_pool; i += bd) if (row[i] >= mid) ++cnt;
        float cf = (float)cnt;
        cf = block_sum(cf, red);
        if (cf >= (float)n_top) lo = mid; else hi = mid;
    }
    if (tid == 0) bcast[0] = lo;
    __syncthreads();
    const float thr = bcast[0];
    int mine = 0;
    for (int i = tid; i < n_pool; i += bd) if (row[i] >= thr) ++mine;
    // count REALE: con grid fissa (n_pool_cap) i token iniziali del chunk hanno meno pool
    // visibili di n_top (i pool invisibili sono -inf e non passano la soglia): sel_n deve
    // essere il numero di slot scritti, altrimenti k_sel_expand_b legge memoria sp spazzatura.
    const float tot = block_sum((float)mine, red);
    int* cnts = (int*)(sm + 64);   // [bd] per-thread counters
    cnts[tid] = mine;
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int i = 0; i < bd; ++i) { const int c = cnts[i]; cnts[i] = run; run += c; }
    }
    __syncthreads();
    int out = cnts[tid];
    for (int i = tid; i < n_pool; i += bd) {
        if (row[i] >= thr) {
            if (out < n_top) out_sel[out] = i;
            ++out;
        }
    }
    __syncthreads();
    if (tid == 0) sel_n[t] = tot < (float)n_top ? (int)tot : n_top;
}

// Attention over the selected CELLS only (two-pass split-K, no O(pos) shared).
// sel_cell[] = the cell indices (already expanded from pools by the host orchestration), n_sel.
// grid = (nh, ns). smem: kAttnChunk + Dh + 32 float, same as k_attn_part.
__global__ void k_attn_sparse(const float* q, const float* kcache, const float* vcache,
                              const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                              int nh, int nkv, int Dh, int kvd, int ns, float scale) {
    Q4_DYN_SMEM(float, sm);
    float* sc = sm;
    float* qs = sm + kAttnChunk;
    float* red = qs + Dh;
    const int h = blockIdx.x, s = blockIdx.y, kh = h / (nh / nkv);
    const int n_sel = *sel_n;
    const size_t o = (size_t)h * ns + s;
    const int t0 = s * kAttnChunk;
    if (t0 > n_sel) {
        if (threadIdx.x == 0) { pm[o] = -1e30f; pl[o] = 0.0f; }
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) pacc[o * Dh + d] = 0.0f;
        return;
    }
    const int n = (n_sel - t0 < kAttnChunk) ? (n_sel - t0) : kAttnChunk;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) qs[d] = q[(size_t)h * Dh + d];
    __syncthreads();
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int c = sel_cell[t0 + i];
        const float* kt = kcache + (size_t)c * kvd + (size_t)kh * Dh;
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
        for (int t = 0; t < n; ++t) a += sc[t] * vcache[(size_t)sel_cell[t0 + t] * kvd + (size_t)kh * Dh + d];
        pacc[o * Dh + d] = a;
    }
    if (threadIdx.x == 0) { pm[o] = mx; pl[o] = sum; }
}

// Same over the Q8 (o Q4, seg < Dh) quantized cache.
__global__ void k_attn_sparse_q8(const float* q, const uint8_t* kq, const uint8_t* vq,
                                 const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                                 int nh, int nkv, int Dh, int seg, int ns, float scale) {
    const bool q4 = seg < Dh;
    Q4_DYN_SMEM(float, sm);
    float* sc = sm;
    float* qs = sm + kAttnChunk;
    float* red = qs + Dh;
    const int h = blockIdx.x, s = blockIdx.y, kh = h / (nh / nkv);
    const int n_sel = *sel_n;
    const size_t o = (size_t)h * ns + s;
    const int t0 = s * kAttnChunk;
    if (t0 > n_sel) {
        if (threadIdx.x == 0) { pm[o] = -1e30f; pl[o] = 0.0f; }
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) pacc[o * Dh + d] = 0.0f;
        return;
    }
    const int n = (n_sel - t0 < kAttnChunk) ? (n_sel - t0) : kAttnChunk;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) qs[d] = q[(size_t)h * Dh + d];
    __syncthreads();
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int c = sel_cell[t0 + i];
        const uint8_t* kseg = kq + ((size_t)c * nkv + kh) * seg;
        const float ks = *(const float*)kseg;
        const int8_t* k8 = (const int8_t*)(kseg + 4);
        float a = 0.0f;
        if (q4) { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)(q4_nib(kseg + 4, d) - 8) * ks); }
        else { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)k8[d] * ks); }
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
            const int c = sel_cell[t0 + t];
            const uint8_t* vseg = vq + ((size_t)c * nkv + kh) * seg;
            const float vs = *(const float*)vseg;
            const int8_t* v8 = (const int8_t*)(vseg + 4);
            a += sc[t] * (q4 ? ((float)(q4_nib(vseg + 4, d) - 8) * vs) : ((float)v8[d] * vs));
        }
        pacc[o * Dh + d] = a;
    }
    if (threadIdx.x == 0) { pm[o] = mx; pl[o] = sum; }
}

// ------------------------------------------------------------------ batched sparse attention (prefill)
// Same split-K, fixed smem as k_attn_sparse, but T query vectors per head.
// q: [T][nh][Dh], kcache/vcache: [max_ctx][kvd]
// pm/pl/pacc: [T][nh][ns] — one softmax state per token per head
// sel_cell: [T][kSelMax] (stride kSelMax), sel_n: [T] — selection PER-TOKEN (ogni token vede le
// proprie celle: top-k proprio + la propria coda). La mask causale per-token (c > pos0+t) e' una
// rete di sicurezza: la selection per-token esclude gia' il futuro.
// grid = (nh, ns, T) — each thread block handles one (head, slice, token)
__global__ void k_attn_sparse_batch(const float* q, const float* kcache, const float* vcache,
                                    const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                                    int nh, int nkv, int Dh, int kvd, int T, int ns, int pos0, float scale) {
    Q4_DYN_SMEM(float, sm);
    float* sc = sm;
    float* qs = sm + kAttnChunk;
    float* red = qs + Dh;
    const int h = blockIdx.x, kh = h / (nh / nkv);
    const int s = blockIdx.y, t = blockIdx.z;
    const int n_sel = sel_n[t];
    const int* sel = sel_cell + (size_t)t * gk::kSelMax;
    const size_t o = (size_t)t * (size_t)nh * (size_t)ns + (size_t)h * (size_t)ns + (size_t)s;
    const int t0 = s * kAttnChunk;
    if (t0 > n_sel) {
        if (threadIdx.x == 0) { pm[o] = -1e30f; pl[o] = 0.0f; }
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) pacc[o * Dh + d] = 0.0f;
        return;
    }
    const int n = (n_sel - t0 < kAttnChunk) ? (n_sel - t0) : kAttnChunk;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) qs[d] = q[((size_t)t * nh + h) * Dh + d];
    __syncthreads();
    const int pos = pos0 + t;   // token t sta in pos0+t: vede solo celle c <= pos (mask causale per-token)
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int c = sel[t0 + i];
        if (c > pos) { sc[i] = -INFINITY; continue; }   // mask causale: salta celle nel futuro del token t
        const float* kt = kcache + (size_t)c * kvd + (size_t)kh * Dh;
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
        for (int tt = 0; tt < n; ++tt) a += sc[tt] * vcache[(size_t)sel[t0 + tt] * kvd + (size_t)kh * Dh + d];
        pacc[o * Dh + d] = a;
    }
    if (threadIdx.x == 0) { pm[o] = mx; pl[o] = sum; }
}

// Q8 variant of batched sparse attention.
__global__ void k_attn_sparse_batch_q8(const float* q, const uint8_t* kq, const uint8_t* vq,
                                       const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                                       int nh, int nkv, int Dh, int seg, int T, int ns, int pos0, float scale) {
    const bool q4 = seg < Dh;
    Q4_DYN_SMEM(float, sm);
    float* sc = sm;
    float* qs = sm + kAttnChunk;
    float* red = qs + Dh;
    const int h = blockIdx.x, kh = h / (nh / nkv);
    const int s = blockIdx.y, t = blockIdx.z;
    const int n_sel = sel_n[t];
    const int* sel = sel_cell + (size_t)t * gk::kSelMax;
    const size_t o = (size_t)t * (size_t)nh * (size_t)ns + (size_t)h * (size_t)ns + (size_t)s;
    const int t0 = s * kAttnChunk;
    if (t0 > n_sel) {
        if (threadIdx.x == 0) { pm[o] = -1e30f; pl[o] = 0.0f; }
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) pacc[o * Dh + d] = 0.0f;
        return;
    }
    const int n = (n_sel - t0 < kAttnChunk) ? (n_sel - t0) : kAttnChunk;
    for (int d = threadIdx.x; d < Dh; d += blockDim.x) qs[d] = q[((size_t)t * nh + h) * Dh + d];
    __syncthreads();
    const int pos = pos0 + t;   // token t sta in pos0+t: vede solo celle c <= pos (mask causale per-token)
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int c = sel[t0 + i];
        if (c > pos) { sc[i] = -INFINITY; continue; }   // mask causale: salta celle nel futuro del token t
        const uint8_t* kseg = kq + ((size_t)c * nkv + kh) * seg;
        const float ks = *(const float*)kseg;
        const int8_t* k8 = (const int8_t*)(kseg + 4);
        float a = 0.0f;
        if (q4) { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)(q4_nib(kseg + 4, d) - 8) * ks); }
        else { for (int d = 0; d < Dh; ++d) a += qs[d] * ((float)k8[d] * ks); }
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
        for (int tt = 0; tt < n; ++tt) {
            const int c = sel[t0 + tt];
            const uint8_t* vseg = vq + ((size_t)c * nkv + kh) * seg;
            const float vs = *(const float*)vseg;
            const int8_t* v8 = (const int8_t*)(vseg + 4);
            a += sc[tt] * (q4 ? ((float)(q4_nib(vseg + 4, d) - 8) * vs) : ((float)v8[d] * vs));
        }
        pacc[o * Dh + d] = a;
    }
    if (threadIdx.x == 0) { pm[o] = mx; pl[o] = sum; }
}

// Expand the selected POOLS into the CELLS the attention reads (single block, n_sel <= kSelMax).
// Cells of distinct pools are disjoint by construction; the INCOMPLETE tail block is always kept
// (ref/qwen4exp.cpp indexer_kpool_select_tail = true), skipped if its pool was already picked.
// sel_pool = the pool indices from k_idx_topk (n_top of them). cells/n_cells: the output list.
// dpos: if non-null, pos = *dpos (graph mode).
__global__ void k_sel_expand(const int* sel_pool, const int* n_top_i, int kpool, int pos_arg,
                             const int* dpos, int* cells, int* n_cells) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int pos = dpos ? *dpos : pos_arg;
    const int n_top = *n_top_i;
    int cnt = 0;
    for (int i = 0; i < n_top; ++i) {
        const int p = sel_pool[i];
        for (int j = 0; j < kpool; ++j) {
            const int c = p * kpool + j;
            if (c <= pos && cnt < gk::kSelMax) cells[cnt++] = c;
        }
    }
    // incomplete tail: the block that contains pos, if it is not complete
    const int last = pos / kpool;
    if ((pos + 1) % kpool != 0) {
        for (int c = last * kpool; c <= pos && cnt < gk::kSelMax; ++c) {
            bool dup = false;
            for (int i = 0; i < n_top; ++i) if (sel_pool[i] == c / kpool) { dup = true; break; }
            if (!dup) cells[cnt++] = c;
        }
    }
    *n_cells = cnt;
}

// Batched expand (QSA per-token prefill): grid = B, un blocco per token del sub-batch.
// sel_pool: [B][n_top], cells: [B][kSelMax], n_cells: [B]. Il token t (posizione pos0+t) espande
// le proprie pool (c <= pos0+t) + la propria coda incompleta (ref indexer_kpool_select_tail),
// saltando la coda se la sua pool e' gia' stata pickata. Stessa semantica di k_sel_expand.
__global__ void k_sel_expand_b(const int* sel_pool, const int* n_top_i, int kpool, int pos0,
                               int* cells, int* n_cells, int stride) {
    if (threadIdx.x != 0) return;
    const int t = blockIdx.y;
    const int pos = pos0 + t;
    const int n_top = n_top_i[t];
    const int* sp = sel_pool + (size_t)t * stride;
    int* out = cells + (size_t)t * gk::kSelMax;
    int cnt = 0;
    for (int i = 0; i < n_top; ++i) {
        const int p = sp[i];
        for (int j = 0; j < kpool; ++j) {
            const int c = p * kpool + j;
            if (c <= pos && cnt < gk::kSelMax) out[cnt++] = c;
        }
    }
    // incomplete tail: il blocco che contiene pos, se non completo
    const int last = pos / kpool;
    if ((pos + 1) % kpool != 0) {
        for (int c = last * kpool; c <= pos && cnt < gk::kSelMax; ++c) {
            bool dup = false;
            for (int i = 0; i < n_top; ++i) if (sp[i] == c / kpool) { dup = true; break; }
            if (!dup) out[cnt++] = c;
        }
    }
    n_cells[t] = cnt;
}

}  // namespace gk
}  // namespace q4
