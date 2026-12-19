// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
#include "dequant.h"
#include "iq3s_table.h"   // generated: iq3s_grid[512] + kmask_iq2xs (from llama.cpp ggml-common.h)

#include <cstring>
#include <stdexcept>

namespace q4 {

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;                       // zero
        } else {                            // subnormale: normalizzo
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            man &= 0x3FF;
            u = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (man << 13);   // inf / nan
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

namespace {
inline uint16_t ld16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }

const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// 6 bit di scala e 6 bit di minimo impacchettati in 12 byte (get_scale_min_k4 di ggml)
inline void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// block_q4_0: half d; uint8 qs[16]                                       (18 B)
void deq_q4_0(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 18, y += 32) {
        const float d = fp16_to_fp32(ld16(x));
        const uint8_t* qs = x + 2;
        for (int j = 0; j < 16; ++j) {
            y[j] = d * (float)((qs[j] & 0xF) - 8);
            y[j + 16] = d * (float)((qs[j] >> 4) - 8);
        }
    }
}

// block_q4_1: half d; half m; uint8 qs[16]                              (20 B)
void deq_q4_1(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 20, y += 32) {
        const float d = fp16_to_fp32(ld16(x)), m = fp16_to_fp32(ld16(x + 2));
        const uint8_t* qs = x + 4;
        for (int j = 0; j < 16; ++j) {
            y[j] = d * (float)(qs[j] & 0xF) + m;
            y[j + 16] = d * (float)(qs[j] >> 4) + m;
        }
    }
}

// block_q5_0: half d; uint32 qh (bit j = 5a bit di j-esimo lo, bit j+16 di hi); uint8 qs[16]  (22 B)
void deq_q5_0(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 22, y += 32) {
        const float d = fp16_to_fp32(ld16(x));
        uint32_t qh;
        memcpy(&qh, x + 2, 4);
        const uint8_t* qs = x + 6;
        for (int j = 0; j < 16; ++j) {
            const int hi0 = (int)((qh >> j) & 1u) << 4;
            const int hi1 = (int)((qh >> (j + 16)) & 1u) << 4;
            y[j] = d * (float)((qs[j] & 0xF) | hi0) - d * 16.0f;
            y[j + 16] = d * (float)((qs[j] >> 4) | hi1) - d * 16.0f;
        }
    }
}

// block_q5_1: half d; half m; uint32 qh; uint8 qs[16]                  (24 B)
void deq_q5_1(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 24, y += 32) {
        const float d = fp16_to_fp32(ld16(x)), m = fp16_to_fp32(ld16(x + 2));
        uint32_t qh;
        memcpy(&qh, x + 4, 4);
        const uint8_t* qs = x + 8;
        for (int j = 0; j < 16; ++j) {
            const int hi0 = (int)((qh >> j) & 1u) << 4;
            const int hi1 = (int)((qh >> (j + 16)) & 1u) << 4;
            y[j] = d * (float)((qs[j] & 0xF) | hi0) + m;
            y[j + 16] = d * (float)((qs[j] >> 4) | hi1) + m;
        }
    }
}

// block_q8_1: half d; half s; int8 qs[32]                              (36 B)
void deq_q8_1(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 36, y += 32) {
        const float d = fp16_to_fp32(ld16(x));
        const int8_t* qs = (const int8_t*)(x + 4);
        for (int j = 0; j < 32; ++j) y[j] = d * (float)qs[j];
    }
}

// block_q8_0: half d; int8 qs[32]                                         (34 B)
void deq_q8_0(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 34, y += 32) {
        const float d = fp16_to_fp32(ld16(x));
        const int8_t* qs = (const int8_t*)(x + 2);
        for (int j = 0; j < 32; ++j) y[j] = qs[j] * d;
    }
}

// block_q4_K: half d, half dmin; uint8 scales[12]; uint8 qs[128]           (144 B)
void deq_q4_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b, x += 144) {
        const float d = fp16_to_fp32(ld16(x)), mn = fp16_to_fp32(ld16(x + 2));
        const uint8_t* sc = x + 4;
        const uint8_t* q = x + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s, m;
            scale_min_k4(is + 0, sc, &s, &m);
            const float d1 = d * s, m1 = mn * m;
            scale_min_k4(is + 1, sc, &s, &m);
            const float d2 = d * s, m2 = mn * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

// block_q5_K: half d, half dmin; uint8 scales[12]; uint8 qh[32]; uint8 qs[128]   (176 B)
void deq_q5_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b, x += 176) {
        const float d = fp16_to_fp32(ld16(x)), mn = fp16_to_fp32(ld16(x + 2));
        const uint8_t* sc = x + 4;
        const uint8_t* qh = x + 16;
        const uint8_t* ql = x + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t s, m;
            scale_min_k4(is + 0, sc, &s, &m);
            const float d1 = d * s, m1 = mn * m;
            scale_min_k4(is + 1, sc, &s, &m);
            const float d2 = d * s, m2 = mn * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// block_q6_K: uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d (ULTIMO)       (210 B)
void deq_q6_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b, x += 210) {
        const uint8_t* ql = x;
        const uint8_t* qh = x + 128;
        const int8_t* sc = (const int8_t*)(x + 192);
        const float d = fp16_to_fp32(ld16(x + 208));
        for (int nn = 0; nn < 256; nn += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// block_iq4_nl: half d; uint8 qs[16]                                       (18 B)
void deq_iq4_nl(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b, x += 18, y += 32) {
        const float d = fp16_to_fp32(ld16(x));
        const uint8_t* qs = x + 2;
        for (int j = 0; j < 16; ++j) {
            y[j] = d * kvalues_iq4nl[qs[j] & 0xF];
            y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

// block_q2_K: uint8 scales[16]; uint8 qs[64]; half d; half dmin            (84 B)
void deq_q2_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b, x += 84, y += 256) {
        const float d = fp16_to_fp32(ld16(x + 80)), mn = fp16_to_fp32(ld16(x + 82));
        const uint8_t* sc = x;
        const uint8_t* q = x + 16;
        for (int g = 0; g < 16; ++g) {
            const float dl = d * (sc[g] & 0xF), ml = mn * (sc[g] >> 4);
            for (int e = 0; e < 16; ++e) {
                const int j = g * 16 + e;
                const int bb = j / 128, s = (j % 128) / 32, l = j % 32;
                const int v = (q[bb * 32 + l] >> (s * 2)) & 3;
                y[j] = dl * (float)v - ml;
            }
        }
    }
}

// block_q3_K: uint8 hmask[32]; uint8 qs[64]; uint8 scales[12]; half d      (110 B)
void deq_q3_k(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b, x += 110, y += 256) {
        const float d = fp16_to_fp32(ld16(x + 108));
        const uint8_t* hm = x;
        const uint8_t* q = x + 32;
        const uint8_t* sc = x + 96;
        int scl[16];
        for (int i = 0; i < 16; ++i) {
            const int lo = (sc[i % 8] >> ((i / 8) * 4)) & 0xF;
            const int hi = (sc[8 + i % 4] >> ((i / 4) * 2)) & 3;
            scl[i] = (lo | (hi << 4)) - 32;
        }
        for (int j = 0; j < 256; ++j) {
            const int g = j / 16, bb = j / 128, s = (j % 128) / 32, l = j % 32;
            const int ql = (q[bb * 32 + l] >> (s * 2)) & 3;
            const int m = j / 32, l2 = j % 32;
            const int qh = ((hm[l2] >> m) & 1) ^ 1;
            y[j] = d * (float)scl[g] * (float)(ql - (qh << 2));
        }
    }
}

// block_iq4_xs: half d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128]  (136 B)
void deq_iq4_xs(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b, x += 136, y += 256) {
        const float d = fp16_to_fp32(ld16(x));
        const uint16_t sh = ld16(x + 2);
        const uint8_t* sl = x + 4;
        const uint8_t* q = x + 8;
        int scl[8];
        for (int i = 0; i < 8; ++i) {
            const int lo = (sl[i / 2] >> ((i % 2) * 4)) & 0xF;
            const int hi = (sh >> (2 * i)) & 3;
            scl[i] = (lo | (hi << 4)) - 32;
        }
        for (int g = 0; g < 8; ++g) {
            const float dl = d * (float)scl[g];
            for (int e = 0; e < 32; ++e) {
                const int n2 = e / 16, l = e % 16;
                const int nib = (q[g * 16 + l] >> (n2 * 4)) & 0xF;
                y[g * 32 + e] = dl * (float)kvalues_iq4nl[nib];
            }
        }
    }
}

// block_iq3_s: half d; uint8 qs[64]; uint8 qh[8]; uint8 signs[32]; uint8 scales[4]   (110 B)
// Ported verbatim from llama.cpp ggml/src/ggml-quants.c dequantize_row_iq3_s (scalar form).
void deq_iq3_s(const uint8_t* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b, x += 110, y += 256) {
        const float d = fp16_to_fp32(ld16(x));
        const uint8_t* qs = x + 2;
        const uint8_t* qh = x + 2 + 64;
        const uint8_t* signs = x + 2 + 64 + 8;
        const uint8_t* scales = x + 2 + 64 + 8 + 32;
        float* yy = y;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db1 = d * (float)(1 + 2 * (scales[ib32 / 2] & 0xF));
            const float db2 = d * (float)(1 + 2 * (scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)];
                const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
                for (int j = 0; j < 4; ++j) {
                    yy[j + 0] = db1 * (float)((g1 >> (8 * j)) & 0xFF) * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                    yy[j + 4] = db1 * (float)((g2 >> (8 * j)) & 0xFF) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                }
                yy += 8;
            }
            qs += 8; signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)];
                const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
                for (int j = 0; j < 4; ++j) {
                    yy[j + 0] = db2 * (float)((g1 >> (8 * j)) & 0xFF) * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                    yy[j + 4] = db2 * (float)((g2 >> (8 * j)) & 0xFF) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                }
                yy += 8;
            }
            qh += 2; qs += 8; signs += 4;
        }
    }
}
}  // namespace

void dequant_row(DType t, const void* src, float* dst, int64_t n) {
    const uint8_t* x = (const uint8_t*)src;
    const int64_t be = dtype_block_elems(t);
    if (!be || n % be) throw std::runtime_error("dequant_row: tipo o lunghezza non validi");
    switch (t) {
        case DType::F32: memcpy(dst, x, (size_t)n * 4); break;
        case DType::F16: for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(ld16(x + 2 * i)); break;
        case DType::BF16: for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(ld16(x + 2 * i)); break;
        case DType::Q8_0: deq_q8_0(x, dst, n); break;
        case DType::Q8_1: deq_q8_1(x, dst, n); break;
        case DType::Q4_0: deq_q4_0(x, dst, n); break;
        case DType::Q4_1: deq_q4_1(x, dst, n); break;
        case DType::Q5_0: deq_q5_0(x, dst, n); break;
        case DType::Q5_1: deq_q5_1(x, dst, n); break;
        case DType::Q4_K: deq_q4_k(x, dst, n); break;
        case DType::Q5_K: deq_q5_k(x, dst, n); break;
        case DType::Q6_K: deq_q6_k(x, dst, n); break;
        case DType::IQ4_NL: deq_iq4_nl(x, dst, n); break;
        case DType::IQ3_S:  deq_iq3_s(x, dst, n); break;
        // IQ2_S (id 22): i-quant with its own codebook (qk2s), not implemented here.
        case DType::Q2_K: deq_q2_k(x, dst, n); break;
        case DType::Q3_K: deq_q3_k(x, dst, n); break;
        case DType::IQ4_XS: deq_iq4_xs(x, dst, n); break;
        default: throw std::runtime_error("dequant_row: tipo non supportato");
    }
}

void dequant_tensor_row(const TensorInfo& t, int64_t row, float* dst) {
    const int64_t rb = dtype_row_bytes(t.type, t.ne[0]);
    if (row < 0 || row >= t.nelems() / t.ne[0]) throw std::runtime_error("riga fuori range: " + t.name);
    dequant_row(t.type, t.data + row * rb, dst, t.ne[0]);
}

}  // namespace q4
