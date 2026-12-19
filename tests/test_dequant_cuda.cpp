// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_dequant_cuda: cross-check deq_elem (the CUDA kernel dequantizer, in ops_cuda.cu) against
// dequant_row (the CPU dequantizer, in dequant.cpp) on random block bytes, for every quant type.
// Built either with real CUDA (target test_dequant_cuda) or with the CPU emulator (-DQ4_CUDA_EMU=1,
// target test_dequant_cuda_emu): the SAME ops_cuda.cu source is compiled as C++, so this validates
// the kernel's index math against the CPU reference without a GPU.
//   uso: test_dequant_cuda
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/dequant.h"
#include "../src/gguf.h"
#include "../src/ops_cuda.h"

using namespace q4;

static uint8_t rnd_byte() { return (uint8_t)(rand() & 0xFF); }

int main() {
    struct { const char* n; DType t; int be; int bb; std::vector<int> halfs; } T[] = {
        {"Q8_0", DType::Q8_0, 32, 34, {0}},
        {"Q4_K", DType::Q4_K, 256, 144, {0, 2}},
        {"Q5_K", DType::Q5_K, 256, 176, {0, 2}},
        {"Q6_K", DType::Q6_K, 256, 210, {208}},
        {"IQ4_NL", DType::IQ4_NL, 32, 18, {0}},
        {"Q2_K", DType::Q2_K, 256, 84, {80, 82}},
        {"Q3_K", DType::Q3_K, 256, 110, {108}},
        {"IQ4_XS", DType::IQ4_XS, 256, 136, {0}},
        {"IQ3_S", DType::IQ3_S, 256, 110, {0}},
        {"Q4_0", DType::Q4_0, 32, 18, {0}},
        {"Q4_1", DType::Q4_1, 32, 20, {0, 2}},
        {"Q5_0", DType::Q5_0, 32, 22, {0}},
        {"Q5_1", DType::Q5_1, 32, 24, {0, 2}},
        {"Q8_1", DType::Q8_1, 32, 36, {0}},
    };
    int fails = 0;
    for (auto& e : T) {
        double worst = 0;
        for (int trial = 0; trial < 64; ++trial) {
            std::vector<uint8_t> blk((size_t)e.bb);
            for (int i = 0; i < e.bb; ++i) blk[i] = rnd_byte();
            // make half fields finite (avoid inf/nan)
            for (int off : e.halfs) {
                float v = ((rand() / (double)RAND_MAX) - 0.5) * 0.1f;
                unsigned short h;
                float fv = v;
                // store a real float16 bit pattern
                {
                    float f = v;
                    // convert f32 -> f16 bits (round-to-nearest, simple)
                    unsigned u;
                    memcpy(&u, &f, 4);
                    unsigned sign = (u >> 16) & 0x8000u;
                    int e23 = (int)((u >> 23) & 0xFF) - 127 + 15;
                    unsigned man = u & 0x7FFFFFu;
                    unsigned h16;
                    if (e23 <= 0) h16 = sign;
                    else if (e23 >= 31) h16 = sign | 0x7C00u;
                    else h16 = sign | ((unsigned)e23 << 10) | (man >> 13);
                    h = (unsigned short)h16;
                }
                blk[off] = (uint8_t)(h & 0xFF);
                blk[off + 1] = (uint8_t)(h >> 8);
            }
            std::vector<float> cpu(e.be);
            dequant_row(e.t, blk.data(), cpu.data(), e.be);
            for (int i = 0; i < e.be; ++i) {
                float gpu = q4::deq_elem((int)e.t, blk.data(), i);
                double d = std::fabs((double)gpu - (double)cpu[i]);
                double denom = std::max(1.0, std::fabs((double)cpu[i]));
                worst = std::max(worst, d / denom);
            }
        }
        bool ok = worst <= 1e-6;
        printf("%-8s worst_rel=%.3e  %s\n", e.n, worst, ok ? "OK" : "FAIL");
        if (!ok) ++fails;
    }
    printf("RESULT: %d fails\n", fails);
    return fails ? 1 : 0;
}
