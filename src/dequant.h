// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// dequant.h - dequantizzazione CPU di una riga (di n elementi) verso float32.
// Layout dei blocchi e formule: ggml-common.h / ggml-quants.c (MIT), riscritte qui in forma autonoma.
#pragma once
#include <cstdint>

#include "gguf.h"

namespace q4 {

float fp16_to_fp32(uint16_t h);
inline float bf16_to_fp32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

// Dequantizza n elementi (n multiplo del blocco del tipo) da src a dst.
void dequant_row(DType t, const void* src, float* dst, int64_t n);

// Riga r di un tensore 2D+ [ne0, ne1, ...]: dequantizza ne0 elementi.
void dequant_tensor_row(const TensorInfo& t, int64_t row, float* dst);

}  // namespace q4
