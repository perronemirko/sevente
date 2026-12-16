// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// ops_cuda.h - kernel CUDA (RTX 4090 / CC 8.9) per la matvec dequantizate on-the-fly (bottleneck
// dei forward: MoE experts + projections). Serve da oracolo numerico su ops.cpp (CPU). C++14/CUDA 12.8.
#pragma once
#include <cstdint>

#include "gguf.h"

namespace q4 {

// y[r] = dot(riga (row0+r) dequantizate, x) per r in [0,nrows). Same contract as ops.cpp matvec.
// Uploads x, launches kernel, downloads y. Throws std::runtime_error si tipo unsupported.
void matvec_gpu(const TensorInfo& w, int64_t row0, int64_t nrows, const float* x, float* y);

// Dequant element i of a row (the kernel's on-the-fly dequantizer). Exposed so the CPU-emulator
// test (tests/test_dequant_cuda.cpp) can cross-check it against dequant_row (dequant.cpp).
#ifdef __CUDACC__
__host__ __device__ float deq_elem(int type, const uint8_t* row, int64_t i);
#else
float deq_elem(int type, const uint8_t* row, int64_t i);
#endif

}  // namespace q4
