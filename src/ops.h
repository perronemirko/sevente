// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// ops.h - primitive numeriche CPU FP32 per il forward di riferimento.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "gguf.h"

namespace q4 {

inline float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float siluf_(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplusf_(float x) { return x > 20.0f ? x : std::log(1.0f + std::exp(x)); }  // come ggml_softplus

// y = x / sqrt(mean(x^2) + eps) * w   (w puo' essere nullptr)
void rmsnorm(const float* x, const float* w, float* y, int n, float eps);
// y = x / sqrt(sum(x^2) + eps)      (build_gdn_l2_norm)
void l2norm(const float* x, float* y, int n, float eps);
void softmax_inplace(float* x, int n);

// Dati F32 di un tensore (errore se il tipo non e' F32).
const float* f32_data(const TensorInfo* t);
// Intero tensore dequantizzato in float (per tensori piccoli: conv1d, norm).
std::vector<float> load_f32(const TensorInfo& t);

// y[r] = dot(riga (row0 + r) del tensore, x) per r in [0, nrows). La riga ha ne[0] elementi.
// Per i tensori degli esperti [ne0, ne1, n_expert]: row0 = expert * ne1.
void matvec(const TensorInfo& w, int64_t row0, int64_t nrows, const float* x, float* y);

// Runtime switch: si g_use_gpu_matvec AND g_matvec_gpu_impl != null, matvec dispatcha to the GPU
// kernel. Defaults false/null in ops.cpp; ops_cuda.cu registers the impl via register_gpu_matvec().
extern bool g_use_gpu_matvec;
extern void (*g_matvec_gpu_impl)(const TensorInfo&, int64_t, int64_t, const float*, float*);
void register_gpu_matvec();  // defined in ops_cuda.cu (no-op if CUDA not linked)

// Report GPU memory: pinned weight-cache bytes + cudaMemGetInfo free/total.
// No-op (zeros) if CUDA not linked. Pointers must be non-null.
void gpu_stats(size_t* pinned, size_t* free, size_t* total);

// RoPE stile NEOX sulle prime n_dims dimensioni (coppie (i, i + n_dims/2)); con soli token di testo
// l'IMRoPE di Qwen coincide con questo (le posizioni delle sezioni t/h/w sono uguali).
void rope_neox(float* v, int n_dims, int pos, float base);

}  // namespace q4
