// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
#include "ops.h"

#include <algorithm>
#include <stdexcept>

#include "dequant.h"

namespace q4 {

// Defaults for the runtime GPU switch (overridden by ops_cuda.cu when CUDA is linked).
bool g_use_gpu_matvec = false;
void (*g_matvec_gpu_impl)(const TensorInfo&, int64_t, int64_t, const float*, float*) = nullptr;
// Weak no-op so CPU-only builds link; ops_cuda.cu provides the strong definition.
__attribute__((weak)) void register_gpu_matvec() {}
// Weak no-op so CPU-only builds link; ops_cuda.cu provides the strong definition.
__attribute__((weak)) void gpu_stats(size_t* pinned, size_t* free, size_t* total) {
    if (pinned) *pinned = 0;
    if (free) *free = 0;
    if (total) *total = 0;
}

void rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::sqrt((float)(ss / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

void l2norm(const float* x, float* y, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::sqrt((float)ss + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
}

void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double s = 0;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); s += x[i]; }
    const float inv = (float)(1.0 / s);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

const float* f32_data(const TensorInfo* t) {
    if (!t || t->type != DType::F32) throw std::runtime_error("atteso tensore F32: " + (t ? t->name : std::string("(null)")));
    return (const float*)t->data;
}

std::vector<float> load_f32(const TensorInfo& t) {
    std::vector<float> v((size_t)t.nelems());
    const int64_t rows = t.nelems() / t.ne[0];
    for (int64_t r = 0; r < rows; ++r) dequant_tensor_row(t, r, v.data() + r * t.ne[0]);
    return v;
}

void matvec(const TensorInfo& w, int64_t row0, int64_t nrows, const float* x, float* y) {
    if (g_use_gpu_matvec && g_matvec_gpu_impl) { g_matvec_gpu_impl(w, row0, nrows, x, y); return; }
    const int64_t K = w.ne[0];
    const int64_t total = w.nelems() / K;
    if (row0 < 0 || nrows < 0 || row0 + nrows > total) throw std::runtime_error("matvec fuori range: " + w.name);
    const int64_t rb = dtype_row_bytes(w.type, K);
    const bool is_f32 = w.type == DType::F32;
#pragma omp parallel
    {
        std::vector<float> buf;
        if (!is_f32) buf.resize((size_t)K);
#pragma omp for schedule(static)
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* src = w.data + (row0 + r) * rb;
            const float* row;
            if (is_f32) {
                row = (const float*)src;
            } else {
                dequant_row(w.type, src, buf.data(), K);
                row = buf.data();
            }
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            int64_t k = 0;
            for (; k + 4 <= K; k += 4) {
                a0 += row[k] * x[k];
                a1 += row[k + 1] * x[k + 1];
                a2 += row[k + 2] * x[k + 2];
                a3 += row[k + 3] * x[k + 3];
            }
            for (; k < K; ++k) a0 += row[k] * x[k];
            y[r] = (a0 + a1) + (a2 + a3);
        }
    }
}

void rope_neox(float* v, int n_dims, int pos, float base) {
    const int half = n_dims / 2;
    for (int i = 0; i < half; ++i) {
        const double theta = (double)pos * std::pow((double)base, -2.0 * i / n_dims);
        const float c = (float)std::cos(theta), s = (float)std::sin(theta);
        const float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

}  // namespace q4
