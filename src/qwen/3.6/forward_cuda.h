// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda.h - forward GPU RESIDENTE per qwen35moe (Qwen3.6-35B-A3B): single-stream pre-norm GDN
// hybrid. Activations, DeltaNet state, KV cache and MoE routing stay on the device; the only sync per
// token is the logits copy. All weights are uploaded to VRAM (the model fits a 24 GB RTX 4090).
// Reuses the arch-agnostic kernels in namespace gk (src/qwen/4/CUDA/forward_cuda_kernels.cu).
// Same public interface as GpuForward (engine.h dispatches by arch). Contexto <= 2048 (attention densa).
// NO hyper-connections, NO PLE, NO QSA indexer.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "model.h"

namespace q4 {

class Q36GpuForward {
public:
    // max_ctx: maximum context (default 2048). expert_vram_pct/expert_list/kv_host/kv_q8/bulk_vram are
    // accepted for interface compatibility but ignored: this path uploads the whole model to VRAM.
    Q36GpuForward(const Model& m, int max_ctx = 2048, double expert_vram_pct = -1.0, const std::string& expert_list = std::string(), bool kv_host = false, bool kv_q8 = false, bool bulk_vram = false);
    ~Q36GpuForward();
    Q36GpuForward(const Q36GpuForward&) = delete;
    Q36GpuForward& operator=(const Q36GpuForward&) = delete;

    void reset();
    const float* step(int token, bool want_logits = true);   // want_logits=false: prefill, ritorna nullptr
    int pos() const;
    const float* prefill(const int* tokens, int n, bool want_logits = true, int chunk_size = 0);

    // MTP (draft head) sul device: mtp_step(token, res) esegue el block di draft alla position mtp_pos(),
    // accoda K/V alla cache di draft, avanza mtp_pos() e ritorna i logits [n_vocab]; NON tocca el tronco.
    bool mtp_available() const;
    const float* mtp_step(int token, const float* trunk_res = nullptr);
    void mtp_warm(int token, const float* trunk_res = nullptr);
    const float* trunk_res();
    void mtp_reset();
    int mtp_pos() const;

    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res)> on_layer;

private:
    struct Impl;
    Impl* p_;
};

}  // namespace q4
