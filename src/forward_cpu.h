// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cpu.h - forward FP32 di riferimento, un token alla volta (prefill e decode uguali).
// Formule: ref/FORMULE.md (lette da llama.cpp qwen4exp.cpp). Non ottimizzato: serve da oracolo per i kernel CUDA.
// Limite: contesto <= 2048 token, dove la selezione QSA dell'indexer copre tutti i blocchi (attention densa).
#pragma once
#include <functional>
#include <vector>

#include "model.h"

namespace q4 {

class CpuForward {
public:
    explicit CpuForward(const Model& m, int max_ctx = 2048);

    void reset();                       // azzera stati ricorrenti, KV cache, storia PLE
    const float* step(int token);       // elabora un token alla posizione pos(); ritorna i logits [n_vocab]
    int pos() const { return pos_; }

    // Hook per la registrazione del routing (ids [layer][8]) e per il debug per-layer.
    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res_hc)> on_layer;   // res_hc [hc * n_embd] dopo il layer

private:
    void hc_mix(const float* res, const TensorInfo* w_norm, const TensorInfo* w_down_inject, const TensorInfo* w_down,
                const TensorInfo* w_up, float* cur, float* inject);
    void hc_combine(const float* block_out, const float* inject);
    void deltanet(int il, const float* cur, float* out);
    void full_attn(int il, const float* cur, float* out);
    void moe(int il, const float* cur, float* out);
    void ple_embed(int token);
    void ple_block(int il);

    const Model& m_;
    const Hparams& h_;
    int max_ctx_, pos_ = 0;
    int E_, HC_, kc_, key_dim_, val_dim_, conv_dim_, qh_, kvd_;

    std::vector<float> res_;                    // [hc * n_embd], stream-major
    std::vector<std::vector<float>> conv_st_;   // per layer ricorrente: [(kc-1) * conv_dim]
    std::vector<std::vector<float>> ssm_st_;    // per layer ricorrente: [v_heads * S * S], riga j = dim v
    std::vector<std::vector<float>> kc_cache_, vc_cache_;   // per layer full: [max_ctx * kvd]
    std::vector<int> full_idx_;                 // layer -> indice nelle cache (-1 se ricorrente)

    // PLE
    std::vector<float> ple_emb_, ple_hist_, ple_conv_w_;
    int ple_hist_len_ = 0;
    long long prev1_ = -1, prev2_ = -1;

    // scratch
    std::vector<float> cur_, inject_, blk_, xn_, tmp_;
};

}  // namespace q4
