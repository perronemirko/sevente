// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cpu.h - forward FP32 di riferimento, un token alla volta (prefill e decode uguali).
// Formule: ref/FORMULE.md (lette da llama.cpp qwen4exp.cpp). Non ottimizzato: serve da oracolo per i kernel CUDA.
// Limite: contexto under 2052 token (kSelMax = kpool*(top_k/kpool)+kpool-1 = 4*512+4), where the QSA indexer
// selection covers every cell, so the DENSE attention here is exact. Above it the reference switches to
// sparse attention (GPU stage 4/5: k_idx_topk/k_sel_expand/k_attn_sparse); the CPU oracle stays dense and
// keeps the QSA score path (side path) for any ctx.
#pragma once
#include <functional>
#include <vector>

#include "model.h"

namespace q4 {

class CpuForward {
public:
    // kv_q8: KV cache Q8 per segment (head_dim+4 byte). kv_q4 (Q4_KV_Q4): KV cache Q4 per segment
    // (head_dim/2+4 byte, ~6.5x less RAM). HA LA PRECEDENCE su kv_q8: si kv_q4 e' true la cache e' Q4.
    explicit CpuForward(const Model& m, int max_ctx = 2048, bool kv_q8 = false, bool kv_q4 = false);

    void reset();                       // azzera stati ricorrenti, KV cache, storia PLE
    const float* step(int token);       // elabora un token alla posizione pos(); ritorna i logits [n_vocab]
    int pos() const { return pos_; }

    // MTP (multi-token prediction): draft head = ONE block il = n_layer (full attention + MoE),
    // fed by [enorm(tok_embd(token)) ; hnorm(res_hc)] -> eh_proj. Speculative decoding:
    //   mtp_step(token, trunk_res_hc) -> draft logits (does NOT touch trunk state/KV/pos).
    //   mtp_step(token, trunk_res_hc) -> runs the draft block at position mtp_pos(), appends its
    //                                    K/V to the draft cache, advances mtp_pos(), returns draft
    //                                    logits [n_vocab]. Used BOTH to warm the draft KV during
    //                                    prefill (discard logits) AND to draft during decode.
    //   mtp_reset()                   -> clear the draft KV cache (called by reset()).
    // Requires the model to ship the MTP block (n_nextn >= 1); else mtp_step throws.
    const float* mtp_step(int token, const float* trunk_res_hc);
    void mtp_reset();
    const float* trunk_res() const { return res_.data(); }  // trunk residual [hc*n_embd] after last step()
    bool mtp_available() const { return mtp_il_ >= 0; }      // true if the model ships the MTP block
    int mtp_pos() const { return mtp_pos_; }                 // draft KV length (for alignment checks)

    // QSA indexer oracle: copy the score of layer il (iscore_) to out; *n = ceil((pos+kp)/kp).
    void qsa_get_score(int il, float* out, int* n) const;

    // Hook per la registrazione del routing (ids [layer][8]) e per il debug per-layer.
    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res_hc)> on_layer;   // res_hc [hc * n_embd] dopo il layer

private:
    void hc_mix(const float* res, const TensorInfo* w_norm, const TensorInfo* w_down_inject, const TensorInfo* w_down,
                const TensorInfo* w_up, float* cur, float* inject);
    void hc_combine(float* res, const float* block_out, const float* inject);   // res += 2*sigmoid(inject[s]) * block_out, per stream
    void deltanet(int il, const float* cur, float* out);
    void full_attn(int il, const float* cur, float* out);
    void moe(int il, const float* cur, float* out);
    void ple_embed(int token);
    void ple_block(int il);
    // KV quantizzato per segment (head_dim): Q8 = [float scale][int8 qs[head_dim]] = head_dim+4 byte;
    // Q4 = [float scale][nibble (head_dim+1)/2 byte] = head_dim/2+4 byte (scale = amax/7, value = (n-8)*scale).
    void quant_seg(const float* src, uint8_t* dst, int SEG);
    void quant_seg_q4(const float* src, uint8_t* dst, int SEG);
    void dequant_seg(const uint8_t* src, float* dst, int SEG);
    // QSA indexer ORACLE (stage 1): raw key + pooled key + score, side path (attention stays dense).
    // Mirrors the GPU kernels k_idx_q/k_idx_pool/k_idx_score in forward_cuda.cu. Always computed.
    void qsa_indexer(int il, const float* cur);

    const Model& m_;
    const Hparams& h_;
    int max_ctx_, pos_ = 0;
    int E_, HC_, kc_, key_dim_, val_dim_, conv_dim_, qh_, kvd_;

    std::vector<float> res_;                    // [hc * n_embd], stream-major
    std::vector<std::vector<float>> conv_st_;   // per layer ricorrente: [(kc-1) * conv_dim]
    std::vector<std::vector<float>> ssm_st_;    // per layer ricorrente: [v_heads * S * S], riga j = dim v
    std::vector<std::vector<float>> kc_cache_, vc_cache_;   // per layer full: [max_ctx * kvd]
    std::vector<std::vector<uint8_t>> kq8_, vq8_;           // per layer full: [max_ctx * n_head_kv * (head_dim+4)]
    std::vector<int> full_idx_;                 // layer -> indice nelle cache (-1 se ricorrente)
    // QSA indexer oracle (per layer full): raw key per token + pooled key per block.
    std::vector<std::vector<float>> idx_raw_, idx_pool_;
    std::vector<float> iqraw_, iq_, iscore_;   // scratch: raw query, roped query, score
    int idx_dim_ = 0, idx_n_head_ = 0, idx_kpool_ = 0;
    bool kv_q8_ = false;                      // KV cache quantizzata (Q8 o Q4) e' on
    bool kv_q4_ = false;                      // format Q4 (ha la precedence su Q8)
    int kv_seg_ = 0;                          // byte di un segment: Q8 = head_dim + 4, Q4 = head_dim/2 + 4
    std::vector<float> ktmp_, vtmp_;          // scratch [kvd] for quantized K/V write
    std::vector<float> kdec_, vdec_;          // scratch [kvd] for dequantized K/V read

    // MTP draft block (il = n_layer): separate KV cache + running position, independent of the trunk.
    int mtp_il_ = -1;                         // index of the MTP block, -1 = absent
    int mtp_pos_ = 0;
    std::vector<float> m_kc_, m_vc_;          // [max_ctx * kvd] draft K/V
    std::vector<float> m_res_, m_cur_, m_blk_, m_inj_, m_eh_, m_hn_, m_en_;  // draft scratch
    std::vector<float> m_qf_, m_q_, m_gate_, m_kraw_, m_vraw_, m_att_, m_sc_;  // draft attention scratch
    std::vector<float> m_probs_, m_g_, m_u_, m_o_;                           // draft MoE scratch
    std::vector<float> m_gs_, m_us_;                                         // draft shared-expert scratch
    std::vector<float> m_emb_;                                               // embedding scratch (ottimizzazione: evita allocazione per chiamata)
    std::vector<int> m_order_;                                               // MoE expert order scratch

    // PLE
    std::vector<float> ple_emb_, ple_hist_, ple_conv_w_;
    int ple_hist_len_ = 0;
    long long prev1_ = -1, prev2_ = -1;

    // scratch
    std::vector<float> cur_, inject_, blk_, xn_, tmp_;
};

}  // namespace q4
