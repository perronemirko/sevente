// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cpu.h - forward FP32 di REFERENCE per qwen35moe (Qwen3.6-35B-A3B): single-stream pre-norm
// GDN hybrid. Linear (DeltaNet) attention on il % full_attention_interval != 0, full attention on the
// multiples; MoE (256 experts, top-8 + shared) every layer; MTP draft block (il = n_layer). NO hyper-connections,
// NO PLE, NO QSA indexer. Same public interface as CpuForward (engine.h dispatches by arch).
// Formule: ref/delta-net-base.cpp (llama.cpp qwen35moe / gated_delta_net_ext). Limite: contexto <= 2048 (attention densa).
#pragma once
#include <functional>
#include <vector>

#include "model.h"

namespace q4 {

class Q36Forward {
public:
    // kv_q8: KV cache Q8 per segment. kv_q4 (Q4_KV_Q4): KV cache Q4 per segment (head_dim/2+4 byte).
    // HA LA PRECEDENCE su kv_q8: si kv_q4 e' true la cache e' Q4.
    explicit Q36Forward(const Model& m, int max_ctx = 2048, bool kv_q8 = false, bool kv_q4 = false);

    void reset();                       // azzera stati ricorrenti, KV cache
    const float* step(int token);       // elabora un token alla position pos(); ritorna i logits [n_vocab]
    int pos() const { return pos_; }

    // MTP (multi-token prediction): draft head = ONE block il = n_layer (full attention + MoE),
    // fed by [enorm(tok_embd(token)) ; hnorm(res)] -> eh_proj. Speculative decoding (same contract as CpuForward).
    const float* mtp_step(int token, const float* trunk_res);
    void mtp_reset();
    const float* trunk_res() const { return res_.data(); }  // residual [n_embd] after last step()
    bool mtp_available() const { return mtp_il_ >= 0; }
    int mtp_pos() const { return mtp_pos_; }

    // Hook per la registration del routing (ids [layer][8]) e per el debug per-layer.
    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res)> on_layer;   // res [n_embd] after the layer

private:
    void deltanet(int il, const float* cur, float* out);
    void full_attn(int il, const float* cur, float* out);
    void moe(int il, const float* cur, float* out);
    // QSA indexer oracle (stage 1): raw key + pooled key + score, side path (attention stays dense).
    // Mirrors the GPU kernels k_idx_q/k_idx_pool/k_idx_score in forward_cuda.cu. Always computed.
    void qsa_indexer(int il, const float* cur);
    // KV quantizzato per segment (head_dim): Q8 = [float scale][int8] = head_dim+4 byte; Q4 = nibble.
    void quant_seg(const float* src, uint8_t* dst, int SEG);
    void quant_seg_q4(const float* src, uint8_t* dst, int SEG);
    void dequant_seg(const uint8_t* src, float* dst, int SEG);

    const Model& m_;
    const Hparams& h_;
    int max_ctx_, pos_ = 0;
    int E_, kc_, key_dim_, val_dim_, conv_dim_, qh_, kvd_;

    std::vector<float> res_;                    // [n_embd], single stream
    std::vector<std::vector<float>> conv_st_;   // per linear layer: [(kc-1) * conv_dim]
    std::vector<std::vector<float>> ssm_st_;    // per linear layer: [v_heads * S * S], riga j = dim v
    std::vector<std::vector<float>> kc_cache_, vc_cache_;   // per full layer: [max_ctx * kvd]
    std::vector<std::vector<uint8_t>> kq8_, vq8_;           // per full layer: [max_ctx * n_head_kv * (head_dim+4)]
    std::vector<int> full_idx_;                 // layer -> indice nelle cache (-1 si linear)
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
    int mtp_il_ = -1;
    int mtp_pos_ = 0;
    std::vector<float> m_kc_, m_vc_;          // [max_ctx * kvd] draft K/V
    std::vector<float> m_res_, m_cur_, m_blk_, m_en_, m_hn_, m_eh_;  // draft scratch
    std::vector<float> m_qf_, m_q_, m_gate_, m_kraw_, m_vraw_, m_att_, m_sc_;  // draft attention scratch
    std::vector<float> m_probs_, m_g_, m_u_, m_o_;                           // draft MoE scratch
    std::vector<float> m_gs_, m_us_;                                         // draft shared-expert scratch

    // scratch
    std::vector<float> cur_, blk_, xn_, tmp_;
};

}  // namespace q4
