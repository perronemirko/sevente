// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// model.h - iperparametri + mappa nome-tensore -> struct, con validazione di shape e tipo.
// SUPERSET struct che describe BOTH arches supported by the engine:
//   * "qwen4exp"  (Qwen4-35B-A3B): HC + DeltaNet + full attn + MoE + PLE + QSA indexer + MTP.
//   * "qwen35moe" (Qwen3.6-35B-A3B): single-stream pre-norm GDN hybrid (DeltaNet linear attn on
//     non-multiple-of-`full_attention_interval` layers, full attn every Nth) + MoE + MTP. NO HC/PLE/QSA.
// The dispatcher (src/model.cpp) selects the loader by general.architecture; the per-arch loaders live
// in src/qwen/4/model.cpp and src/qwen/3.6/model.cpp. Riferiments: llama.cpp src/models/qwen4exp.cpp
// + qwen35moe.cpp (load_arch_hparams / load_arch_tensors).
#pragma once
#include <array>
#include <string>
#include <vector>

#include "gguf.h"

namespace q4 {

// Arch supported by the engine. The forward path (engine.h) dispatches on this.
enum class Arch { QWEN4EXP, QWEN35MOE };

struct Hparams {
    std::string arch_name;      // "qwen4exp" | "qwen35moe"
    Arch arch = Arch::QWEN4EXP;
    // dimensions
    int n_layer = 0;            // layer del tronco (block_count - nextn_predict_layers)
    int n_layer_all = 0;        // block_count (include il bloque MTP)
    int n_nextn = 0;            // nextn_predict_layers
    int n_embd = 0;             // embedding_length
    int n_vocab = 0;            // dal tensore token_embd
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    float rms_eps = 1e-6f;
    // rope
    int rope_dim = 0;
    float rope_base = 0;
    int rope_sections[4] = {0, 0, 0, 0};
    // MoE
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    // DeltaNet (chiavi ssm.*)
    int ssm_conv = 0, ssm_inner = 0, ssm_state = 0, ssm_n_group = 0, ssm_dt_rank = 0;
    // hyper-connections (qwen4exp only; 0 = absent for qwen35moe)
    int hc = 0, hc_low_rank = 0;
    // indexer (QSA, qwen4exp only)
    int idx_n_head = 0, idx_head_size = 0, idx_top_k = 0, idx_kpool = 0;
    std::vector<int> compress_ratio;                  // per bloque (qwen4exp)
    std::vector<bool> is_recr;                        // per bloque: true = DeltaNet (linear) layer
    // qwen35moe: linear layers are those where (il % full_attention_interval) != 0
    int full_attention_interval = 0;
    // PLE / n-gram (qwen4exp only)
    int ple_layer = -1;
    int ple_ngram = 0, ple_heads_per_ngram = 0, ple_conv_kernel = 0, ple_head_dim = 0;
    int ple_n_heads = 0;
    uint32_t ple_eos = 0, ple_image_tok = 0;
    std::vector<uint64_t> ple_mult, ple_offsets, ple_vocab;
    // token special
    int eos_id = -1, pad_id = -1;
    // sampling defaults declared by the GGUF (general.sampling.*); 0/0/0 = absent
    int smp_top_k = 0;
    double smp_top_p = 0.0, smp_temp = 0.0;

    int hc_dim() const { return hc * n_embd; }        // 0 si hc == 0 (qwen35moe)
    bool recr(int il) const { return is_recr[il]; }
};

// Pointers ai tensori di un bloque (nullptr = assente per quel tipo de bloque).
// Fields shared by both arches keep their name; arch-specific fields are grouped by comment.
struct Layer {
    // ---- shared: pre-norm + MoE (both arches) ----
    // qwen4exp uses hc_* ; qwen35moe uses attn_norm / post_attention_norm (single stream).
    const TensorInfo *attn_norm = nullptr, *post_attention_norm = nullptr;   // qwen35moe pre-norms
    const TensorInfo *hc_attn_norm = nullptr, *hc_attn_down_inject = nullptr, *hc_attn_up = nullptr;
    const TensorInfo *hc_ffn_norm = nullptr, *hc_ffn_down_inject = nullptr, *hc_ffn_up = nullptr;
    // ---- DeltaNet / GDN linear-attention ----
    // qwen4exp packs q|k|v|z in attn_qkv_gate and beta|alpha in ssm_beta_alpha.
    // qwen35moe splits them: attn_qkv (q|k|v) + attn_gate (z), ssm_beta (beta) + ssm_alpha (alpha).
    const TensorInfo *attn_qkv_gate = nullptr;                 // qwen4exp [E, conv_dim + val_dim]
    const TensorInfo *attn_qkv = nullptr, *attn_gate = nullptr; // qwen35moe [E, conv_dim] + [E, val_dim]
    const TensorInfo *ssm_conv1d = nullptr, *ssm_dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr, *ssm_out = nullptr;
    const TensorInfo *ssm_beta_alpha = nullptr;                // qwen4exp [E, 2*nv] (beta|alpha)
    const TensorInfo *ssm_beta = nullptr, *ssm_alpha = nullptr; // qwen35moe [E, nv] each
    // ---- full attention ----
    const TensorInfo *attn_q = nullptr, *attn_k = nullptr, *attn_v = nullptr, *attn_output = nullptr,
                     *attn_q_norm = nullptr, *attn_k_norm = nullptr;
    // ---- QSA indexer (qwen4exp only) ----
    const TensorInfo *idx_q_proj = nullptr, *idx_k_proj = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    // ---- PLE (qwen4exp only) ----
    const TensorInfo *ple_key = nullptr, *ple_value = nullptr, *ple_conv1d = nullptr, *ple_norm_key = nullptr,
                     *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    // ---- MoE (shared) ----
    const TensorInfo *ffn_gate_inp = nullptr, *ffn_gate_inp_shexp = nullptr;
    const TensorInfo *ffn_gate_exps = nullptr, *ffn_up_exps = nullptr, *ffn_down_exps = nullptr;
    const TensorInfo *ffn_gate_shexp = nullptr, *ffn_up_shexp = nullptr, *ffn_down_shexp = nullptr;
    // ---- MTP draft block ----
    // qwen4exp: eh_proj [2E,E] + enorm[E] + hnorm[HC] + hc_head_{norm,down,up}.
    // qwen35moe: eh_proj [2E,E] + enorm[E] + hnorm[E] + shared_head_norm[E] (single stream).
    const TensorInfo *nextn_eh_proj = nullptr, *nextn_enorm = nullptr, *nextn_hnorm = nullptr;
    const TensorInfo *nextn_hc_head_norm = nullptr, *nextn_hc_head_down = nullptr, *nextn_hc_head_up = nullptr;
    const TensorInfo *nextn_shared_head_norm = nullptr;        // qwen35moe MTP head norm

    // byte di UN experto (gate + up + down) per questo bloque
    uint64_t expert_bytes() const {
        return (ffn_gate_exps->nbytes + ffn_up_exps->nbytes + ffn_down_exps->nbytes) / ffn_gate_exps->ne[2];
    }
};

struct Model {
    Hparams hp;
    std::vector<Layer> layers;      // n_layer_all blocchi
    const TensorInfo *tok_embd = nullptr, *output = nullptr;
    // qwen4exp final mixer (HC) ; qwen35moe final mixer = output_norm (single stream).
    const TensorInfo *out_hc_norm = nullptr, *out_hc_down = nullptr, *out_hc_up = nullptr;
    const TensorInfo *output_norm = nullptr;   // qwen35moe final RMS norm
    const TensorInfo* ple_table = nullptr;   // per_layer_token_embd (shard 2, qwen4exp)
    // Handle di sorgami GGUFFile: serve la bulk-upload --mmap (cudaHostRegister + ONE cudaMemcpyAsync
    // del region data in VRAM, poi repoint TensorInfo.data). Nulla si la model e' costriudo
    // without a file (test). Non owned: the GGUFFile lifetime is managed by the caller.
    const GGUFFile* src_ = nullptr;

    // Legge i metadati and dispatches by general.architecture to the per-arch loader.
    static Model load(const GGUFFile& f, std::vector<std::string>* warn = nullptr);
};

// Per-arch loaders (defined in src/qwen/4/model.cpp and src/qwen/3.6/model.cpp). They fill m (already
// sized) and validate every expected tensor; throw std::runtime_error on the first problem.
void load_qwen4(const GGUFFile& f, Model& m, std::vector<std::string>* warn);
void load_qwen36(const GGUFFile& f, Model& m, std::vector<std::string>* warn);

}  // namespace q4
