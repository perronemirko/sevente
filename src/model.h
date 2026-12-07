// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// model.h - iperparametri qwen4exp e mappa nome-tensore -> struct, con validazione di shape e tipo.
// Riferimento: llama.cpp src/models/qwen4exp.cpp (load_arch_hparams / load_arch_tensors).
#pragma once
#include <array>
#include <string>
#include <vector>

#include "gguf.h"

namespace q4 {

struct Hparams {
    // dimensioni
    int n_layer = 0;            // layer del tronco (block_count - nextn_predict_layers) = 40
    int n_layer_all = 0;        // block_count = 41 (include il blocco MTP)
    int n_nextn = 0;            // 1
    int n_embd = 0;             // 2048
    int n_vocab = 0;            // 248320 (dal tensore token_embd)
    int n_head = 0, n_head_kv = 0, head_dim = 0;     // 16, 2, 256
    float rms_eps = 1e-6f;
    // rope
    int rope_dim = 0;           // 64
    float rope_base = 0;        // 1e7
    int rope_sections[4] = {0, 0, 0, 0};
    // MoE
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;   // 256, 8, 512, 512
    // DeltaNet (chiavi ssm.*)
    int ssm_conv = 0, ssm_inner = 0, ssm_state = 0, ssm_n_group = 0, ssm_dt_rank = 0;  // 4,4096,128,16,32
    // hyper-connections
    int hc = 0, hc_low_rank = 0;                      // 4, 256
    // indexer (QSA)
    int idx_n_head = 0, idx_head_size = 0, idx_top_k = 0, idx_kpool = 0;   // 4, 128, 2048, 4
    std::vector<int> compress_ratio;                  // per blocco
    std::vector<bool> is_recr;                        // per blocco (41)
    // PLE / n-gram
    int ple_layer = -1;         // 1 (0-based)
    int ple_ngram = 0, ple_heads_per_ngram = 0, ple_conv_kernel = 0, ple_head_dim = 0;   // 3, 8, 4, 128
    int ple_n_heads = 0;        // (ngram-1)*heads_per_ngram = 16
    uint32_t ple_eos = 0, ple_image_tok = 0;
    std::vector<uint64_t> ple_mult, ple_offsets, ple_vocab;
    // token speciali
    int eos_id = -1, pad_id = -1;

    int hc_dim() const { return hc * n_embd; }        // 8192
    bool recr(int il) const { return is_recr[il]; }
};

// Puntatori ai tensori di un blocco (nullptr = assente per quel tipo di blocco).
struct Layer {
    // hyper-connections (due moduli per blocco)
    const TensorInfo *hc_attn_norm = nullptr, *hc_attn_down_inject = nullptr, *hc_attn_up = nullptr;
    const TensorInfo *hc_ffn_norm = nullptr, *hc_ffn_down_inject = nullptr, *hc_ffn_up = nullptr;
    // DeltaNet
    const TensorInfo *attn_qkv_gate = nullptr, *ssm_conv1d = nullptr, *ssm_dt_bias = nullptr, *ssm_a = nullptr,
                     *ssm_beta_alpha = nullptr, *ssm_norm = nullptr, *ssm_out = nullptr;
    // full attention
    const TensorInfo *attn_q = nullptr, *attn_k = nullptr, *attn_v = nullptr, *attn_output = nullptr,
                     *attn_q_norm = nullptr, *attn_k_norm = nullptr;
    const TensorInfo *idx_q_proj = nullptr, *idx_k_proj = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    // PLE
    const TensorInfo *ple_key = nullptr, *ple_value = nullptr, *ple_conv1d = nullptr, *ple_norm_key = nullptr,
                     *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    // MoE
    const TensorInfo *ffn_gate_inp = nullptr, *ffn_gate_inp_shexp = nullptr;
    const TensorInfo *ffn_gate_exps = nullptr, *ffn_up_exps = nullptr, *ffn_down_exps = nullptr;
    const TensorInfo *ffn_gate_shexp = nullptr, *ffn_up_shexp = nullptr, *ffn_down_shexp = nullptr;
    // MTP (solo blocco 40)
    const TensorInfo *nextn_eh_proj = nullptr, *nextn_enorm = nullptr, *nextn_hnorm = nullptr,
                     *nextn_hc_head_norm = nullptr, *nextn_hc_head_down = nullptr, *nextn_hc_head_up = nullptr;

    // byte di UN esperto (gate + up + down) per questo blocco
    uint64_t expert_bytes() const {
        return (ffn_gate_exps->nbytes + ffn_up_exps->nbytes + ffn_down_exps->nbytes) / ffn_gate_exps->ne[2];
    }
};

struct Model {
    Hparams hp;
    std::vector<Layer> layers;      // n_layer_all blocchi
    const TensorInfo *tok_embd = nullptr, *output = nullptr;
    const TensorInfo *out_hc_norm = nullptr, *out_hc_down = nullptr, *out_hc_up = nullptr;
    const TensorInfo* ple_table = nullptr;   // per_layer_token_embd (shard 2)
    // Handle di sorgami GGUFFile: serve la bulk-upload --mmap (cudaHostRegister + ONE cudaMemcpyAsync
    // del region data in VRAM, poi repoint TensorInfo.data). Nulla si la model e' costriudo
    // without a file (test). Non owned: the GGUFFile lifetime is managed by the caller.
    const GGUFFile* src_ = nullptr;

    // Legge i metadati e valida OGNI tensore atteso (nome, shape, tipo). Lancia std::runtime_error con il
    // primo problema trovato; in warn raccoglie le differenze non fatali.
    static Model load(const GGUFFile& f, std::vector<std::string>* warn = nullptr);
};

}  // namespace q4
