// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// model.cpp - loader qwen35moe (Qwen3.6-35B-A3B): single-stream pre-norm GDN hybrid.
// Riferiment: llama.cpp src/models/qwen35moe.cpp (load_arch_hparams / load_arch_tensors).
// Arch facts (from the real GGUF, general.architecture == "qwen35moe"):
//   block_count=41, nextn_predict_layers=1, embedding_length=2048, head_count=16, head_count_kv=2,
//   key_length=value_length=256, rope.dimension_count=64, rope.freq_base=1e7,
//   expert_count=256, expert_used_count=8, expert_feed_forward_length=512, shared=512,
//   ssm.conv_kernel=4, ssm.state_size=128, ssm.group_count=16, ssm.time_step_rank=32, ssm.inner_size=4096,
//   full_attention_interval=4  -> linear (DeltaNet) layers are il % 4 != 0, full attn on il % 4 == 0.
// NO hyper-connections, NO PLE, NO QSA indexer.
#include "model.h"

#include <cstdio>
#include <initializer_list>
#include <set>
#include <string>

namespace q4 {
namespace {

std::string fmt_dims(const std::vector<int64_t>& d) {
    std::string s;
    for (size_t i = 0; i < d.size(); ++i) s += (i ? "x" : "") + std::to_string(d[i]);
    return s;
}

struct Loader {
    const GGUFFile& f;
    std::set<std::string> used;
    std::vector<std::string>* warn;

    // Cerca il tensore, controlla le dimensions (gli assi mancanti valgono 1) e, se vec, che sia F32.
    const TensorInfo* need(const std::string& name, std::vector<int64_t> dims, bool vec = false) {
        const TensorInfo* t = f.find(name);
        if (!t) throw std::runtime_error("tensore mancante: " + name);
        while (dims.size() < 4) dims.push_back(1);
        for (int i = 0; i < 4; ++i)
            if (t->ne[i] != dims[i]) {
                std::vector<int64_t> got(t->ne, t->ne + 4);
                while (got.size() > 1 && got.back() == 1) got.pop_back();
                while (dims.size() > 1 && dims.back() == 1) dims.pop_back();
                throw std::runtime_error("shape errata per " + name + ": found " + fmt_dims(got) +
                                         ", expected " + fmt_dims(dims));
            }
        if (vec && t->type != DType::F32)
            throw std::runtime_error(name + ": expected F32, found " + dtype_name(t->type));
        used.insert(name);
        return t;
    }
    const TensorInfo* blk(int il, const char* suffix, std::vector<int64_t> dims, bool vec = false) {
        return need("blk." + std::to_string(il) + "." + suffix, std::move(dims), vec);
    }
};

}  // namespace

void load_qwen36(const GGUFFile& f, Model& m, std::vector<std::string>* warn) {
    const std::string P = "qwen35moe.";
    m.hp.arch_name = "qwen35moe";
    m.hp.arch = Arch::QWEN35MOE;
    Hparams& h = m.hp;

    h.n_layer_all = (int)f.get_u(P + "block_count");
    h.n_nextn = (int)f.get_u_or(P + "nextn_predict_layers", 0);
    h.n_layer = h.n_layer_all - h.n_nextn;
    h.n_embd = (int)f.get_u(P + "embedding_length");
    h.n_head = (int)f.get_u(P + "attention.head_count");
    h.n_head_kv = (int)f.get_u(P + "attention.head_count_kv");
    h.head_dim = (int)f.get_u(P + "attention.key_length");
    if ((int)f.get_u(P + "attention.value_length") != h.head_dim)
        throw std::runtime_error("key_length != value_length: non supported");
    h.rms_eps = (float)f.get_f(P + "attention.layer_norm_rms_epsilon");
    h.rope_dim = (int)f.get_u(P + "rope.dimension_count");
    h.rope_base = (float)f.get_f(P + "rope.freq_base");
    {
        const KV& s = f.kv(P + "rope.dimension_sections");
        for (int i = 0; i < 4 && i < (int)s.ai.size(); ++i) h.rope_sections[i] = (int)s.ai[i];
    }
    h.n_expert = (int)f.get_u(P + "expert_count");
    h.n_expert_used = (int)f.get_u(P + "expert_used_count");
    h.n_ff_exp = (int)f.get_u(P + "expert_feed_forward_length");
    h.n_ff_shexp = (int)f.get_u(P + "expert_shared_feed_forward_length");
    h.ssm_conv = (int)f.get_u(P + "ssm.conv_kernel");
    h.ssm_state = (int)f.get_u(P + "ssm.state_size");
    h.ssm_n_group = (int)f.get_u(P + "ssm.group_count");
    h.ssm_dt_rank = (int)f.get_u(P + "ssm.time_step_rank");
    h.ssm_inner = (int)f.get_u(P + "ssm.inner_size");
    h.full_attention_interval = (int)f.get_u_or(P + "full_attention_interval", 0);
    if (h.full_attention_interval <= 0)
        throw std::runtime_error("full_attention_interval missing or <= 0");
    if (h.ssm_inner != h.ssm_state * h.ssm_dt_rank)
        throw std::runtime_error("ssm.inner_size != state_size * time_step_rank");

    // is_recr: linear (DeltaNet) layer. Qwen3-Next convention: FULL attention when (il+1) % interval == 0
    // (so il=0 is linear, il=interval-1 is full). The MTP block (il >= n_layer) is always full.
    h.is_recr.assign(h.n_layer_all, false);
    for (int il = 0; il < h.n_layer_all; ++il) {
        if (il >= h.n_layer) { h.is_recr[il] = false; continue; }  // MTP draft = full attention
        h.is_recr[il] = ((il + 1) % h.full_attention_interval) != 0;
    }
    // QSA indexer (optional, from qwen4exp)
    h.idx_n_head = (int)f.get_u_or(P + "attention.indexer.head_count", 0);
    h.idx_head_size = (int)f.get_u_or(P + "attention.indexer.key_length", 0);
    h.idx_top_k = (int)f.get_u_or(P + "attention.indexer.top_k", 0);
    if (h.idx_n_head > 0 && h.idx_head_size > 0 && h.idx_top_k > 0) {
        // compress_ratios: per-layer compression ratio for QSA indexer
        const KV& cr = f.kv(P + "attention.compress_ratios");
        if (cr.ai.size() == (size_t)h.n_layer_all) {
            h.compress_ratio.assign(cr.ai.begin(), cr.ai.end());
            for (int r : h.compress_ratio) {
                if (r == 0) continue;
                if (h.idx_kpool != 0 && r != h.idx_kpool) throw std::runtime_error("compress ratio non uniformi");
                h.idx_kpool = r;
            }
        }
    }
    // No PLE, no hyper-connections for qwen35moe.
    h.hc = 0; h.hc_low_rank = 0;
    h.ple_layer = -1;

    h.eos_id = (int)f.get_u_or("tokenizer.ggml.eos_token_id", (uint64_t)-1);
    h.pad_id = (int)f.get_u_or("tokenizer.ggml.padding_token_id", (uint64_t)-1);
    // Sampling defaults declared by the GGUF (general.sampling.*): llama.cpp/Unsloth write them.
    // Without them the engine samples over the full vocab and degenerates into repetition loops.
    // Port da qwen4 (src/qwen/4/model.cpp): il daemon q4_serve li applica se la request non li specifica.
    h.smp_top_k = (int)f.get_u_or("general.sampling.top_k", 0);
    h.smp_top_p = f.has_kv("general.sampling.top_p") ? f.get_f("general.sampling.top_p") : 0.0;
    h.smp_temp = f.has_kv("general.sampling.temp") ? f.get_f("general.sampling.temp") : 0.0;

    Loader L{f, {}, warn};
    const int64_t E = h.n_embd;

    m.tok_embd = L.need("token_embd.weight", {E, f.find("token_embd.weight") ? f.find("token_embd.weight")->ne[1] : 0});
    h.n_vocab = (int)m.tok_embd->ne[1];
    m.output = f.find("output.weight") ? L.need("output.weight", {E, h.n_vocab}) : nullptr;  // otherwise tied embeddings
    // final RMS norm (single stream)
    m.output_norm = L.need("output_norm.weight", {E}, true);

    const int64_t key_dim = (int64_t)h.ssm_state * h.ssm_n_group;     // 2048
    const int64_t val_dim = (int64_t)h.ssm_state * h.ssm_dt_rank;     // 4096
    const int64_t conv_dim = key_dim * 2 + val_dim;                   // 8192
    const int64_t qh = (int64_t)h.head_dim * h.n_head;                // 4096
    const int64_t kvd = (int64_t)h.head_dim * h.n_head_kv;            // 512

    m.layers.resize(h.n_layer_all);
    for (int il = 0; il < h.n_layer_all; ++il) {
        Layer& y = m.layers[il];
        // pre-norms (single stream)
        y.attn_norm = L.blk(il, "attn_norm.weight", {E}, true);
        y.post_attention_norm = L.blk(il, "post_attention_norm.weight", {E}, true);

        if (h.recr(il)) {  // DeltaNet / GDN linear-attention layer
            y.attn_qkv = L.blk(il, "attn_qkv.weight", {E, conv_dim});
            y.attn_gate = L.blk(il, "attn_gate.weight", {E, val_dim});
            y.ssm_conv1d = L.blk(il, "ssm_conv1d.weight", {h.ssm_conv, conv_dim}, true);
            y.ssm_dt_bias = L.blk(il, "ssm_dt.bias", {h.ssm_dt_rank}, true);
            y.ssm_a = L.blk(il, "ssm_a", {h.ssm_dt_rank}, true);
            y.ssm_beta = L.blk(il, "ssm_beta.weight", {E, h.ssm_dt_rank});
            y.ssm_alpha = L.blk(il, "ssm_alpha.weight", {E, h.ssm_dt_rank});
            y.ssm_norm = L.blk(il, "ssm_norm.weight", {h.ssm_state}, true);
            y.ssm_out = L.blk(il, "ssm_out.weight", {val_dim, E});
        } else {  // full attention layer (attn_q packs query|gate interleaved per head, like qwen4exp)
            y.attn_q = L.blk(il, "attn_q.weight", {E, 2 * qh});
            y.attn_k = L.blk(il, "attn_k.weight", {E, kvd});
            y.attn_v = L.blk(il, "attn_v.weight", {E, kvd});
            y.attn_output = L.blk(il, "attn_output.weight", {qh, E});
            y.attn_q_norm = L.blk(il, "attn_q_norm.weight", {h.head_dim}, true);
            y.attn_k_norm = L.blk(il, "attn_k_norm.weight", {h.head_dim}, true);
            // QSA indexer tensors (optional, from qwen4exp)
            if (h.idx_n_head > 0 && h.idx_head_size > 0) {
                y.idx_q_proj = L.blk(il, "indexer.q_proj.weight", {E, (int64_t)h.idx_n_head * h.idx_head_size});
                y.idx_k_proj = L.blk(il, "indexer.k_proj.weight", {E, h.idx_head_size});
                y.idx_q_norm = L.blk(il, "indexer.q_norm.weight", {h.idx_head_size}, true);
                y.idx_k_norm = L.blk(il, "indexer.k_norm.weight", {h.idx_head_size}, true);
            }
        }

        // MoE (shared). Router weights: F32 in the trunk, but the MTP block ships them BF16 -> accept any dtype
        // (matvec dequantizes on the fly).
        y.ffn_gate_inp = L.blk(il, "ffn_gate_inp.weight", {E, h.n_expert}, il < h.n_layer);
        y.ffn_gate_exps = L.blk(il, "ffn_gate_exps.weight", {E, h.n_ff_exp, h.n_expert});
        y.ffn_up_exps = L.blk(il, "ffn_up_exps.weight", {E, h.n_ff_exp, h.n_expert});
        y.ffn_down_exps = L.blk(il, "ffn_down_exps.weight", {h.n_ff_exp, E, h.n_expert});
        y.ffn_gate_inp_shexp = L.blk(il, "ffn_gate_inp_shexp.weight", {E, 1}, il < h.n_layer);
        y.ffn_gate_shexp = L.blk(il, "ffn_gate_shexp.weight", {E, h.n_ff_shexp});
        y.ffn_up_shexp = L.blk(il, "ffn_up_shexp.weight", {E, h.n_ff_shexp});
        y.ffn_down_shexp = L.blk(il, "ffn_down_shexp.weight", {h.n_ff_shexp, E});

        if (il >= h.n_layer) {  // MTP draft block
            y.nextn_eh_proj = L.blk(il, "nextn.eh_proj.weight", {2 * E, E});
            y.nextn_enorm = L.blk(il, "nextn.enorm.weight", {E}, true);
            y.nextn_hnorm = L.blk(il, "nextn.hnorm.weight", {E}, true);
            y.nextn_shared_head_norm = L.blk(il, "nextn.shared_head_norm.weight", {E}, true);
        }
    }

    if (warn)
        for (const auto& t : f.tensors())
            if (!L.used.count(t.name)) warn->push_back("tensore non used dal loader: " + t.name);
}

}  // namespace q4
