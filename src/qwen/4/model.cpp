// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
#include "model.h"

#include <cstdio>
#include <initializer_list>
#include <set>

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

    // Cerca il tensore, controlla le dimensioni (gli assi mancanti valgono 1) e, se vec, che sia F32.
    const TensorInfo* need(const std::string& name, std::vector<int64_t> dims, bool vec = false) {
        const TensorInfo* t = f.find(name);
        if (!t) throw std::runtime_error("tensore mancante: " + name);
        while (dims.size() < 4) dims.push_back(1);
        for (int i = 0; i < 4; ++i)
            if (t->ne[i] != dims[i]) {
                std::vector<int64_t> got(t->ne, t->ne + 4);
                while (got.size() > 1 && got.back() == 1) got.pop_back();
                while (dims.size() > 1 && dims.back() == 1) dims.pop_back();
                throw std::runtime_error("shape errata per " + name + ": trovato " + fmt_dims(got) +
                                         ", atteso " + fmt_dims(dims));
            }
        if (vec && t->type != DType::F32)
            throw std::runtime_error(name + ": atteso F32, trovato " + dtype_name(t->type));
        used.insert(name);
        return t;
    }
    const TensorInfo* blk(int il, const char* suffix, std::vector<int64_t> dims, bool vec = false) {
        return need("blk." + std::to_string(il) + "." + suffix, std::move(dims), vec);
    }
};

std::vector<int> to_int(const std::vector<int64_t>& v) { return std::vector<int>(v.begin(), v.end()); }

}  // namespace

void load_qwen4(const GGUFFile& f, Model& m, std::vector<std::string>* warn) {
    const std::string P = "qwen4exp.";
    m.hp.arch_name = "qwen4exp";
    m.hp.arch = Arch::QWEN4EXP;
    Hparams& h = m.hp;

    h.n_layer_all = (int)f.get_u(P + "block_count");
    h.n_nextn = (int)f.get_u_or(P + "nextn_predict_layers", 0);
    h.n_layer = h.n_layer_all - h.n_nextn;
    h.n_embd = (int)f.get_u(P + "embedding_length");
    h.n_head = (int)f.get_u(P + "attention.head_count");
    h.n_head_kv = (int)f.get_u(P + "attention.head_count_kv");
    h.head_dim = (int)f.get_u(P + "attention.key_length");
    if ((int)f.get_u(P + "attention.value_length") != h.head_dim)
        throw std::runtime_error("key_length != value_length: non supportato");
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
    h.ssm_inner = (int)f.get_u(P + "ssm.inner_size");
    h.ssm_state = (int)f.get_u(P + "ssm.state_size");
    h.ssm_n_group = (int)f.get_u(P + "ssm.group_count");
    h.ssm_dt_rank = (int)f.get_u(P + "ssm.time_step_rank");
    h.hc = (int)f.get_u(P + "hyper_connection.count");
    h.hc_low_rank = (int)f.get_u(P + "hyper_connection.low_rank");
    if (h.hc <= 1) throw std::runtime_error("hyper_connection.count deve essere > 1");
    h.idx_n_head = (int)f.get_u(P + "attention.indexer.head_count");
    h.idx_head_size = (int)f.get_u(P + "attention.indexer.key_length");
    h.idx_top_k = (int)f.get_u(P + "attention.indexer.top_k");
    h.compress_ratio = to_int(f.kv(P + "attention.compress_ratios").ai);
    for (uint64_t b : f.kv(P + "attention.recurrent_layers").au) h.is_recr.push_back(b != 0);
    if ((int)h.is_recr.size() != h.n_layer_all || (int)h.compress_ratio.size() != h.n_layer_all)
        throw std::runtime_error("recurrent_layers / compress_ratios non hanno block_count elementi");
    for (int r : h.compress_ratio) {
        if (r == 0) continue;
        if (h.idx_kpool != 0 && r != h.idx_kpool) throw std::runtime_error("compress ratio non uniformi");
        h.idx_kpool = r;
    }
    if (h.ssm_inner != h.ssm_state * h.ssm_dt_rank)
        throw std::runtime_error("ssm.inner_size != state_size * time_step_rank");

    // PLE
    const KV& pl = f.kv(P + "ple.layers");
    if (pl.ai.size() == 1) {
        h.ple_layer = (int)pl.ai[0];
        h.ple_ngram = (int)f.get_u(P + "ple.ngram_size");
        h.ple_heads_per_ngram = (int)f.get_u(P + "ple.heads_per_ngram");
        h.ple_conv_kernel = (int)f.get_u(P + "ple.conv_kernel");
        h.ple_eos = (uint32_t)f.get_u(P + "ple.eos_token_id");
        h.ple_image_tok = (uint32_t)f.get_u_or(P + "ple.image_token_id", 0);
        h.ple_head_dim = (int)f.get_u(P + "embedding_length_per_layer_input");
        h.ple_n_heads = (h.ple_ngram - 1) * h.ple_heads_per_ngram;
        h.ple_mult = f.kv(P + "ple.layer_multipliers").au;
        h.ple_offsets = f.kv(P + "ple.head_offsets").au;
        h.ple_vocab = f.kv(P + "ple.head_vocab_sizes").au;
        if ((int)h.ple_mult.size() < h.ple_ngram || (int)h.ple_offsets.size() < h.ple_n_heads ||
            (int)h.ple_vocab.size() < h.ple_n_heads)
            throw std::runtime_error("array PLE troppo corti");
        if (h.ple_layer < 0 || h.ple_layer >= h.n_layer || !h.is_recr[h.ple_layer])
            throw std::runtime_error("il layer PLE deve essere un layer DeltaNet del tronco");
    } else if (pl.ai.size() > 1) {
        throw std::runtime_error("piu' di un layer PLE: non supportato (come llama.cpp)");
    }
    h.eos_id = (int)f.get_u_or("tokenizer.ggml.eos_token_id", (uint64_t)-1);
    h.pad_id = (int)f.get_u_or("tokenizer.ggml.padding_token_id", (uint64_t)-1);
    // sampling defaults declared by the GGUF (general.sampling.*): llama.cpp/Unsloth write them.
    // Without them the engine samples over the full 248k vocab and degenerates into repetition loops.
    h.smp_top_k = (int)f.get_u_or("general.sampling.top_k", 0);
    h.smp_top_p = f.has_kv("general.sampling.top_p") ? f.get_f("general.sampling.top_p") : 0.0;
    h.smp_temp = f.has_kv("general.sampling.temp") ? f.get_f("general.sampling.temp") : 0.0;

    Loader L{f, {}, warn};
    const int64_t E = h.n_embd, HC = h.hc_dim(), LR = h.hc_low_rank;

    m.tok_embd = L.need("token_embd.weight", {E, f.find("token_embd.weight") ? f.find("token_embd.weight")->ne[1] : 0});
    h.n_vocab = (int)m.tok_embd->ne[1];
    m.output = f.find("output.weight") ? L.need("output.weight", {E, h.n_vocab}) : nullptr;  // altrimenti embeddings legati
    m.out_hc_norm = L.need("output_hc_norm.weight", {HC}, true);
    m.out_hc_down = L.need("output_hc_down.weight", {HC, LR});
    m.out_hc_up = L.need("output_hc_up.weight", {LR, HC});

    if (h.ple_layer >= 0) {
        int64_t rows = 0;
        for (int i = 0; i < h.ple_n_heads; ++i) rows = std::max<int64_t>(rows, (int64_t)(h.ple_offsets[i] + h.ple_vocab[i]));
        const TensorInfo* t = f.find("per_layer_token_embd.weight");
        if (!t) throw std::runtime_error("tensore mancante: per_layer_token_embd.weight (shard 2?)");
        if (t->ne[0] != h.ple_head_dim) throw std::runtime_error("per_layer_token_embd: ne0 != embedding_length_per_layer_input");
        if (t->ne[1] < rows) throw std::runtime_error("per_layer_token_embd ha troppe poche righe per i range delle head");
        L.used.insert(t->name);
        m.ple_table = t;
    }

    const int64_t key_dim = (int64_t)h.ssm_state * h.ssm_n_group;     // 2048
    const int64_t val_dim = (int64_t)h.ssm_state * h.ssm_dt_rank;     // 4096
    const int64_t conv_dim = key_dim * 2 + val_dim;                   // 8192
    const int64_t qh = (int64_t)h.head_dim * h.n_head;                // 4096
    const int64_t kvd = (int64_t)h.head_dim * h.n_head_kv;            // 512

    m.layers.resize(h.n_layer_all);
    for (int il = 0; il < h.n_layer_all; ++il) {
        Layer& y = m.layers[il];
        y.hc_attn_norm = L.blk(il, "hc_attn_norm.weight", {HC}, true);
        y.hc_attn_up = L.blk(il, "hc_attn_up.weight", {LR, HC});
        y.hc_attn_down_inject = L.blk(il, "hc_attn_down_inject.weight", {HC, LR + h.hc});
        y.hc_ffn_norm = L.blk(il, "hc_ffn_norm.weight", {HC}, true);
        y.hc_ffn_up = L.blk(il, "hc_ffn_up.weight", {LR, HC});
        y.hc_ffn_down_inject = L.blk(il, "hc_ffn_down_inject.weight", {HC, LR + h.hc});

        if (h.recr(il)) {
            y.attn_qkv_gate = L.blk(il, "attn_qkv_gate.weight", {E, conv_dim + val_dim});   // qkv | z
            y.ssm_conv1d = L.blk(il, "ssm_conv1d.weight", {h.ssm_conv, conv_dim}, true);
            y.ssm_dt_bias = L.blk(il, "ssm_dt.bias", {h.ssm_dt_rank}, true);
            y.ssm_a = L.blk(il, "ssm_a", {h.ssm_dt_rank}, true);
            y.ssm_beta_alpha = L.blk(il, "ssm_beta_alpha.weight", {E, 2 * h.ssm_dt_rank});
            y.ssm_norm = L.blk(il, "ssm_norm.weight", {h.ssm_state}, true);
            y.ssm_out = L.blk(il, "ssm_out.weight", {val_dim, E});
        } else {
            y.attn_q = L.blk(il, "attn_q.weight", {E, 2 * qh});        // query | gate, interleaved per head
            y.attn_k = L.blk(il, "attn_k.weight", {E, kvd});
            y.attn_v = L.blk(il, "attn_v.weight", {E, kvd});
            y.attn_output = L.blk(il, "attn_output.weight", {qh, E});
            y.attn_q_norm = L.blk(il, "attn_q_norm.weight", {h.head_dim}, true);
            y.attn_k_norm = L.blk(il, "attn_k_norm.weight", {h.head_dim}, true);
            y.idx_q_proj = L.blk(il, "indexer.q_proj.weight", {E, (int64_t)h.idx_n_head * h.idx_head_size});
            y.idx_k_proj = L.blk(il, "indexer.k_proj.weight", {E, h.idx_head_size});
            y.idx_q_norm = L.blk(il, "indexer.q_norm.weight", {h.idx_head_size}, true);
            y.idx_k_norm = L.blk(il, "indexer.k_norm.weight", {h.idx_head_size}, true);
        }
        if (il == h.ple_layer) {
            y.ple_key = L.blk(il, "ple_key.weight", {E, HC});
            y.ple_value = L.blk(il, "ple_value.weight", {E, E});
            y.ple_conv1d = L.blk(il, "ple_conv1d.weight", {h.ple_conv_kernel, HC});
            y.ple_norm_key = L.blk(il, "ple_norm_key.weight", {HC}, true);
            y.ple_norm_query = L.blk(il, "ple_norm_query.weight", {HC}, true);
            y.ple_norm_conv = L.blk(il, "ple_norm_conv.weight", {HC}, true);
        }
        y.ffn_gate_inp = L.blk(il, "ffn_gate_inp.weight", {E, h.n_expert}, true);
        y.ffn_gate_exps = L.blk(il, "ffn_gate_exps.weight", {E, h.n_ff_exp, h.n_expert});
        y.ffn_up_exps = L.blk(il, "ffn_up_exps.weight", {E, h.n_ff_exp, h.n_expert});
        y.ffn_down_exps = L.blk(il, "ffn_down_exps.weight", {h.n_ff_exp, E, h.n_expert});
        y.ffn_gate_inp_shexp = L.blk(il, "ffn_gate_inp_shexp.weight", {E, 1}, true);
        y.ffn_gate_shexp = L.blk(il, "ffn_gate_shexp.weight", {E, h.n_ff_shexp});
        y.ffn_up_shexp = L.blk(il, "ffn_up_shexp.weight", {E, h.n_ff_shexp});
        y.ffn_down_shexp = L.blk(il, "ffn_down_shexp.weight", {h.n_ff_shexp, E});

        if (il >= h.n_layer) {  // blocco MTP
            y.nextn_eh_proj = L.blk(il, "nextn.eh_proj.weight", {2 * E, E});
            y.nextn_enorm = L.blk(il, "nextn.enorm.weight", {E}, true);
            y.nextn_hnorm = L.blk(il, "nextn.hnorm.weight", {HC}, true);
            y.nextn_hc_head_norm = L.blk(il, "nextn.hc_head_norm.weight", {HC}, true);
            y.nextn_hc_head_down = L.blk(il, "nextn.hc_head_down.weight", {HC, LR});
            y.nextn_hc_head_up = L.blk(il, "nextn.hc_head_up.weight", {LR, HC});
        }
    }

    if (warn)
        for (const auto& t : f.tensors())
            if (!L.used.count(t.name)) warn->push_back("tensore non usato dal loader: " + t.name);
}

}  // namespace q4
