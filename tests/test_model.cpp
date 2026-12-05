// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_model: valida Model::load (src/model.cpp) su GGUF fake de make_fake_gguf.py.
// Uso: test_model <primo-shard.gguf>   (ex. fake-00001-of-00002.gguf)
// Golden hparams = those documented in src/model.h + make_fake_gguf.py.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/gguf.h"
#include "../src/model.h"
using namespace q4;

static int fails = 0;
#define CHK(cond, ...) do { if (!(cond)) { ++fails; printf("FAIL %s\n", #cond); } } while (0)
#define CHKEQ(a, b) do { if ((a) != (b)) { ++fails; printf("FAIL %s: got %lld expected %lld\n", #a, (long long)(a), (long long)(b)); } } while (0)

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <primo-shard.gguf>\n", argv[0]); return 2; }

    Model m;
    std::vector<std::string> warn;
    try {
        GGUFFile f(argv[1]);
        m = Model::load(f, &warn);
    } catch (const std::runtime_error& e) {
        fprintf(stderr, "load threw: %s\n", e.what());
        return 1;
    }

    const Hparams& h = m.hp;

    // --- golden hparams (src/model.h:14-38) ---
    CHKEQ(h.n_layer_all, 41);
    CHKEQ(h.n_nextn, 1);
    CHKEQ(h.n_layer, 40);
    CHKEQ(h.n_embd, 2048);
    CHKEQ(h.n_vocab, 248320);
    CHKEQ(h.n_head, 16);
    CHKEQ(h.n_head_kv, 2);
    CHKEQ(h.head_dim, 256);
    CHKEQ(h.n_expert, 256);
    CHKEQ(h.n_expert_used, 8);
    CHKEQ(h.n_ff_exp, 512);
    CHKEQ(h.n_ff_shexp, 512);
    CHKEQ(h.ssm_conv, 4);
    CHKEQ(h.ssm_inner, 4096);
    CHKEQ(h.ssm_state, 128);
    CHKEQ(h.ssm_n_group, 16);
    CHKEQ(h.ssm_dt_rank, 32);
    CHKEQ(h.hc, 4);
    CHKEQ(h.hc_low_rank, 256);
    CHKEQ(h.idx_n_head, 4);
    CHKEQ(h.idx_head_size, 128);
    CHKEQ(h.idx_top_k, 2048);
    CHKEQ(h.idx_kpool, 4);
    CHKEQ(h.ple_layer, 1);
    CHKEQ(h.ple_ngram, 3);
    CHKEQ(h.ple_heads_per_ngram, 8);
    CHKEQ(h.ple_conv_kernel, 4);
    CHKEQ(h.ple_head_dim, 128);
    CHKEQ(h.ple_n_heads, 16);
    CHKEQ(h.eos_id, 248046);
    CHKEQ(h.pad_id, 248044);
    CHKEQ(h.rope_dim, 64);
    CHKEQ(h.rope_sections[0], 11);
    CHKEQ(h.rope_sections[1], 11);
    CHKEQ(h.rope_sections[2], 10);
    CHKEQ(h.rope_sections[3], 0);

    // --- internal invariants (loader must keep consistent) ---
    CHK(h.hc_dim() == h.hc * h.n_embd);
    CHK(h.ssm_inner == h.ssm_state * h.ssm_dt_rank);
    CHKEQ((int)h.is_recr.size(), h.n_layer_all);
    CHKEQ((int)h.compress_ratio.size(), h.n_layer_all);
    // recurrent pattern from make_fake_gguf.py:139 -> (i%4!=3) && i!=40
    for (int i = 0; i < h.n_layer_all; ++i) {
        const bool want = (i % 4 != 3) && (i != 40);
        CHK(h.recr(i) == want);
        // make_fake_gguf.py:168 -> compress_ratio = 0 on recurrent, 4 on full-attention
        CHKEQ(h.compress_ratio[i], want ? 0 : 4);
    }
    // PLE layer must be a DeltaNet trunk layer
    CHK(h.ple_layer >= 0 && h.ple_layer < h.n_layer && h.recr(h.ple_layer));

    // --- layer structure ---
    CHKEQ((int)m.layers.size(), h.n_layer_all);
    for (int il = 0; il < h.n_layer_all; ++il) {
        const Layer& y = m.layers[il];
        // MoE always present
        CHK(y.ffn_gate_exps && y.ffn_up_exps && y.ffn_down_exps);
        CHKEQ(y.ffn_gate_exps->ne[2], h.n_expert);
        // MTP tensors only on the nextn block
        const bool mtp = (il >= h.n_layer);
        CHK((y.nextn_eh_proj != nullptr) == mtp);
        if (mtp) {
            CHKEQ(y.nextn_eh_proj->ne[0], 2 * h.n_embd);
            CHKEQ(y.nextn_eh_proj->ne[1], h.n_embd);
        }
        // PLE tensors only on ple_layer
        const bool ple = (il == h.ple_layer);
        CHK((y.ple_key != nullptr) == ple);
        if (ple) {
            CHKEQ(y.ple_key->ne[0], h.n_embd);
            CHKEQ(y.ple_key->ne[1], h.hc_dim());
        }
    }

    // --- top-level tensors ---
    CHK(m.tok_embd != nullptr);
    CHKEQ(m.tok_embd->ne[0], h.n_embd);
    CHKEQ(m.tok_embd->ne[1], h.n_vocab);
    CHK(m.out_hc_norm && m.out_hc_down && m.out_hc_up);
    CHKEQ(m.out_hc_norm->ne[0], h.hc_dim());
    CHKEQ(m.out_hc_down->ne[0], h.hc_dim());
    CHKEQ(m.out_hc_down->ne[1], h.hc_low_rank);
    CHKEQ(m.out_hc_up->ne[0], h.hc_low_rank);
    CHKEQ(m.out_hc_up->ne[1], h.hc_dim());
    // PLE table present (shard 2)
    CHK(m.ple_table != nullptr);
    CHKEQ(m.ple_table->ne[0], h.ple_head_dim);

    // --- no orphan tensors: loader must consume every tensor in the file ---
    // (warn collects "tensore non used"; empty warn == full coverage)
    CHK(warn.empty());
    if (!warn.empty()) {
        for (const std::string& w : warn) printf("ORPHAN %s\n", w.c_str());
    }

    printf("\nchecks failed: %d\n", fails);
    return fails ? 1 : 0;
}
