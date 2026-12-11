// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// gguf_check: apre il GGUF (tutti gli shard), valida ogni tensore atteso e stampa iperparametri,
// istogramma dei tipi, byte degli esperti per layer e un piano di memoria VRAM/RAM.
//   uso: gguf_check <primo-shard.gguf> [vram_gb_per_esperti]
#include <cstdio>
#include <cstdlib>
#include <map>

#include "../src/gguf.h"
#include "../src/model.h"
#include "../src/safetensors.h"

using namespace q4;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <primo-shard.gguf> [vram_gb_esperti=17]\n", argv[0]); return 2; }
    const double vram_gb = argc > 2 ? atof(argv[2]) : 17.0;
    try {
        const std::string gguf_path = resolve_model_path(argv[1]);
        if (gguf_path != std::string(argv[1])) printf("model: %s (converted from safetensors)\n", gguf_path.c_str());
        GGUFFile f(gguf_path);
        std::vector<std::string> warn;
        Model m = Model::load(f, &warn);
        const Hparams& h = m.hp;

        printf("shard: %d   tensori: %zu   byte totali: %.2f GB\n", f.n_shards(), f.tensors().size(), f.total_bytes() / 1e9);
        printf("layer tronco: %d (+%d MTP)  embd=%d  vocab=%d  head=%d/%d x %d  rope=%d base=%g sezioni=[%d,%d,%d,%d]\n",
               h.n_layer, h.n_nextn, h.n_embd, h.n_vocab, h.n_head, h.n_head_kv, h.head_dim, h.rope_dim, h.rope_base,
               h.rope_sections[0], h.rope_sections[1], h.rope_sections[2], h.rope_sections[3]);
        printf("MoE: %d esperti, top-%d, ff=%d (shared %d)   HC=%d low_rank=%d   DeltaNet: conv=%d state=%d kheads=%d vheads=%d\n",
               h.n_expert, h.n_expert_used, h.n_ff_exp, h.n_ff_shexp, h.hc, h.hc_low_rank, h.ssm_conv, h.ssm_state,
               h.ssm_n_group, h.ssm_dt_rank);
        int n_full = 0;
        for (int i = 0; i < h.n_layer; ++i) n_full += !h.recr(i);
        printf("layer full-attention nel tronco: %d   indexer: kpool=%d top_k=%d\n", n_full, h.idx_kpool, h.idx_top_k);
        if (h.ple_layer >= 0)
            printf("PLE: blk.%d  ngram=%d  head=%d x dim %d  tabella %lld righe  (%.2f GB)\n", h.ple_layer, h.ple_ngram,
                   h.ple_n_heads, h.ple_head_dim, (long long)m.ple_table->ne[1], m.ple_table->nbytes / 1e9);

        std::map<std::string, std::pair<int, double>> hist;
        for (const auto& t : f.tensors()) {
            auto& e = hist[dtype_name(t.type)];
            e.first++;
            e.second += t.nbytes / 1e9;
        }
        printf("\ntipi:\n");
        for (auto& kv : hist) printf("  %-7s %4d tensori  %7.2f GB\n", kv.first.c_str(), kv.second.first, kv.second.second);

        // esperti: byte per esperto e per layer
        printf("\nesperti per layer (gate/up/down  MB per esperto  GB per layer):\n");
        double exp_total = 0, nonexp_total = 0;
        std::map<std::string, int> groups;
        for (int il = 0; il < h.n_layer_all; ++il) {
            const Layer& y = m.layers[il];
            char key[96];
            snprintf(key, sizeof key, "%s/%s/%s  %.3f MB  %.3f GB", dtype_name(y.ffn_gate_exps->type),
                     dtype_name(y.ffn_up_exps->type), dtype_name(y.ffn_down_exps->type), y.expert_bytes() / 1e6,
                     y.expert_bytes() * h.n_expert / 1e9);
            groups[key]++;
            if (il < h.n_layer) exp_total += (double)y.expert_bytes() * h.n_expert;
        }
        for (auto& g : groups) printf("  %3d blocchi: %s\n", g.second, g.first.c_str());
        const double mtp = h.n_nextn > 0 ? (double)m.layers[h.n_layer].expert_bytes() * h.n_expert : 0.0;
        for (const auto& t : f.tensors()) {
            const bool is_exp = t.name.find("_exps.") != std::string::npos;
            if (!is_exp) nonexp_total += t.nbytes;
        }
        printf("  esperti tronco (40 layer): %.2f GB   MTP: %.2f GB   MB medi per esperto: %.3f\n", exp_total / 1e9,
               mtp / 1e9, exp_total / (double)(h.n_layer * h.n_expert) / 1e6);
        printf("  non-esperti (incl. embedding, output, tabella PLE): %.2f GB\n", nonexp_total / 1e9);
        const double ple = m.ple_table ? m.ple_table->nbytes : 0;
        printf("  non-esperti SENZA tabella PLE (da tenere in VRAM): %.2f GB\n", (nonexp_total - ple) / 1e9);

        // piano: layer interi in VRAM in ordine (v1 split statico)
        double acc = 0;
        int k = 0;
        for (; k < h.n_layer; ++k) {
            const double b = (double)m.layers[k].expert_bytes() * h.n_expert;
            if (acc + b > vram_gb * 1e9) break;
            acc += b;
        }
        printf("\npiano v1 con %.1f GB per gli esperti: %d/%d layer interi in VRAM (%.2f GB); gli altri %d in RAM pinned (%.2f GB)\n",
               vram_gb, k, h.n_layer, acc / 1e9, h.n_layer - k, (exp_total - acc) / 1e9);
        const double per_tok_ram = [&] {
            double s = 0;
            for (int il = k; il < h.n_layer; ++il) s += (double)m.layers[il].expert_bytes() * h.n_expert_used;
            return s;
        }();
        printf("  byte letti da RAM per token (8 esperti per layer in RAM): %.1f MB  -> ~%.1f ms a 22 GB/s\n",
               per_tok_ram / 1e6, per_tok_ram / 22e9 * 1e3);

        for (auto& w : warn) printf("ATTENZIONE: %s\n", w.c_str());
        printf("\nOK: tutti i tensori attesi sono presenti con shape e tipo corretti.\n");
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
    return 0;
}
