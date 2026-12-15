// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// run_cpu: forward FP32 di riferimento sul modello reale. Per ora lavora su id di token (niente tokenizer).
//   uso: run_cpu <shard1.gguf> --ids 1,2,3 [--n 16] [--ctx 512] [--trace prefisso] [--debug]
//   --n      token da generare in greedy (0 = solo i top-5 dopo il prompt)
//   --trace  scrive <prefisso>.ids.bin (uint8 [T][layer][8]) e <prefisso>.dec.bin (uint8 [T], 1 = decode);
//            poi: python3 tools/trace_to_npz.py <prefisso> 40 8   ->   <prefisso>.npz per expert_policy_sim.py
//   --debug  stampa per ogni layer la norma della stream 0 (da confrontare con llama.cpp)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "../src/tokenizer.h"
#include "../src/ops.h"
#include "../src/safetensors.h"

using namespace q4;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "uso: %s <shard1.gguf> --ids a,b,c [--n N] [--ctx C] [--trace pref] [--debug]\n", argv[0]); return 2; }
    std::string path = argv[1], trace, prompt;
    std::vector<int> ids;
    int n_gen = 0, ctx = 512;
    bool debug = false, detok = false, gpu = false, gpu_full = false;
    double evram = -1.0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ids" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) if (!t.empty()) ids.push_back(atoi(t.c_str()));
        } else if (a == "--n" && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--trace" && i + 1 < argc) trace = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--detok") detok = true;
        else if (a == "--gpu") gpu = true;
        else if (a == "--gpu-full") gpu_full = true;
        else if (a == "--expert-vram-pct" && i + 1 < argc) evram = atof(argv[++i]);
        else if (a == "--debug") debug = true;
        else { fprintf(stderr, "argomento sconosciuto: %s\n", a.c_str()); return 2; }
    }
    if (ids.empty() && prompt.empty()) { fprintf(stderr, "serve --prompt ou --ids\n"); return 2; }
    try {
        // safetensors (HF Qwen4-35B-A3B) -> sidecar GGUF once; GGUF passthrough.
        const std::string gguf_path = resolve_model_path(path);
        if (gguf_path != path) printf("model: %s (converted from safetensors)\n", gguf_path.c_str());
        GGUFFile g(gguf_path);
        Vocab voc = Vocab::load(g);
        if (!ids.empty() && prompt.empty()) { /* ids path: vocab optional */ }
        else if (!prompt.empty()) { ids = Vocab::encode(voc, prompt, true); }
        Model m = Model::load(g);
        const Hparams& h = m.hp;
        if (gpu && !gpu_full) { register_gpu_matvec(); printf("matvec -> GPU (CUDA kernel)\n"); }
        if (gpu_full) gpu = false;   // il forward residente non usa la matvec offload
        Engine fw(m, ctx, gpu_full, evram);
        if (gpu_full) fw.print_gpu_stats(stdout);

        std::vector<uint8_t> tr_ids, tr_dec;
        std::vector<uint8_t> row((size_t)h.n_layer * h.n_expert_used);
        fw.on_route = [&](int il, const int32_t* e, const float*, int k) {
            for (int i = 0; i < k; ++i) row[(size_t)il * h.n_expert_used + i] = (uint8_t)e[i];
        };
        if (debug)
            fw.on_layer = [&](int il, const float* res) {
                double s = 0;
                for (int d = 0; d < h.n_embd; ++d) s += (double)res[d] * res[d];
                printf("  layer %2d  |res[0]| = %.5f   res[0][0..3] = %.5f %.5f %.5f %.5f\n", il, std::sqrt(s), res[0], res[1], res[2], res[3]);
            };

        std::vector<int> seq = ids;
        const int total = (int)ids.size() + std::max(n_gen - 1, 0);
        std::vector<int> out;
        double prefill_ms = 0, decode_ms = 0;   // accumulatores for tok/s
        int prefill_n = 0, decode_n = 0;
        for (int step = 0; step < total; ++step) {
            const bool decode = step >= (int)ids.size();   // il token alimentato e' stato generato dal modello
            auto t0 = std::chrono::steady_clock::now();
            const float* lg = fw.step(seq[step]);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (decode) { decode_ms += ms; ++decode_n; } else { prefill_ms += ms; ++prefill_n; }
            const double tps = decode ? (decode_ms > 0 ? 1000.0 * decode_n / decode_ms : 0.0)
                                      : (prefill_ms > 0 ? 1000.0 * prefill_n / prefill_ms : 0.0);
            if (!trace.empty()) {
                tr_ids.insert(tr_ids.end(), row.begin(), row.end());
                tr_dec.push_back(decode ? 1 : 0);
            }
            if (step >= (int)ids.size() - 1) {
                std::vector<int> o(h.n_vocab);
                std::iota(o.begin(), o.end(), 0);
                std::partial_sort(o.begin(), o.begin() + 5, o.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                printf("pos %3d (%.0f ms | %.2f tok/s)  top5:", fw.pos() - 1, ms, tps);
                for (int i = 0; i < 5; ++i) printf("  %d(%.3f)", o[i], lg[o[i]]);
                printf("\n");
                if (step + 1 < total) { seq.push_back(o[0]); out.push_back(o[0]); }
                else out.push_back(o[0]);
            } else {
                printf("pos %3d (%.0f ms | %.2f tok/s)  prefill\n", fw.pos() - 1, ms, tps);
            }
        }
        printf("generati:");
        for (int t : out) printf(" %d", t);
        printf("\n");
        printf("throughput: prefill %d tok @ %.0f ms (%.2f tok/s) | decode %d tok @ %.0f ms (%.2f tok/s)\n",
               prefill_n, prefill_ms, prefill_ms > 0 ? 1000.0 * prefill_n / prefill_ms : 0.0,
               decode_n, decode_ms, decode_ms > 0 ? 1000.0 * decode_n / decode_ms : 0.0);
        if (detok) {
            printf("prompt+gen (text): %s\n", Vocab::decode(voc, seq, false).c_str());
            printf("gen (text): %s\n", Vocab::decode(voc, out, false).c_str());
        }
        if (!trace.empty()) {
            FILE* a = fopen((trace + ".ids.bin").c_str(), "wb");
            FILE* b = fopen((trace + ".dec.bin").c_str(), "wb");
            if (!a || !b) { fprintf(stderr, "impossibile scrivere il trace\n"); return 1; }
            fwrite(tr_ids.data(), 1, tr_ids.size(), a);
            fwrite(tr_dec.data(), 1, tr_dec.size(), b);
            fclose(a); fclose(b);
            printf("trace: %zu token x %d layer x %d -> %s.{ids,dec}.bin\n", tr_dec.size(), h.n_layer, h.n_expert_used, trace.c_str());
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
    return 0;
}
