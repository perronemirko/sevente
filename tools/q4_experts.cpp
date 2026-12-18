// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// q4_experts: calibrazione "prerendering" dei experts. Loada la model, runna forward (CPU oracolo,
// or GPU residente with --gpu) over a set of prompts, raccaila via on_route i experts ACTUALLY used
// per layer, and writa the list (binary) to be letta at startup by GpuForward (--expert-list) to
// promote in VRAM only those experts.
//   uso: q4_experts <shard1.gguf> <out.q4exp> [--ctx 2048] [--gpu] [--topk N] [--prompts FILE | --stdin]
//   Prompts: one per line. If neither --prompts nor --stdin, reads prompts from stdin.
//   --gpu: run the calibration on the GPU-resident forward (faster; needs the CUDA build target
//   q4_experts_cuda). The routing is identical to the CPU path, so the list is the same.
//   --topk N: calibrazione "hot only": conta le FREQUENZE di routing per (layer, esperto) e tiene
//   in lista SOLO i N esperti piu' usati per layer (top-N per frequenza). Default 0 = tutti gli
//   esperti mai routati (comportamento legacy, bit "used at least once").
//   C++14 only.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "../src/tokenizer.h"
#include "../src/expert_list.h"
#include "../src/safetensors.h"

using namespace q4;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "uso: %s <shard1.gguf> <out.q4exp> [--ctx 2048] [--gpu] [--topk N] [--prompts FILE | --stdin]\n", argv[0]); return 2; }
    std::string path = argv[1];
    std::string out = argv[2];
    int ctx = 2048;
    std::string prompts_path;
    bool from_stdin = false;
    bool gpu = false;
    int topk = 0;   // 0 = legacy (tutti gli esperti mai routati); N>0 = top-N per frequenza per layer
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--gpu") gpu = true;
        else if (a == "--topk" && i + 1 < argc) topk = atoi(argv[++i]);
        else if (a == "--prompts" && i + 1 < argc) prompts_path = argv[++i];
        else if (a == "--stdin") from_stdin = true;
    }
    if (topk < 0) topk = 0;

    // Raccaial prompts
    std::vector<std::string> prompts;
    auto collect = [&](std::istream& in) {
        std::string line;
        while (std::getline(in, line)) { if (!line.empty()) prompts.push_back(line); }
    };
    if (!prompts_path.empty()) {
        std::ifstream f(prompts_path);
        if (!f) { fprintf(stderr, "ERRORE: cannot open prompts file: %s\n", prompts_path.c_str()); return 1; }
        collect(f);
    } else {
        collect(std::cin);
    }
    if (prompts.empty()) { fprintf(stderr, "ERRORE: no prompts given (use --prompts FILE or pipe via stdin)\n"); return 1; }

    GGUFFile* g = nullptr;
    try {
        const std::string gguf_path = resolve_model_path(path);
        if (gguf_path != path) fprintf(stderr, "model: %s (converted from safetensors)\n", gguf_path.c_str());
        g = new GGUFFile(gguf_path);
        Model m = Model::load(*g);
        const Hparams& h = m.hp;
        Vocab voc;
        bool has_vocab = false;
        try { voc = Vocab::load(*g); has_vocab = true; }
        catch (const std::exception& e) { fprintf(stderr, "WARN vocab absent: %s\n", e.what()); }
        if (!has_vocab) { fprintf(stderr, "ERRORE: serve needs vocab to encode prompts\n"); return 1; }

        // Engine: gpu_full=false -> CpuForward (oracolo); gpu_full=true -> GpuForward (same on_route hook).
        Engine fw(m, ctx, gpu, -1.0);
        if (gpu) fw.print_gpu_stats(stderr);

        ExpertList el;
        el.n_layer = h.n_layer;
        el.n_expert = h.n_expert;
        el.used.assign((size_t)h.n_layer, std::vector<uint8_t>((size_t)h.n_expert, 0));

        // Frequenze di routing per (layer, esperto): base per la calibrazione "hot only" (--topk).
        std::vector<std::vector<uint64_t>> freq((size_t)h.n_layer, std::vector<uint64_t>((size_t)h.n_expert, 0));

        // Hook: mark the experts used at each layer + conta le frequenze.
        fw.on_route = [&](int il, const int32_t* ids, const float* /*w*/, int k) {
            if (il < 0 || il >= h.n_layer) return;
            std::vector<uint8_t>& u = el.used[il];
            std::vector<uint64_t>& f = freq[il];
            for (int j = 0; j < k; ++j) {
                const int e = ids[j];
                if (e >= 0 && e < h.n_expert) { u[e] = 1; ++f[e]; }
            }
        };

        int total_tokens = 0;
        for (size_t p = 0; p < prompts.size(); ++p) {
            std::vector<int> seq = Vocab::encode(voc, prompts[p], true);
            if (seq.empty()) continue;
            fw.reset();
            for (int tok : seq) {
                if (fw.pos() >= ctx) break;
                fw.step(tok);
                ++total_tokens;
            }
            fprintf(stderr, "[calib] prompt %zu: %zu tokens\n", p, seq.size());
        }

        // Calibrazione "hot only": tieni in lista SOLO i topk esperti piu' usati per layer.
        // Senza --topk (topk=0) il comportamento e' legacy: tutti gli esperti mai routati.
        if (topk > 0) {
            for (int il = 0; il < h.n_layer; ++il) {
                std::vector<int> order((size_t)h.n_expert);
                for (int e = 0; e < h.n_expert; ++e) order[(size_t)e] = e;
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    if (freq[il][(size_t)a] != freq[il][(size_t)b]) return freq[il][(size_t)a] > freq[il][(size_t)b];
                    return a < b;
                });
                std::fill(el.used[il].begin(), el.used[il].end(), 0);
                const int keep = std::min(topk, h.n_expert);
                for (int j = 0; j < keep; ++j) el.used[il][(size_t)order[(size_t)j]] = 1;
            }
            fprintf(stderr, "[calib] topk=%d: lista ridotta ai %d esperti piu' usati per layer\n", topk, std::min(topk, h.n_expert));
        }

        // Count used experts per layer (diagnostic).
        size_t used_total = 0, used_min = (size_t)-1, used_max = 0;
        uint64_t hot_max = 0, hot_min = (uint64_t)-1;   // frequenza del piu' freddo/freddo tra i topk
        for (int il = 0; il < h.n_layer; ++il) {
            size_t c = 0;
            for (int e = 0; e < h.n_expert; ++e) if (el.used[il][e]) ++c;
            used_total += c;
            used_min = std::min(used_min, c);
            used_max = std::max(used_max, c);
            if (topk > 0) {
                // min frequenza tra i esperti TENUTI in lista (quanto e' "caldo" l'ultimo hot) + max assoluta
                uint64_t mn = (uint64_t)-1, mx = 0;
                for (int e = 0; e < h.n_expert; ++e) {
                    const uint64_t f = freq[il][(size_t)e];
                    mx = std::max(mx, f);
                    if (el.used[il][e]) mn = std::min(mn, f);
                }
                if (mn != (uint64_t)-1) { hot_max = std::max(hot_max, mx); hot_min = std::min(hot_min, mn); }
            }
        }
        fprintf(stderr, "[calib] tokens=%d layers=%d experts=%d | used per layer: min=%zu max=%zu avg=%.1f | total=%zu\n",
                total_tokens, h.n_layer, h.n_expert, used_min, used_max,
                h.n_layer ? (double)used_total / h.n_layer : 0.0, used_total);
        if (topk > 0 && hot_min != (uint64_t)-1) {
            fprintf(stderr, "[calib] hot set: freq min tra i topk=%llu, freq max assoluta=%llu\n",
                    (unsigned long long)hot_min, (unsigned long long)hot_max);
        }

        if (!expert_list_save(out, el)) { fprintf(stderr, "ERRORE: cannot write %s\n", out.c_str()); return 1; }
        fprintf(stderr, "[calib] wrote %s\n", out.c_str());
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        if (g) delete g;
        return 1;
    }
    if (g) delete g;
    return 0;
}
