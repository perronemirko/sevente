// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// q4_serve_q36 - tool one-shot MINIMALE per Qwen3.6: niente riuso prefisso, niente checkpoint,
// niente MTP/speculative, niente streaming. Solo: load -> prefill (batched GPU) -> decode -> testo.
// Serve a isolare il bug "!!!!": se qui l'output e' coerente il problema e' nella logica del
// daemon q4_serve.cpp; se degrada anche qui il problema e' nel forward (engine).
//
//   uso: q4_serve_q36 <model.gguf> [--ctx 2048] [--max 128] [--temp 0.7] [--top-k 20] [--top-p 0.95]
//        [--chunk 0] [--debug] "prompt..."      (oppure prompt da stdin se manca)
//   --chunk N: dimensione chunk per batched prefill GPU (0 = auto). Solo effetto su GPU.
//   --debug: per ogni token stampa su stderr id, testo, argmax+logit, top-5, min/max e #non-finiti.
//   NB: Q4_PREFILL_CHUNK e' letto da' prefill() e OVERRIDE --chunk (same precedence as the daemon).
// C++14 only. Build CUDA: target q4_serve_q36 (Q4_GPU_FULL).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static void dump_pf_env() {
    // Stamp the same env knobs the daemon q4_serve.cpp sets, so a run of this tool and one of
    // the daemon are apples-to-apples. Unset = default (batched on, chunk 256, gemm on).
    static const char* keys[] = {"Q4_Q36_PF", "Q4_PREFILL_CHUNK", "Q4_PF_GEMM", "Q4_NANCHECK",
                                 "Q4_DBG_RES", "Q4_DEBUG_LAYER32"};
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); ++i) {
        const char* v = getenv(keys[i]);
        fprintf(stderr, "[env] %s=%s\n", keys[i], v ? v : "(unset)");
    }
}

#include "../src/engine.h"
#include "../src/tokenizer.h"
#include "../src/ops.h"

using namespace q4;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <model.gguf> [--ctx N] [--max N] [--temp T] [--top-k K] [--top-p P] [--expert-vram-pct P] [--expert-list FILE] [--kv-host] [--kv-q8|--kv-q4] [--mmap] [--debug] \"prompt\"\n", argv[0]); return 2; }
    std::string path = argv[1];
    int ctx = 2048, max_tokens = 128, chunk_size = 0; double temp = 0.7; int top_k = 0; double top_p = 1.0; bool dbg = false;
    bool kv_host = false, kv_q8 = false, kv_q4 = false, mmap = false;
    double evram = -1.0;
    std::string expert_list;
    std::vector<std::string> words;
    std::vector<int> ids_in;  // --ids a,b,c: feed exact tokeni (bypass tokenizer) for apples-to-apples debug
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--max" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = atof(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) chunk_size = atoi(argv[++i]);
        else if (a == "--debug") dbg = true;
        else if (a == "--kv-host") kv_host = true;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--kv-q4") kv_q4 = true;
        else if (a == "--mmap") mmap = true;   // bulk-upload: l'intero GGUF in VRAM con UN cudaMemcpyAsync (port da qwen4 --mmap)
        else if (a == "--expert-vram-pct" && i + 1 < argc) evram = atof(argv[++i]);
        else if (a == "--expert-list" && i + 1 < argc) expert_list = argv[++i];
        else if (a == "--ids" && i + 1 < argc) {
            std::string s = argv[++i]; std::stringstream ss(s); int v;
            while (ss >> v) { ids_in.push_back(v); if (ss.peek() == ',') ss.ignore(); }
        }
        else words.push_back(a);
    }
    std::string prompt;
    if (!words.empty()) { for (size_t i = 0; i < words.size(); ++i) prompt += (i ? " " : "") + words[i]; }
    else if (!ids_in.empty()) { /* ids mode */ }
    else { std::getline(std::cin, prompt); }
    if (prompt.empty() && ids_in.empty()) { fprintf(stderr, "prompt/ids vuoto\n"); return 2; }

    try {
        GGUFFile* g = new GGUFFile(path);
        Model m = Model::load(*g);
        const Hparams& h = m.hp;
        Vocab voc; bool has_vocab = false;
        try { voc = Vocab::load(*g); has_vocab = true; } catch (const std::exception&) {}
        fprintf(stderr, "model arch=%s layers=%d vocab=%d ctx=%d eos=%d\n", h.arch_name.c_str(), h.n_layer, h.n_vocab, ctx, h.eos_id);

        Engine fw(m, ctx, /*gpu_full=*/true, evram, expert_list, kv_host, kv_q8, /*bulk_vram=*/mmap, kv_q4);
        fw.print_gpu_stats(stderr);
        std::vector<int> seq;
        if (!ids_in.empty()) seq = ids_in;
        else seq = has_vocab ? Vocab::encode(voc, prompt, true) : std::vector<int>();
        if (seq.empty()) { fprintf(stderr, "tokenize fallito\n"); return 1; }
        max_tokens = std::min(max_tokens, ctx - (int)seq.size());

        // batched prefill su GPU (fw.prefill usa k_matvec_batch / k_gemm_batch per chunk);
        // CPU fallback: per-token loop (stesso percorso del decode).
        const float* lg = nullptr;
        if (fw.is_gpu_full()) {
            dump_pf_env();
            if (chunk_size > 0) {
                const char* e = getenv("Q4_PREFILL_CHUNK");
                if (e && atoi(e) > 0 && atoi(e) != chunk_size)
                    fprintf(stderr, "[warn] --chunk %d overridden by Q4_PREFILL_CHUNK=%s\n", chunk_size, e);
            }
            lg = fw.prefill(seq.data(), (int)seq.size(), true, chunk_size);
            fprintf(stderr, "[prefill] %zu tok batched (chunk=%d)\n", seq.size(), chunk_size);
        } else {
            for (size_t i = 0; i < seq.size(); ++i) lg = fw.step(seq[i], i + 1 == seq.size());
            fprintf(stderr, "[prefill] %zu tok per-token\n", seq.size());
        }

        std::vector<int> out;
        auto topk_info = [&](const float* l, int V, int K, std::string& s) {
            std::vector<std::pair<float,int>> v(V);
            for (int i = 0; i < V; ++i) v[i] = {l[i], i};
            std::partial_sort(v.begin(), v.begin() + K, v.end(), [](const std::pair<float,int>& a, const std::pair<float,int>& b){ return a.first > b.first; });
            for (int i = 0; i < K; ++i) { char buf[64]; snprintf(buf, sizeof buf, " %d(%.2f)", v[i].second, v[i].first); s += buf; }
        };
        for (int gen = 0; gen < max_tokens && lg; ++gen) {
            // sampling minimale: greedy se temp<=0, altrimenti softmax con top_k/top_p
            int chosen;
            
            // DEBUG: controlla logits prima del sampling
            float mn_lg = 1e30f, mxx_lg = -1e30f; long nf_lg = 0;
            for (int i = 0; i < h.n_vocab; ++i) {
                if (!std::isfinite(lg[i])) ++nf_lg;
                else { mn_lg = std::min(mn_lg, lg[i]); mxx_lg = std::max(mxx_lg, lg[i]); }
            }
            fprintf(stderr, "[logits] gen=%d min=%.4f max=%.4f nonfin=%ld\n", gen, mn_lg, mxx_lg, nf_lg);
            if (temp <= 0.0) {
                chosen = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
            } else {
                std::vector<float> l(lg, lg + h.n_vocab);
                float mx = *std::max_element(l.begin(), l.end());
                double S = 0; for (auto& x : l) S += std::exp((double)(x - mx) / temp);
                if (!(S > 0.0)) { fprintf(stderr, "[decode] softmax non valido (S=%g)\n", S); break; }
                // top_k/top_p su copia ordinata: per semplicita' si usa la soglia sul vettore completo
                std::vector<int> idx(h.n_vocab); for (int i = 0; i < h.n_vocab; ++i) idx[i] = i;
                int Kc = h.n_vocab;
                if (top_k > 0 && top_k < h.n_vocab) {
                    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b){ return l[a] > l[b]; });
                    Kc = top_k;
                } else if (top_p < 1.0) {
                    std::sort(idx.begin(), idx.end(), [&](int a, int b){ return l[a] > l[b]; });
                    double c = 0; Kc = h.n_vocab;
                    for (int i = 0; i < h.n_vocab; ++i) { c += std::exp((double)(l[idx[i]] - mx) / temp); if (c >= top_p * S) { Kc = i + 1; break; } }
                }
                double sum = 0; for (int i = 0; i < Kc; ++i) sum += std::exp((double)(l[idx[i]] - mx) / temp);
                static std::mt19937 rng(12345);
                std::uniform_real_distribution<double> u(0.0, 1.0);
                double r = u(rng) * sum, acc = 0; chosen = idx[Kc - 1];
                for (int i = 0; i < Kc; ++i) { acc += std::exp((double)(l[idx[i]] - mx) / temp); if (acc >= r) { chosen = idx[i]; break; } }
            }
            out.push_back(chosen);
            if (dbg) {
                float mn = 1e30f, mxx = -1e30f; long nf = 0;
                for (int i = 0; i < h.n_vocab; ++i) { if (!std::isfinite(lg[i])) ++nf; else { mn = std::min(mn, lg[i]); mxx = std::max(mxx, lg[i]); } }
                int am = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
                std::string t5; topk_info(lg, h.n_vocab, 5, t5);
                fprintf(stderr, "[tok %d] id=%d argmax=%d(%.2f)%s min=%.2f max=%.2f nonfin=%ld\n", gen, chosen, am, lg[am], t5.c_str(), mn, mxx, nf);
            }
            if (h.eos_id >= 0 && chosen == h.eos_id) break;
            if (gen + 1 < max_tokens) lg = fw.step(chosen);
        }

        std::string text = has_vocab ? Vocab::decode(voc, out, false) : "";
        printf("%s\n", text.c_str());
        fprintf(stderr, "[done] %d tok eos=%d\n", (int)out.size(), h.eos_id);
        delete g;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
    return 0;
}
