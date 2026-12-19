// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// q4_serve_spec - speculative multi-token decode STANDALONE (non tocca q4_serve.cpp ne' i metodi
// esistenti di GpuForward: usa solo i metodi additivi spec_* di forward_cuda.h).
//
// Loop (greedy only, come lo speculative MTP del daemon):
//   1. t0 = argmax(logits del tronco)              -- sempre accettato (e' la scelta greedy del tronco)
//   2. draft a catena: d1..dN col blocco MTP        (spec_draft_chain, N corse da 1 layer)
//   3. checkpoint stato ricorrente + residuo        (spec_ckpt_get)
//   4. verifica batchata: prefill([t0,d1..dN])      (prefill_logits_all: UN passaggio, logits per posizione)
//   5. accetta il prefisso d1..dK dove il trunk d'accordo; al primo scarto:
//        - K == N: niente rollback, mtp_warm(dN) ripristina l'invariante pos == mtp_pos
//        - K <  N: rollback (spec_ckpt_put) + refeed batchato del prefisso accettato + warm del draft
//
// Uso: q4_serve_spec <model.gguf> [--ctx N] [--max N] [--spec-n N] [--chunk N] [--ids a,b,c]
//        [--expert-list FILE] [--expert-vram-pct P] [--kv-host] [--kv-q8|--kv-q4] [--stats] "prompt"
//   --spec-n N: token di draft per iterazione (default: env Q4_SPEC_N, altrimenti 4).
//   Richiede Q4_MTP_GPU=1 e un modello col blocco nextn (qwen4exp). Greedy: niente temperatura.
//   C++14 only. Build CUDA: target q4_serve_spec (Q4_GPU_FULL).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/qwen/4/forward_cuda.h"
#include "../src/tokenizer.h"
#include "../src/safetensors.h"

using namespace q4;

static int env_int(const char* k, int dflt) {
    const char* v = getenv(k);
    return (v && *v) ? atoi(v) : dflt;
}
static double env_dbl(const char* k, double dflt) {
    const char* v = getenv(k);
    return (v && *v) ? atof(v) : dflt;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "uso: %s <model.gguf> [--ctx N] [--max N] [--spec-n N] [--chunk N] [--ids a,b,c]\n"
            "        [--expert-list FILE] [--expert-vram-pct P] [--kv-host] [--kv-q8|--kv-q4] [--stats] \"prompt\"\n",
            argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    int ctx = 65000, max_tokens = 128, chunk_size = 0;
    int spec_n = env_int("Q4_SPEC_N", 4);
    bool stats = false;
    bool kv_host = env_int("Q4_KV_HOST", 0) != 0;
    bool kv_q8 = env_int("Q4_KV_Q8", 0) != 0;
    bool kv_q4 = env_int("Q4_KV_Q4", 0) != 0;   // Q4 ha la precedence su Q8
    double evram = env_dbl("Q4_EXPERT_VRAM_PCT", -1.0);
    std::string expert_list;
    { const char* e = getenv("Q4_EXPERT_LIST"); if (e && *e) expert_list = e; }
    std::vector<std::string> words;
    std::vector<int> ids_in;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--max" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--spec-n" && i + 1 < argc) spec_n = atoi(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) chunk_size = atoi(argv[++i]);
        else if (a == "--expert-list" && i + 1 < argc) expert_list = argv[++i];
        else if (a == "--expert-vram-pct" && i + 1 < argc) evram = atof(argv[++i]);
        else if (a == "--kv-host") kv_host = true;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--kv-q4") kv_q4 = true;
        else if (a == "--stats") stats = true;
        else if (a == "--ids" && i + 1 < argc) {
            std::string s = argv[++i]; std::stringstream ss(s); int v;
            while (ss >> v) { ids_in.push_back(v); if (ss.peek() == ',') ss.ignore(); }
        }
        else words.push_back(a);
    }
    if (spec_n < 1) spec_n = 1;
    if (spec_n > 64) spec_n = 64;

    std::string prompt;
    if (!words.empty()) { for (size_t i = 0; i < words.size(); ++i) prompt += (i ? " " : "") + words[i]; }
    else if (!ids_in.empty()) { /* ids mode */ }
    else { std::getline(std::cin, prompt); }
    if (prompt.empty() && ids_in.empty()) { fprintf(stderr, "prompt/ids vuoto\n"); return 2; }

    try {
        const std::string gguf_path = resolve_model_path(path);
        if (gguf_path != path) fprintf(stderr, "model: %s (converted from safetensors)\n", gguf_path.c_str());
        GGUFFile* g = new GGUFFile(gguf_path);
        Model m = Model::load(*g);
        const Hparams& h = m.hp;
        if (h.arch != Arch::QWEN4EXP) { fprintf(stderr, "ERRORE: q4_serve_spec supporta solo qwen4exp (arch=%s)\n", h.arch_name.c_str()); return 1; }
        Vocab voc; bool has_vocab = false;
        try { voc = Vocab::load(*g); has_vocab = true; }
        catch (const std::exception& e) { fprintf(stderr, "WARN vocab absent: %s\n", e.what()); }

        fprintf(stderr, "[spec] model arch=%s layers=%d vocab=%d ctx=%d eos=%d spec_n=%d\n",
                h.arch_name.c_str(), h.n_layer, h.n_vocab, ctx, h.eos_id, spec_n);
        GpuForward fw(m, ctx, evram, expert_list, kv_host, kv_q8, false, kv_q4);
        if (!fw.mtp_available()) { fprintf(stderr, "ERRORE: blocco MTP assente (serve Q4_MTP_GPU=1 e un modello col blocco nextn)\n"); return 1; }

        std::vector<int> seq;
        if (!ids_in.empty()) seq = ids_in;
        else seq = has_vocab ? Vocab::encode(voc, prompt, true) : std::vector<int>();
        if (seq.empty()) { fprintf(stderr, "tokenize fallito\n"); return 1; }
        max_tokens = std::min(max_tokens, ctx - (int)seq.size());
        if (max_tokens <= 0) { fprintf(stderr, "ERRORE: prompt piu' lungo di ctx\n"); return 1; }

        // ---- Prefill a chunk + warm della K/V di draft sullo STESSO prefisso ----
        // CS deve combaciare con quello che prefill() usa internamente (env Q4_PREFILL_CHUNK, tetto 1536)
        // per garantire n <= pb_cs (i residui di tutto il chunk restano in pb_res per il warm).
        const int CS = std::min(env_int("Q4_PREFILL_CHUNK", 256) > 0 ? env_int("Q4_PREFILL_CHUNK", 256) : 256, 1536);
        const auto t0_all = std::chrono::steady_clock::now();
        const float* lg = nullptr;
        int i = 0;
        while (i < (int)seq.size()) {
            const int n = std::min(CS, (int)seq.size() - i);
            const bool last = (i + n == (int)seq.size());
            if (last) {
                lg = fw.prefill(seq.data() + i, n, true);
                fw.spec_set_tres_pb(n - 1);   // d_tres := residuo dopo l'ultimo token del prompt
            } else {
                fw.spec_prefill_chunk(seq.data() + i, n);
            }
            fw.spec_warm_chunk(seq.data() + i, n);   // draft KV su todo il chunk (1 layer, senza logits)
            i += n;
        }
        const double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();
        fprintf(stderr, "[prefill] %zu tok in %.2fs (%.0f tok/s) | draft warm ok (mtp_pos=%d pos=%d)\n",
                seq.size(), prefill_s, seq.size() / std::max(prefill_s, 1e-9), fw.mtp_pos(), fw.pos());

        // ---- Decode speculative ----
        const int eos = h.eos_id;
        const int N = spec_n;
        std::vector<int> drafts(N), feed(N + 1), out;
        std::vector<float> L;
        L.resize((size_t)(N + 1) * h.n_vocab);   // prealloc: resize-stable tra le iterazioni
        std::vector<int> refeed;
        long long n_iter = 0, n_draft = 0, n_acc = 0;
        std::string finish = "max_tokens";
        const auto t_dec0 = std::chrono::steady_clock::now();

        while ((int)out.size() < max_tokens && lg) {
            const int t0 = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
            if (eos >= 0 && t0 == eos) { finish = "eos"; break; }
            out.push_back(t0);
            if ((int)out.size() >= max_tokens) break;

            // guardia contesto: servono pos+1 (t0) + Neff (draft) + margine
            const int room = ctx - fw.pos() - 2;
            const int Neff = std::min(N, room);
            if (Neff < 1) { lg = fw.step(t0); continue; }   // fallback: decode plain

            // 1. checkpoint (pos=P, mtp_pos=P, stato ricorrente + residuo del tronco)
            GpuForward::SpecCkpt ck;
            if (!fw.spec_ckpt_get(ck)) throw std::runtime_error("spec_ckpt_get fallito");
            // 2. draft a catena di Neff token
            fw.spec_draft_chain(t0, Neff, drafts.data());
            // 3. verifica batchata: il tronco consuma [t0, d1..dNeff] in UN passaggio
            feed[0] = t0;
            for (int j = 0; j < Neff; ++j) feed[1 + j] = drafts[j];
            fw.prefill_logits_all(feed.data(), Neff + 1, L);
            // 4. accetta il prefisso dove il tronco d'accordo col draft
            int k = 0;
            bool eos_hit = false;
            while (k < Neff) {
                const float* Li = L.data() + (size_t)k * h.n_vocab;
                const int pred = (int)(std::max_element(Li, Li + h.n_vocab) - Li);
                if (pred != drafts[k]) break;
                ++k;
                if (eos >= 0 && drafts[k - 1] == eos) { eos_hit = true; break; }
            }
            ++n_iter; n_draft += Neff; n_acc += k;
            // 5. emetti i draft accettati
            for (int j = 0; j < k; ++j) {
                out.push_back(drafts[j]);
                if ((int)out.size() >= max_tokens) break;
            }
            if (eos_hit) { finish = "eos"; break; }
            if ((int)out.size() >= max_tokens) break;

            if (k == Neff) {
                // tutti accettati: niente rollback. lg = logits dopo dN; mtp_warm(dN) ripristina pos==mtp_pos.
                lg = L.data() + (size_t)Neff * h.n_vocab;
                fw.mtp_warm(drafts[Neff - 1]);
            } else {
                // scarto: rollback allo stato del checkpoint + refeed batchato del prefisso accettato [t0..d_k]
                fw.spec_ckpt_put(ck);
                refeed.clear();
                refeed.push_back(t0);
                for (int j = 0; j < k; ++j) refeed.push_back(drafts[j]);
                fw.prefill(refeed.data(), (int)refeed.size(), false);
                fw.spec_warm_chunk(refeed.data(), (int)refeed.size());
                lg = L.data() + (size_t)k * h.n_vocab;   // logits gia' calciati: stato identico dopo il refeed
            }
        }

        const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();

        std::string text = has_vocab ? Vocab::decode(voc, out, false) : std::string();
        printf("%s\n", text.c_str());
        fflush(stdout);
        const double gen = (double)out.size();
        fprintf(stderr, "[done] %d tok (%zu generati) finish=%s | prefill=%.2fs decode=%.2fs | %.1f tok/s end-to-end\n",
                (int)out.size(), out.size() - seq.size(), finish.c_str(), prefill_s, decode_s, gen / std::max(decode_s, 1e-9));
        if (stats && n_iter > 0) {
            fprintf(stderr, "[spec] iter=%lld draft=%lld accept=%lld rate=%.1f%% draft/iter=%.2f accept/iter=%.2f | tot=%.2fs\n",
                    n_iter, n_draft, n_acc, 100.0 * (double)n_acc / (double)n_draft,
                    (double)n_draft / (double)n_iter, (double)n_acc / (double)n_iter, tot_s);
        }
        delete g;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
    return 0;
}