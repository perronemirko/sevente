// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// q4_serve_spec_daemon: daemon JSON-lines per speculative multi-token decode (MTP chain + batched verification).
//   Protocollo identico a q4_serve.cpp: stdin JSON-lines, stdout JSON-lines, READY handshake, cancel.
//   Uso: q4_serve_spec_daemon <model.gguf> [--ctx N] [--spec-n N] [--expert-list FILE] ...
//   Env: Q4_SPEC_N (default 4), Q4_MTP_GPU=1 richiesto.
//   Build: target q4_serve_spec_cuda (Q4_GPU_FULL).
//
// Loop spec (greedy only):
//   1. t0 = argmax(lg)                           -- sempre accettato
//   2. draft catena d1..dN (spec_draft_chain)    -- N corse MTP da 1 layer
//   3. checkpoint stato (spec_ckpt_get)
//   4. verifica batchata: prefill([t0,d1..dN])   -- UN passaggio, logits per posizione
//   5. accetta prefisso d1..dK; se K<N: rollback + refeed batchato + warm draft
//
// NON tocca q4_serve.cpp ne' i metodi esistenti di GpuForward: usa solo le addizioni spec_* di forward_cuda.h.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../src/qwen/4/forward_cuda.h"
#include "../src/qwen/4/forward_cuda_spec.h"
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

// Mini JSON parser: flat object, keys string, values string|number|bool|null.
static bool json_get_str(const std::string& s, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < s.size() && isspace(s[p])) ++p;
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    std::string r;
    while (p < s.size() && s[p] != '"') {
        if (s[p] == '\\' && p + 1 < s.size()) ++p;
        r += s[p++];
    }
    out = r;
    return true;
}
static bool json_get_int(const std::string& s, const std::string& key, int& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < s.size() && isspace(s[p])) ++p;
    char* end;
    out = (int)strtol(s.c_str() + p, &end, 10);
    return end != s.c_str() + p;
}
static bool json_get_bool(const std::string& s, const std::string& key, bool& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < s.size() && isspace(s[p])) ++p;
    if (s.compare(p, 4, "true") == 0) { out = true; return true; }
    if (s.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "uso: %s <model.gguf> [--ctx N] [--spec-n N] [--expert-list FILE] [--expert-vram-pct P] [--kv-host] [--kv-q8|--kv-q4]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    int ctx = 65000;
    int spec_n = env_int("Q4_SPEC_N", 4);
    bool kv_host = env_int("Q4_KV_HOST", 0) != 0;
    bool kv_q8 = env_int("Q4_KV_Q8", 0) != 0;
    bool kv_q4 = env_int("Q4_KV_Q4", 0) != 0;   // Q4 ha la precedence su Q8
    double evram = env_dbl("Q4_EXPERT_VRAM_PCT", -1.0);
    std::string expert_list;
    { const char* e = getenv("Q4_EXPERT_LIST"); if (e && *e) expert_list = e; }
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--spec-n" && i + 1 < argc) spec_n = atoi(argv[++i]);
        else if (a == "--expert-list" && i + 1 < argc) expert_list = argv[++i];
        else if (a == "--expert-vram-pct" && i + 1 < argc) evram = atof(argv[++i]);
        else if (a == "--kv-host") kv_host = true;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--kv-q4") kv_q4 = true;
    }
    if (spec_n < 1) spec_n = 1;
    if (spec_n > 64) spec_n = 64;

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

        fprintf(stderr, "[spec-daemon] model arch=%s layers=%d vocab=%d ctx=%d eos=%d spec_n=%d\n",
                h.arch_name.c_str(), h.n_layer, h.n_vocab, ctx, h.eos_id, spec_n);
        GpuForwardSpec fw(m, ctx, spec_n, evram, expert_list, kv_host, kv_q8, kv_q4);
        if (!fw.mtp_available()) { fprintf(stderr, "ERRORE: blocco MTP assente (serve Q4_MTP_GPU=1 e un modello col blocco nextn)\n"); return 1; }
        fprintf(stderr, "[spec-daemon] n_lanes=%d draft_kv=%.1f MB scratch=%.1f MB\n",
                fw.n_lanes(), fw.stats().draft_kv_bytes / 1048576.0, fw.stats().draft_scratch_bytes / 1048576.0);

        fprintf(stdout, "READY model=%s vocab=%d ctx=%d cancel=1\n", path.c_str(), h.n_vocab, ctx);
        fflush(stdout);

        std::atomic<bool> cancelled{false};
        std::thread reader([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                bool c = false;
                if (json_get_bool(line, "cancel", c) && c) { cancelled = true; fprintf(stderr, "[spec-daemon] cancel ricevuto\n"); }
            }
        });
        reader.detach();

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            cancelled = false;
            std::string prompt;
            int max_tokens = 128;
            bool stream = false;
            json_get_str(line, "prompt", prompt);
            json_get_int(line, "max_tokens", max_tokens);
            json_get_bool(line, "stream", stream);
            if (prompt.empty()) { printf("{\"error\":\"prompt vuoto\"}\n"); fflush(stdout); continue; }

            std::vector<int> seq = has_vocab ? Vocab::encode(voc, prompt, true) : std::vector<int>();
            if (seq.empty()) { printf("{\"error\":\"tokenize fallito\"}\n"); fflush(stdout); continue; }
            max_tokens = std::min(max_tokens, ctx - (int)seq.size());
            if (max_tokens <= 0) { printf("{\"error\":\"prompt piu' lungo di ctx\"}\n"); fflush(stdout); continue; }

            const auto t0_all = std::chrono::steady_clock::now();
            // Prefill a chunk + warm draft
            const int CS = std::min(env_int("Q4_PREFILL_CHUNK", 256) > 0 ? env_int("Q4_PREFILL_CHUNK", 256) : 256, 1536);
            const float* lg = nullptr;
            int i = 0;
            while (i < (int)seq.size()) {
                const int n = std::min(CS, (int)seq.size() - i);
                const bool last = (i + n == (int)seq.size());
                if (last) {
                    lg = fw.trunk().prefill(seq.data() + i, n, true);
                } else {
                    fw.trunk().prefill(seq.data() + i, n, false);
                }
                i += n;
            }
            // Warm della K/V di draft: il tronco ha gia' visto tutto il prompt; il draft deve
            // vedere lo stesso prefisso. spec_warm_chunk del trunk (GpuForward) va bene.
            fw.trunk().spec_warm_chunk(seq.data(), (int)seq.size());
            const double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();
            fprintf(stderr, "[spec-daemon] prefill %zu tok in %.2fs (%.0f tok/s) | pos=%d\n",
                    seq.size(), prefill_s, seq.size() / std::max(prefill_s, 1e-9), fw.pos());

            // Decode spec (greedy)
            const int eos = h.eos_id;
            const int N = spec_n;
            std::vector<int> drafts(N), feed(N + 1), out;
            std::vector<float> L;
            L.resize((size_t)(N + 1) * h.n_vocab);
            std::vector<int> refeed;
            long long n_iter = 0, n_draft = 0, n_acc = 0;
            std::string finish = "max_tokens";
            std::string pending;
            const auto t_dec0 = std::chrono::steady_clock::now();

            auto emit_delta = [&](int tok) {
                if (!stream || !has_vocab) return;
                std::string t = Vocab::decode(voc, std::vector<int>{tok}, false);
                pending += t;
                size_t n = 0;
                // utf8_ok_len: byte completi
                for (size_t j = 0; j < pending.size(); ++j) {
                    unsigned char c = pending[j];
                    if ((c & 0x80) == 0) n = j + 1;
                    else if ((c & 0xE0) == 0xC0 && j + 1 < pending.size()) n = j + 2;
                    else if ((c & 0xF0) == 0xE0 && j + 2 < pending.size()) n = j + 3;
                    else if ((c & 0xF8) == 0xF0 && j + 3 < pending.size()) n = j + 4;
                }
                if (n == 0) return;
                std::string esc;
                for (size_t j = 0; j < n; ++j) {
                    char buf[8];
                    snprintf(buf, sizeof buf, "\\u%04x", pending[j]);
                    esc += buf;
                }
                printf("{\"delta\":\"%s\"}\n", esc.c_str());
                fflush(stdout);
                pending.erase(0, n);
            };

            while ((int)out.size() < max_tokens && lg && !cancelled) {
                const int t0 = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
                if (eos >= 0 && t0 == eos) { finish = "eos"; break; }
                out.push_back(t0);
                emit_delta(t0);
                if ((int)out.size() >= max_tokens) break;

                const int room = ctx - fw.pos() - 2;
                const int Neff = std::min(N, room);
                if (Neff < 1) { lg = fw.trunk().step(t0); continue; }

                GpuForwardSpec::SpecCkpt ck;
                if (!fw.spec_ckpt_get(ck)) throw std::runtime_error("spec_ckpt_get fallito");
                fw.spec_draft_parallel(t0, drafts.data());
                feed[0] = t0;
                for (int j = 0; j < Neff; ++j) feed[1 + j] = drafts[j];
                fw.spec_verify(feed.data(), Neff + 1, L);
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
                for (int j = 0; j < k; ++j) {
                    out.push_back(drafts[j]);
                    emit_delta(drafts[j]);
                    if ((int)out.size() >= max_tokens) break;
                }
                if (eos_hit) { finish = "eos"; break; }
                if ((int)out.size() >= max_tokens) break;

                if (k == Neff) {
                    lg = L.data() + (size_t)Neff * h.n_vocab;
                    fw.trunk().mtp_warm(drafts[Neff - 1]);
                } else {
                    fw.spec_ckpt_put(ck);
                    refeed.clear();
                    refeed.push_back(t0);
                    for (int j = 0; j < k; ++j) refeed.push_back(drafts[j]);
                    fw.trunk().prefill(refeed.data(), (int)refeed.size(), false);
                    fw.trunk().spec_warm_chunk(refeed.data(), (int)refeed.size());
                    lg = L.data() + (size_t)k * h.n_vocab;
                }
            }
            if (finish == "max_tokens" && cancelled) finish = "cancelled";
            const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
            const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();

            if (stream && has_vocab) {
                if (!pending.empty()) {
                    std::string esc;
                    for (char c : pending) { char buf[8]; snprintf(buf, sizeof buf, "\\u%04x", c); esc += buf; }
                    printf("{\"delta\":\"%s\"}\n", esc.c_str());
                }
                printf("{\"done\":true,\"finish_reason\":\"%s\",\"tokens\":%d,\"prefill_ms\":%.1f,\"decode_ms\":%.1f}\n",
                       finish.c_str(), (int)out.size(), prefill_s * 1000.0, decode_s * 1000.0);
            } else {
                std::string text = has_vocab ? Vocab::decode(voc, out, false) : "";
                std::string esc;
                for (char c : text) {
                    if (c == '"' || c == '\\') esc += '\\';
                    if (c == '\n') { esc += "\\n"; continue; }
                    if (c == '\r') { esc += "\\r"; continue; }
                    if (c == '\t') { esc += "\\t"; continue; }
                    esc += c;
                }
                printf("{\"text\":\"%s\",\"tokens\":%d,\"finish_reason\":\"%s\",\"prefill_ms\":%.1f,\"decode_ms\":%.1f}\n",
                       esc.c_str(), (int)out.size(), finish.c_str(), prefill_s * 1000.0, decode_s * 1000.0);
            }
            fflush(stdout);
            if (n_iter > 0) {
                fprintf(stderr, "[spec-daemon] iter=%lld draft=%lld accept=%lld rate=%.1f%% | tot=%.2fs\n",
                        n_iter, n_draft, n_acc, 100.0 * (double)n_acc / (double)n_draft, tot_s);
            }
        }
        delete g;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
    return 0;
}