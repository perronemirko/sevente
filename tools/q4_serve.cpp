// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// q4_serve: daemon del motor. Loada la modell ONE time, poi loop su JSON-lines stdin/stdout.
//   uso: q4_serve <shard1.gguf> [--ctx 2048] [--gpu]
//   Richa riga: {"prompt":"...","max_tokens":64,"temperature":0.0}
//   Ritorna riga: {"text":"...","tokens":N,"finish_reason":"eos|max_tokens|stop"}
//   C++14 only. JSON mini-parser: flat object, keys string, values string|number.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "../src/tokenizer.h"
#include "../src/ops.h"

using namespace q4;

// ---------- mini JSON (flat object) ----------
static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

static bool read_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i; out.clear();
    while (i < s.size()) {
        char c = s[i];
        if (c == '"') { ++i; return true; }
        if (c == '\\' && i + 1 < s.size()) {
            char e = s[i + 1];
            switch (e) {
                case 'n': out.push_back('\n'); break;
                case 't': out.push_back('\t'); break;
                case 'r': out.push_back('\r'); break;
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                default: out.push_back(e); break;
            }
            i += 2;
        } else {
            out.push_back(c); ++i;
        }
    }
    return false;
}

static bool read_number(const std::string& s, size_t& i, double& out) {
    skip_ws(s, i);
    size_t j = i;
    if (j < s.size() && (s[j] == '-' || s[j] == '+')) ++j;
    bool any = false;
    while (j < s.size() && (isdigit((unsigned char)s[j]) || s[j] == '.' || s[j] == 'e' || s[j] == 'E' ||
                            ((s[j] == '-' || s[j] == '+') && j > i && (s[j - 1] == 'e' || s[j - 1] == 'E')))) {
        ++j; any = true;
    }
    if (!any) return false;
    out = std::stod(s.substr(i, j - i));
    i = j;
    return true;
}

static bool parse_request(const std::string& line, std::string& prompt, std::vector<int>& ids,
                          int& max_tokens, double& temperature, bool& stream) {
    size_t i = 0; skip_ws(line, i);
    if (i >= line.size() || line[i] != '{') return false;
    ++i;
    max_tokens = 64; temperature = 0.0; stream = false;
    while (i < line.size()) {
        skip_ws(line, i);
        if (i < line.size() && line[i] == '}') { return true; }
        std::string key;
        if (!read_string(line, i, key)) return false;
        skip_ws(line, i);
        if (i >= line.size() || line[i] != ':') return false;
        ++i; skip_ws(line, i);
        if (key == "prompt") { if (!read_string(line, i, prompt)) return false; }
        else if (key == "max_tokens") { double v; if (!read_number(line, i, v)) return false; max_tokens = (int)v; }
        else if (key == "temperature") { if (!read_number(line, i, temperature)) return false; }
        else if (key == "stream") {
            skip_ws(line, i);
            if (i < line.size() && (line[i] == 't' || line[i] == 'T')) { stream = true; i += 4; }
            else if (i < line.size() && (line[i] == 'f' || line[i] == 'F')) { stream = false; i += 5; }
            else return false;
        }
        else if (key == "ids") {
            if (i >= line.size() || line[i] != '[') return false;
            ++i;
            while (i < line.size()) {
                skip_ws(line, i);
                if (i < line.size() && line[i] == ']') { ++i; break; }
                double v; if (!read_number(line, i, v)) return false;
                ids.push_back((int)v);
                skip_ws(line, i);
                if (i < line.size() && line[i] == ',') { ++i; continue; }
            }
        }
        else {
            if (i < line.size() && line[i] == '"') { std::string dummy; if (!read_string(line, i, dummy)) return false; }
            else if (i < line.size() && line[i] == '[') {
                ++i;
                while (i < line.size()) {
                    skip_ws(line, i);
                    if (i < line.size() && line[i] == ']') { ++i; break; }
                    if (i < line.size() && line[i] == '"') { std::string dummy; if (!read_string(line, i, dummy)) return false; }
                    else { double v; if (!read_number(line, i, v)) return false; }
                    skip_ws(line, i);
                    if (i < line.size() && line[i] == ',') { ++i; continue; }
                }
            }
            else { double v; if (!read_number(line, i, v)) return false; }
        }
        skip_ws(line, i);
        if (i < line.size() && line[i] == ',') { ++i; continue; }
        if (i < line.size() && line[i] == '}') { return true; }
        return false;
    }
    return false;
}

static void json_escape(const std::string& s, std::string& out) {
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                else out.push_back((char)c);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <shard1.gguf> [--ctx 2048] [--gpu | --gpu-full [--expert-vram-gb X] [--expert-list FILE] [--kv-host] [--kv-q8] | --mmap] [--mtp]\n", argv[0]); return 2; }
    std::string path = argv[1];
    int ctx = 2048;
    bool gpu = false;
    bool mtp = false;
    bool gpu_full = false;
    bool kv_host = false;
    bool kv_q8 = false;
    bool mmap = false;
    double evram = -1.0;
    std::string expert_list;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--gpu") gpu = true;
        else if (a == "--mtp") mtp = true;
        else if (a == "--gpu-full") gpu_full = true;
        else if (a == "--kv-host") kv_host = true;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--mmap") mmap = true;
        else if (a == "--expert-vram-gb" && i + 1 < argc) evram = atof(argv[++i]);
        else if (a == "--expert-list" && i + 1 < argc) expert_list = argv[++i];
    }
    // --mmap: push the WHOLE model in VRAM with ONE bulk transfer (fastest load). Implies --gpu-full.
    if (mmap) gpu_full = true;

    GGUFFile* g = nullptr;
    try {
        g = new GGUFFile(path);
        Model m = Model::load(*g);
        const Hparams& h = m.hp;
        // Vocab optional: mini-models/test GGUF may lack tokenizer.ggml.* keys.
        Vocab voc;
        bool has_vocab = false;
        try { voc = Vocab::load(*g); has_vocab = true; }
        catch (const std::exception& e) { fprintf(stderr, "WARN vocab absent: %s\n", e.what()); }
        if (gpu_full) gpu = false;   // il forward residente non usa la matvec offload
        if (gpu) { register_gpu_matvec(); }
        Engine fw(m, ctx, gpu_full, evram, expert_list, kv_host, kv_q8, mmap);
        if (gpu_full) fw.print_gpu_stats(stderr);
        // MTP speculative decoding requires the model to ship the draft block.
        bool use_mtp = mtp && fw.mtp_available();
        if (mtp && !use_mtp) fprintf(stderr, gpu_full ? "WARN: --mtp non supportato con --gpu-full; decode normale\n"
                                                      : "WARN: --mtp requested but model has no MTP block; using plain decode\n");

        std::random_device rd;
        std::mt19937 mt(rd());
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);

        fprintf(stdout, "READY model=%s vocab=%d ctx=%d\n", path.c_str(), h.n_vocab, ctx);
        fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::string prompt; std::vector<int> ids; int max_tokens; double temperature; bool stream = false;
            if (!parse_request(line, prompt, ids, max_tokens, temperature, stream)) {
                printf("{\"error\":\"bad json\"}\n"); fflush(stdout); continue;
            }
            if (max_tokens < 0) max_tokens = 0;

            std::vector<int> seq;
            if (!ids.empty()) { seq = ids; }
            else if (!prompt.empty() && has_vocab) { seq = Vocab::encode(voc, prompt, true); }
            if (seq.empty()) {
                if (stream) { printf("{\"done\":true,\"finish_reason\":\"stop\",\"tokens\":0,\"prefill_ms\":0.0,\"decode_ms\":0.0}\n"); fflush(stdout); }
                else { printf("{\"text\":\"\",\"tokens\":0,\"finish_reason\":\"stop\"}\n"); fflush(stdout); }
                continue;
            }

            fw.reset();
            std::vector<int> out;
            const int eos = h.eos_id;
            std::string finish = "max_tokens";
            const int n_prompt = (int)seq.size();

            // ---- Prefill: trunk + (if MTP) warm the draft KV over the SAME accepted prefix ----
            const float* lg = nullptr;
            const auto t_prefill0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_prompt; ++i) {
                lg = fw.step(seq[i]);
                if (use_mtp) fw.mtp_step(seq[i], fw.trunk_res());  // discard draft logits; keeps mtp_pos_ == pos_
            }
            const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill0).count();
            const auto t_decode0 = std::chrono::steady_clock::now();

            // ---- Streaming: emit only the bytes of the single newly-accepted token.
            // Byte-level BPE: each token maps to whole bytes, so per-token decode
            // concatenated reconstructs valid UTF-8. O(1) per token (no re-decode of
            // the whole sequence, which was O(n^2) and inflated decode_ms). ----
            std::string sent_prefix;
            auto emit_delta = [&](int tok) {
                if (!stream || !has_vocab) return;
                const std::vector<int> one(1, tok);
                const std::string delta = Vocab::decode(voc, one, false);
                if (delta.empty()) return;
                sent_prefix += delta;
                std::string d; json_escape(delta, d);
                printf("{\"delta\":\"%s\",\"tokens\":1}\n", d.c_str());
                fflush(stdout);
            };

            if (use_mtp && temperature <= 0.0) {
                // ---- MTP-1 speculative decode (greedy). Invariant: pos_ == mtp_pos_ == accepted length,
                // both KV caches hold K/V for the accepted tokens at matching positions. ----
                while ((int)out.size() < max_tokens && lg) {
                    const int t0 = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
                    if (eos >= 0 && t0 == eos) { finish = "eos"; break; }
                    // draft the next token from t0 using the current trunk residual
                    const float* dl = fw.mtp_step(t0, fw.trunk_res());
                    const int t1 = (int)(std::max_element(dl, dl + h.n_vocab) - dl);
                    // verify position of t0 with the trunk
                    lg = fw.step(t0);
                    out.push_back(t0);
                    emit_delta(t0);
                    if ((int)out.size() >= max_tokens) break;
                    const int t0v = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
                    if (t0v == t1) {
                        // accept the draft token too, then feed t1 to BOTH to restore the invariant
                        if (eos >= 0 && t1 == eos) { finish = "eos"; out.push_back(t1); emit_delta(t1); break; }
                        out.push_back(t1);
                        emit_delta(t1);
                        lg = fw.step(t1);
                        fw.mtp_step(t1, fw.trunk_res());  // warm draft KV with accepted t1 (discard logits)
                    }
                    // else: t1 rejected; both caches already aligned at the accepted length
                }
            } else {
                // ---- Plain single-token decode (unchanged reference path) ----
                const int total = n_prompt + std::max(max_tokens - 1, 0);
                for (int step = 0; step < total; ++step) {
                    lg = fw.step(seq[step]);
                    if (step >= n_prompt - 1) {
                        int chosen;
                        if (temperature <= 0.0) {
                            chosen = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
                        } else {
                            double mx = -1e30;
                            for (int v = 0; v < h.n_vocab; ++v) if (lg[v] > mx) mx = lg[v];
                            std::vector<float> p(h.n_vocab);
                            double sum = 0.0;
                            for (int v = 0; v < h.n_vocab; ++v) { p[v] = (float)std::exp((double)(lg[v] - mx) / temperature); sum += p[v]; }
                            float r = dist(mt) * (float)sum;
                            double acc = 0.0; chosen = h.n_vocab - 1;
                            for (int v = 0; v < h.n_vocab; ++v) { acc += p[v]; if (acc >= r) { chosen = v; break; } }
                        }
                        if (eos >= 0 && chosen == eos) { finish = "eos"; break; }
                        out.push_back(chosen);
                        emit_delta(chosen);
                        if (step + 1 < total) seq.push_back(chosen);
                    }
                }
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count();
            if (stream && has_vocab) {
                // Deltas already flushed per token; close the stream with the final usage line.
                printf("{\"done\":true,\"finish_reason\":\"%s\",\"tokens\":%d,\"prefill_ms\":%.1f,\"decode_ms\":%.1f}\n",
                       finish.c_str(), (int)out.size(), prefill_ms, decode_ms);
            } else {
                std::string esc;
                if (has_vocab) {
                    std::string text = Vocab::decode(voc, out, false);
                    json_escape(text, esc);
                    printf("{\"text\":\"%s\",\"tokens\":%d,\"finish_reason\":\"%s\",\"prefill_ms\":%.1f,\"decode_ms\":%.1f}\n", esc.c_str(), (int)out.size(), finish.c_str(), prefill_ms, decode_ms);
                } else {
                    std::string ids_s;
                    for (size_t k = 0; k < out.size(); ++k) { if (k) ids_s += ","; ids_s += std::to_string(out[k]); }
                    printf("{\"ids\":[%s],\"tokens\":%d,\"finish_reason\":\"%s\",\"prefill_ms\":%.1f,\"decode_ms\":%.1f}\n", ids_s.c_str(), (int)out.size(), finish.c_str(), prefill_ms, decode_ms);
                }
            }
            fflush(stdout);
            // GPU/VRAM usage after this request -> stderr (routed to Q4_LOG by app.py).
            if (gpu) {
                size_t pinned = 0, freeb = 0, total = 0;
                gpu_stats(&pinned, &freeb, &total);
                const double MB = 1048576.0;
                fprintf(stderr, "[gpu] pinned=%.1fMB free=%.1fMB total=%.1fMB used=%.1fMB\n",
                        pinned / MB, freeb / MB, total / MB, (total - freeb) / MB);
                fflush(stderr);
            }
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        if (g) delete g;
        return 1;
    }
    if (g) delete g;
    return 0;
}
