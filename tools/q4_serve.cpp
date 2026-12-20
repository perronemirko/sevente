// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// q4_serve: daemon del motore. Loada la modell ONE time, poi loop su JSON-lines stdin/stdout.
//   uso: q4_serve <shard1.gguf> [--ctx 2048] [--gpu]
//   Richa riga: {"prompt":"...","max_tokens":64,"temperature":0.0}
//        opzionali: "stream":true, "top_k":40, "top_p":0.9, "min_p":0.05, "seed":42,
//                   "frequency_penalty":0.0, "presence_penalty":0.0, "repeat_penalty":1.1
//   Ritorna riga: {"text":"...","tokens":N,"finish_reason":"eos|max_tokens|stop|cancelled",...,"prompt_tokens":P,"cached_tokens":C}
//        (P = token del prompt, C = quelli riusati dalla cache: servono alla dashboard per il costo dei token)
//   Cancel: una riga {"cancel":true} interrompe la generazione in corso (o gia' accodata):
//           il daemon chiude comunque con la riga finale (finish_reason "cancelled"), quindi il
//           protocollo richiesta/risposta resta allineato. Annuncia cancel=1 nella riga READY.
//   Errori: {"error":"..."} (una riga, al posto della risposta).
//   C++14 only. JSON mini-parser: flat object, keys string, values string|number|bool|null.
//   Build: serve il supporto ai thread (-pthread / Threads::Threads).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../src/engine.h"
#include "../src/tokenizer.h"
#include "../src/ops.h"
#include "../src/expert_list.h"
#include "../src/safetensors.h"
#include "../src/loop_detect.h"
#include "../src/adaptive_runtime/adaptive_runtime.h"
#include "../src/adaptive_runtime/checkpoint_manager.h"

using namespace q4;
using namespace q4::adaptive;

// ---------- adaptive runtime: StateBlob <-> bytes (per CheckpointManager) ----------
// Layout: u64 data_floats | i32 pos | i32 mtp_pos | i64 prev1 | i64 prev2 | float data[]
// (GPU build: + i32 qsa_max_ctx, qsa_idx_dim, qsa_kpool | u64 qsa_raw_n, qsa_pool_n | float qsa_raw[], qsa_pool[])
static void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t)((v >> (i * 8)) & 0xff));
}
static void append_i32(std::vector<uint8_t>& out, int32_t v) {
    uint32_t u; memcpy(&u, &v, 4);
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t)((u >> (i * 8)) & 0xff));
}
static void append_i64(std::vector<uint8_t>& out, int64_t v) {
    uint64_t u; memcpy(&u, &v, 8);
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t)((u >> (i * 8)) & 0xff));
}
static void append_f32s(std::vector<uint8_t>& out, const std::vector<float>& v) {
    append_u64(out, v.size());
    const uint8_t* p = (const uint8_t*)v.data();
    out.insert(out.end(), p, p + v.size() * sizeof(float));
}

static void state_blob_serialize(const StateBlob& b, std::vector<uint8_t>& out) {
    append_u64(out, b.data.size());
    append_i32(out, b.pos); append_i32(out, b.mtp_pos); append_i64(out, b.prev1); append_i64(out, b.prev2);
    const uint8_t* p = (const uint8_t*)b.data.data();
    out.insert(out.end(), p, p + b.data.size() * sizeof(float));
#ifdef Q4_GPU_FULL
    append_i32(out, b.qsa_max_ctx); append_i32(out, b.qsa_idx_dim); append_i32(out, b.qsa_kpool);
    append_f32s(out, b.qsa_raw);
    append_f32s(out, b.qsa_pool);
#endif
}

static bool state_blob_deserialize(const std::vector<uint8_t>& in, StateBlob& b) {
    size_t off = 0;
    auto rd_u64 = [&in, &off](uint64_t& v) -> bool {
        if (off + 8 > in.size()) return false;
        v = 0; for (int i = 0; i < 8; ++i) v |= (uint64_t)in[off + i] << (i * 8);
        off += 8; return true;
    };
    auto rd_i32 = [&in, &off](int32_t& v) -> bool {
        uint32_t u = 0;
        if (off + 4 > in.size()) return false;
        for (int i = 0; i < 4; ++i) u |= (uint32_t)in[off + i] << (i * 8);
        off += 4; memcpy(&v, &u, 4); return true;
    };
    auto rd_i64 = [&rd_u64](int64_t& v) -> bool {
        uint64_t u = 0;
        if (!rd_u64(u)) return false;
        memcpy(&v, &u, 8); return true;
    };
    auto rd_f32s = [&in, &off, &rd_u64](std::vector<float>& v) -> bool {
        uint64_t n = 0;
        if (!rd_u64(n)) return false;
        if (off + n * sizeof(float) > in.size()) return false;
        v.resize((size_t)n);
        if (n) memcpy(v.data(), in.data() + off, (size_t)n * sizeof(float));
        off += (size_t)n * sizeof(float);
        return true;
    };
    uint64_t n = 0;
    if (!rd_u64(n)) return false;
    if (off + n * sizeof(float) > in.size()) return false;
    b.data.resize((size_t)n);
    if (n) memcpy(b.data.data(), in.data() + off, (size_t)n * sizeof(float));
    off += (size_t)n * sizeof(float);
    int32_t pos_val = 0, mtp_val = 0;
    int64_t prev1_val = 0, prev2_val = 0;
    if (!rd_i32(pos_val) || !rd_i32(mtp_val) || !rd_i64(prev1_val) || !rd_i64(prev2_val)) return false;
    b.pos = pos_val; b.mtp_pos = mtp_val; b.prev1 = prev1_val; b.prev2 = prev2_val;
#ifdef Q4_GPU_FULL
    if (!rd_i32(b.qsa_max_ctx) || !rd_i32(b.qsa_idx_dim) || !rd_i32(b.qsa_kpool)) return false;
    if (!rd_f32s(b.qsa_raw) || !rd_f32s(b.qsa_pool)) return false;
#endif
    return true;
}

// ---------- parametri di campionamento ----------
struct Sampling {
    int top_k = 0;           // 0 = off
    double top_p = 1.0;      // 1 = off
    double min_p = 0.0;      // 0 = off
    double freq = 0.0;       // frequency_penalty (OpenAI)
    double pres = 0.0;       // presence_penalty (OpenAI)
    double rep = 1.0;        // repeat_penalty (stile llama.cpp), 1 = off
    long long seed = -1;     // <0 = non deterministico
    bool penalties() const { return freq != 0.0 || pres != 0.0 || rep != 1.0; }
};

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
                          int& max_tokens, double& temperature, bool& stream, Sampling& sp) {
    size_t i = 0; skip_ws(line, i);
    if (i >= line.size() || line[i] != '{') return false;
    ++i;
    max_tokens = 64; temperature = 0.0; stream = false; sp = Sampling();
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
        else if (key == "top_k") { double v; if (!read_number(line, i, v)) return false; sp.top_k = (int)v; }
        else if (key == "top_p") { double v; if (!read_number(line, i, v)) return false; sp.top_p = v; }
        else if (key == "min_p") { double v; if (!read_number(line, i, v)) return false; sp.min_p = v; }
        else if (key == "seed") { double v; if (!read_number(line, i, v)) return false; sp.seed = (long long)v; }
        else if (key == "frequency_penalty") { double v; if (!read_number(line, i, v)) return false; sp.freq = v; }
        else if (key == "presence_penalty") { double v; if (!read_number(line, i, v)) return false; sp.pres = v; }
        else if (key == "repeat_penalty") { double v; if (!read_number(line, i, v)) return false; sp.rep = v; }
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
            else if (i < line.size() && (line[i] == 't' || line[i] == 'f' || line[i] == 'n')) {
                i += (line[i] == 'f') ? 5 : 4;   // true / false / null
            }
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

// Numero di byte iniziali di s che formano caratteri UTF-8 completi. Un carattere multibyte puo'
// essere spezzato tra due token (BPE a livello di byte): inviare meta' carattere in una riga e
// l'altra meta' nella successiva fa comparire U+FFFD in chat (emoji, CJK, accenti rari).
static size_t utf8_ok_len(const std::string& s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80) continue;                       // byte di continuazione: cerca il lead
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > back ? n - back : n;                      // sequenza incompleta => trattienila
    }
    return n;
}

// ---------- campionamento ----------
// Ordine: penalita' -> temperatura -> top_k -> top_p -> min_p. Le penalita' guardano i token
// generati finora (hist). Con temperatura <= 0 e' un argmax sui logit penalizzati.
static int sample_token(const float* lg, int V, double temp, const Sampling& sp,
                        const std::vector<int>& hist, std::mt19937& rng) {
    std::vector<float> l(lg, lg + V);
    if (sp.penalties()) {
        std::unordered_map<int, int> cnt;
        for (int t : hist) if (t >= 0 && t < V) ++cnt[t];
        for (const auto& kv : cnt) {
            float x = l[kv.first];
            if (sp.rep != 1.0) x = x > 0 ? (float)(x / sp.rep) : (float)(x * sp.rep);
            x -= (float)(kv.second * sp.freq + sp.pres);
            l[kv.first] = x;
        }
    }
    if (temp <= 0.0) return (int)(std::max_element(l.begin(), l.end()) - l.begin());

    const bool trunc = sp.top_p < 1.0 || sp.min_p > 0.0;
    int K = V;
    if (sp.top_k > 0 && sp.top_k < V) K = sp.top_k;
    else if (trunc) K = std::min(V, 1024);          // tetto sui candidati: evita un sort da 150k elementi per token
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    auto by_logit = [&](int a, int b) { return l[a] > l[b]; };
    if (K < V) { std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), by_logit); idx.resize(K); }
    else if (trunc) std::sort(idx.begin(), idx.end(), by_logit);

    float mx = -1e30f;
    for (int v : idx) if (l[v] > mx) mx = l[v];
    std::vector<double> p(idx.size());
    double S = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) { p[i] = std::exp((double)(l[idx[i]] - mx) / temp); S += p[i]; }

    size_t keep = idx.size();
    if (sp.top_p < 1.0) {
        double c = 0.0;
        for (size_t i = 0; i < keep; ++i) { c += p[i]; if (c >= sp.top_p * S) { keep = i + 1; break; } }
    }
    if (sp.min_p > 0.0) while (keep > 1 && p[keep - 1] < sp.min_p) --keep;   // p[0] == 1.0 e' la probabilita' massima

    double sum = 0.0;
    for (size_t i = 0; i < keep; ++i) sum += p[i];
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double r = u(rng) * sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) { acc += p[i]; if (acc >= r) return idx[i]; }
    return idx[keep - 1];
}

// ---------- thread lettore di stdin: permette il cancel durante la generazione ----------
// Le richieste finiscono in coda con un numero progressivo; {"cancel":true} annulla tutte quelle
// ricevute fino a quel momento (compresa quella in corso). Un cancel che arriva a motore fermo
// non ha effetto sulle richieste successive (hanno un numero piu' alto).
static std::mutex g_qm;
static std::condition_variable g_qcv;
static std::deque<std::pair<long, std::string>> g_q;
static bool g_eof = false;
static std::atomic<long> g_cancel_upto(0);

static void reader_thread() {
    std::string line;
    long n = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line.compare(0, 10, "{\"cancel\":") == 0) { g_cancel_upto.store(n); continue; }
        { std::lock_guard<std::mutex> lk(g_qm); g_q.emplace_back(++n, line); }
        g_qcv.notify_one();
    }
    { std::lock_guard<std::mutex> lk(g_qm); g_eof = true; }
    g_qcv.notify_all();
}

static bool next_request(long& id, std::string& line) {
    std::unique_lock<std::mutex> lk(g_qm);
    g_qcv.wait(lk, [] { return !g_q.empty() || g_eof; });
    if (g_q.empty()) return false;
    id = g_q.front().first;
    line = std::move(g_q.front().second);
    g_q.pop_front();
    return true;
}

extern char** environ;

// Log verbose di avvio: stampa TUTTE le env Q4_* effettivamente impostate (dopo il parsing degli
// argv, cosi' anche quelle settate dai flag --graph/--fuse/... appaiono), ordinate per nome.
// Poi elenca i default delle note Q4_* non impostate, per riferimento rapido.
static void dump_q4_env() {
    std::vector<std::pair<std::string, std::string>> vars;
    for (char** e = environ; *e; ++e) {
        std::string s(*e);
        if (s.size() > 3 && s.compare(0, 3, "Q4_") == 0) {
            size_t eq = s.find('=');
            if (eq != std::string::npos) vars.emplace_back(s.substr(0, eq), s.substr(eq + 1));
        }
    }
    std::sort(vars.begin(), vars.end());
    fprintf(stderr, "[env] variabili Q4_* impostate (%zu):\n", vars.size());
    for (size_t i = 0; i < vars.size(); ++i)
        fprintf(stderr, "[env]   %s=%s\n", vars[i].first.c_str(), vars[i].second.c_str());
    // Default delle variabili note non impostate (valori effective nel codice).
    static const char* known[] = {
        "Q4_FUSE=0", "Q4_GRAPH=0", "Q4_QSA=0", "Q4_DENSE_ON_RAM=0", "Q4_MTP_GPU=0",
        "Q4_VRAM_MARGIN_MB=256", "Q4_GRAPH_MARGIN_MB=1024", "Q4_VRAM_PIN_GB=(illimitato)",
        "Q4_NANCHECK=0", "Q4_DBG_RES=0", "Q4_DEBUG_LAYER32=0",
        "Q4_NL_THRESH=16", "Q4_MV_MINBLK=0",
        "Q4_PREFILL_CHUNK=256", "Q4_PREFILL_BLOCK=4*Q4_PREFILL_CHUNK",
        "Q4_PF_RING=0", "Q4_PF_RING_BUDGET=auto", "Q4_PF_STREAM_MIN=auto",
        "Q4_PF_HC=1", "Q4_PF_DN=1", "Q4_PF_ATT=1", "Q4_PF_GEMM=1", "Q4_PF_GEMM_DIAG=0",
        "Q4_PF_PROF=0", "Q4_PF_MOE=1",
        "Q4_PROMOTE_EVERY=0", "Q4_PROMOTE_PATH=used.q4exp",
        "Q4_CKPT_EVERY=2048", "Q4_CKPT_MB=2048", "Q4_BATCH_PREFILL=auto(!ckpt)",
        "Q4_LOG=(routing log app.py)",
    };
    bool any_unset = false;
    for (size_t i = 0; !any_unset && i < sizeof(known) / sizeof(known[0]); ++i) {
        std::string kv(known[i]);
        size_t eq = kv.find('=');
        std::string name = kv.substr(0, eq);
        bool set = false;
        for (size_t j = 0; j < vars.size(); ++j) if (vars[j].first == name) { set = true; break; }
        if (!set) {
            if (!any_unset) { fprintf(stderr, "[env] default (non impostate):\n"); any_unset = true; }
            fprintf(stderr, "[env]   %s\n", known[i]);
        }
    }
    fflush(stderr);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <shard1.gguf> [--ctx 2048] [--gpu | --gpu-full [--expert-vram-pct P | --expert-vram-gb G] [--expert-list FILE] [--kv-host] [--kv-q8|--kv-q4] [--dense-on-ram] | --mmap] [--mtp] [--graph] [--fuse] [--adaptive-conf FILE]\n", argv[0]); return 2; }
    std::string path = argv[1];
    int ctx = 2048;
    bool gpu = false;
    bool mtp = false;
    bool gpu_full = false;
    bool kv_host = false;
    bool kv_q8 = false;
    bool kv_q4 = false;
    bool mmap = false;
    double evram = -1.0;
    std::string expert_list;
    std::string adaptive_conf_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--gpu") gpu = true;
        else if (a == "--mtp") mtp = true;
        else if (a == "--graph") setenv("Q4_GRAPH", "1", 1);   // CUDA graph per bucket di pos: elimina l'overhead di lancio
        else if (a == "--fuse") setenv("Q4_FUSE", "1", 1);     // matvec fuse
        else if (a == "--no-gemm") setenv("Q4_PF_GEMM", "0", 1); // batched projection: force the old k_matvec_batch path
        else if (a == "--gemm-diag") setenv("Q4_PF_GEMM_DIAG", "1", 1); // stamp GEMM vs matvec path counts per prefill
        else if (a == "--gpu-full") gpu_full = true;
        else if (a == "--kv-host") kv_host = true;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--kv-q4") kv_q4 = true;   // Q4 ha la precedence su Q8
        else if (a == "--dense-on-ram") setenv("Q4_DENSE_ON_RAM", "1", 1); // lae lae pesi densi in host pinned RAM (zero-copy via PCIe) statt VRAM: free VRAM, pay PCIe per access
        else if (a == "--mmap") mmap = true;
        else if (a == "--expert-vram-pct" && i + 1 < argc) evram = atof(argv[++i]);
        else if (a == "--expert-vram-gb" && i + 1 < argc) {
            // GB is an ABSOLUTE cap, not a percent: it must NOT go through expert_vram_pct (a value
            // of 40 would mean 40% of the device). Set the env the forward now reads.
            char buf[32];
            snprintf(buf, sizeof(buf), "%s", argv[++i]);
            setenv("Q4_EXPERT_VRAM_GB", buf, 1);
        }
        else if (a == "--expert-list" && i + 1 < argc) expert_list = argv[++i];
        else if (a == "--adaptive-conf" && i + 1 < argc) adaptive_conf_path = argv[++i];
    }
    // --mmap: push the WHOLE model in VRAM with ONE bulk transfer (fastest load). Implies --gpu-full.
    if (mmap) gpu_full = true;
    // --mtp sul percorso GPU richiede Q4_MTP_GPU=1 (letta nel costruttore di GpuForward): lo imposta il flag stesso.
    if (mtp && gpu_full) setenv("Q4_MTP_GPU", "1", 0);

    // --- Adaptive Runtime integration ---
    // Load adaptive config from file or use defaults. The [runtime] section of the conf provides
    // defaults for the Q4_* engine knobs: they are applied with setenv(..., overwrite=0) BEFORE
    // dump_q4_env() and before the engine reads them, so an explicit env var (or a CLI flag,
    // which setenv's with overwrite=1 above) always wins over the conf file.
    AdaptiveConfig adaptive_cfg;
    std::string adaptive_conf_file = adaptive_conf_path;
    if (adaptive_conf_file.empty()) {
        const char* env_conf = getenv("Q4_ADAPTIVE_CONF");
        if (env_conf) adaptive_conf_file = env_conf;
        else {
            // Try default locations
            const char* defaults[] = {"adaptive_runtime.conf", "src/adaptive_runtime/adaptive_runtime.conf"};
            for (const char* p : defaults) {
                std::ifstream test(p);
                if (test.good()) { adaptive_conf_file = p; break; }
            }
        }
    }
    bool adaptive_enabled = false;
    if (!adaptive_conf_file.empty()) {
        std::ifstream test(adaptive_conf_file);
        if (test.good()) {
            adaptive_cfg = AdaptiveConfig::load_ini(adaptive_conf_file);
            adaptive_enabled = adaptive_cfg.enabled;
            fprintf(stderr, "[adaptive] loaded config from %s (enabled=%d, observe_only=%d)\n",
                    adaptive_conf_file.c_str(), adaptive_enabled ? 1 : 0, adaptive_cfg.observe_only ? 1 : 0);
        }
    }
    const char* adaptive_env = getenv("Q4_ADAPTIVE");
    if (adaptive_env) {
        adaptive_enabled = (atoi(adaptive_env) != 0);
        fprintf(stderr, "[adaptive] Q4_ADAPTIVE=%s override: enabled=%d\n", adaptive_env, adaptive_enabled ? 1 : 0);
    }
    // Apply the [runtime] knobs as env DEFAULTS (overwrite=0): an explicit env var or a CLI
    // flag (which setenv's with overwrite=1 above) always wins. The engine reads these via getenv.
    if (adaptive_enabled) {
        auto setenv_if_unset = [](const char* name, const std::string& v) {
            if (getenv(name) == nullptr) setenv(name, v.c_str(), 0);
        };
        char buf[64];
        #define Q4_SETENV_INT(name, val) do { snprintf(buf, sizeof(buf), "%d", (int)(val)); setenv_if_unset(name, buf); } while (0)
        #define Q4_SETENV_LL(name, val)  do { snprintf(buf, sizeof(buf), "%lld", (long long)(val)); setenv_if_unset(name, buf); } while (0)
        #define Q4_SETENV_BOOL(name, val) setenv_if_unset(name, (val) ? "1" : "0")
        Q4_SETENV_LL("Q4_VRAM_MARGIN_MB", adaptive_cfg.vram_margin_mb);
        Q4_SETENV_LL("Q4_GRAPH_MARGIN_MB", adaptive_cfg.graph_margin_mb);
        if (adaptive_cfg.vram_pin_gb > 0.0) { snprintf(buf, sizeof(buf), "%.3f", adaptive_cfg.vram_pin_gb); setenv_if_unset("Q4_VRAM_PIN_GB", buf); }
        if (adaptive_cfg.expert_vram_gb >= 0.0) { snprintf(buf, sizeof(buf), "%.3f", adaptive_cfg.expert_vram_gb); setenv_if_unset("Q4_EXPERT_VRAM_GB", buf); }
        Q4_SETENV_INT("Q4_PROMOTE_EVERY", adaptive_cfg.promote_every);
        if (!adaptive_cfg.promote_path.empty()) setenv_if_unset("Q4_PROMOTE_PATH", adaptive_cfg.promote_path);
        Q4_SETENV_BOOL("Q4_KV_HOST", adaptive_cfg.kv_host);
        Q4_SETENV_BOOL("Q4_KV_Q8", adaptive_cfg.kv_q8);
        Q4_SETENV_BOOL("Q4_KV_Q4", adaptive_cfg.kv_q4);
        Q4_SETENV_BOOL("Q4_DENSE_ON_RAM", adaptive_cfg.dense_on_ram);
        Q4_SETENV_BOOL("Q4_FUSE", adaptive_cfg.fuse);
        Q4_SETENV_BOOL("Q4_GRAPH", adaptive_cfg.graph);
        Q4_SETENV_BOOL("Q4_QSA", adaptive_cfg.qsa);
        Q4_SETENV_BOOL("Q4_MTP_GPU", adaptive_cfg.mtp_gpu);
        Q4_SETENV_BOOL("Q4_PF_GEMM", adaptive_cfg.pf_gemm);
        Q4_SETENV_BOOL("Q4_PF_GEMM_DIAG", adaptive_cfg.pf_gemm_diag);
        Q4_SETENV_BOOL("Q4_PF_HC", adaptive_cfg.pf_hc);
        Q4_SETENV_BOOL("Q4_PF_DN", adaptive_cfg.pf_dn);
        Q4_SETENV_BOOL("Q4_PF_ATT", adaptive_cfg.pf_att);
        Q4_SETENV_BOOL("Q4_PF_MOE", adaptive_cfg.pf_moe);
        Q4_SETENV_BOOL("Q4_PF_PROF", adaptive_cfg.pf_prof);
        Q4_SETENV_INT("Q4_PF_RING", adaptive_cfg.pf_ring);
        Q4_SETENV_INT("Q4_PF_RING_BUDGET", adaptive_cfg.pf_ring_budget_mb);
        Q4_SETENV_INT("Q4_PF_STREAM_MIN", adaptive_cfg.pf_stream_min);
        Q4_SETENV_INT("Q4_PREFILL_CHUNK", adaptive_cfg.prefill_chunk);
        Q4_SETENV_INT("Q4_PREFILL_BLOCK", adaptive_cfg.prefill_block);
        if (adaptive_cfg.batch_prefill >= 0) Q4_SETENV_INT("Q4_BATCH_PREFILL", adaptive_cfg.batch_prefill);
        Q4_SETENV_INT("Q4_CKPT_EVERY", adaptive_cfg.ckpt_every);
        Q4_SETENV_LL("Q4_CKPT_MB", adaptive_cfg.ckpt_mb);
        if (!adaptive_cfg.ckpt_file.empty()) setenv_if_unset("Q4_CKPT_FILE", adaptive_cfg.ckpt_file);
        Q4_SETENV_INT("Q4_NANCHECK", adaptive_cfg.nancheck);
        Q4_SETENV_INT("Q4_DBG_RES", adaptive_cfg.dbg_res);
        Q4_SETENV_INT("Q4_DEBUG_LAYER32", adaptive_cfg.debug_layer32);
        Q4_SETENV_INT("Q4_NL_THRESH", adaptive_cfg.nl_thresh);
        Q4_SETENV_INT("Q4_MV_MINBLK", adaptive_cfg.mv_minblk);
        #undef Q4_SETENV_INT
        #undef Q4_SETENV_LL
        #undef Q4_SETENV_BOOL
        // Memory-planner fields: env wins over the conf file.
        if (const char* e = getenv("Q4_VRAM_MARGIN_MB")) adaptive_cfg.vram_headroom_mb = (uint64_t)atoll(e);
        if (const char* e = getenv("Q4_CKPT_MB")) adaptive_cfg.pinned_budget_mb = (uint64_t)atof(e);
        if (const char* e = getenv("Q4_KV_HOST")) adaptive_cfg.auto_kv_placement = (atoi(e) == 0);
        // CLI flags win over the conf file for the engine args parsed above.
        if (evram < 0.0 && adaptive_cfg.expert_vram_pct >= 0.0) evram = adaptive_cfg.expert_vram_pct;
        // GB must NOT be assigned to evram: evram is the expert_vram_pct ctor argument, and a GB
        // value (e.g. 40) would be read as 40% of the device. The forward reads Q4_EXPERT_VRAM_GB,
        // already exported above from the conf; keep it on that channel only.
        if (adaptive_cfg.kv_host) kv_host = true;
        if (adaptive_cfg.kv_q8) kv_q8 = true;
        if (adaptive_cfg.kv_q4) kv_q4 = true;
        if (adaptive_cfg.mtp_gpu) mtp = true;
    }

    // Log completo della configurazione env (dopo i setenv dei flag CLI e dell'adaptive config).
    dump_q4_env();
    
    // Hardware profiling
    HardwareProfile hw_profile;
    if (adaptive_enabled) {
        hw_profile = HardwareProfiler::probe();
        fprintf(stderr, "[adaptive] hardware: %s %s, RAM: %.1f GB, CPUs: %u\n",
                hw_profile.os.c_str(), hw_profile.arch.c_str(),
                hw_profile.ram_total_bytes / 1e9, hw_profile.logical_cpus);
        fprintf(stderr, "[adaptive] fingerprint: %s\n", hw_profile.fingerprint.c_str());
    }
    
    // Initialize adaptive runtime
    std::unique_ptr<AdaptiveRuntime> adaptive_rt;
    if (adaptive_enabled) {
        adaptive_rt.reset(new AdaptiveRuntime(adaptive_cfg));
        fprintf(stderr, "[adaptive] runtime initialized (pcie_adaptive=%d, expert_pct=%u, checkpoint_pct=%u)\n",
                adaptive_cfg.pcie_adaptive ? 1 : 0, adaptive_cfg.expert_pct, adaptive_cfg.checkpoint_pct);
    }

    GGUFFile* g = nullptr;
    try {
        // safetensors (HF Qwen4-35B-A3B) -> sidecar GGUF once; GGUF passthrough.
        const std::string gguf_path = resolve_model_path(path);
        if (gguf_path != path) fprintf(stderr, "model: %s (converted from safetensors)\n", gguf_path.c_str());
        g = new GGUFFile(gguf_path);
        Model m = Model::load(*g);
        const Hparams& h = m.hp;
        // Vocab optional: mini-models/test GGUF may lack tokenizer.ggml.* keys.
        Vocab voc;
        bool has_vocab = false;
        try { voc = Vocab::load(*g); has_vocab = true; }
        catch (const std::exception& e) { fprintf(stderr, "WARN vocab absent: %s\n", e.what()); }
        if (gpu_full) gpu = false;   // il forward residente non usa la matvec offload
        if (gpu) { register_gpu_matvec(); }
        Engine fw(m, ctx, gpu_full, evram, expert_list, kv_host, kv_q8, mmap, kv_q4);
        if (gpu_full) fw.print_gpu_stats(stderr);

        // --- Adaptive memory planning (GPU only) ---
        std::unique_ptr<MemoryPlan> mem_plan;
        if (adaptive_enabled && gpu_full && adaptive_rt) {
            MemorySnapshot snapshot;
            size_t pinned = 0, freeb = 0, total = 0;
            gpu_stats(&pinned, &freeb, &total);
            snapshot.vram_total = total;
            snapshot.vram_free = freeb;
            snapshot.vram_process_used = total - freeb;
            snapshot.ram_available = hw_profile.ram_available_bytes;
            
            // Get current GPU memory usage from engine stats
            Engine::EngineStats stats = fw.stats();
            snapshot.dense_weights = (uint64_t)(stats.dense_vram_gb * 1e9);
            snapshot.experts_resident = (uint64_t)(stats.expert_vram_gb * 1e9);
            snapshot.kv_bytes = (uint64_t)((stats.kv_host_gb + stats.kv_q8_gb) * 1e9);
            
            MemoryRequest request;
            request.desired_experts_vram = snapshot.experts_resident;
            request.desired_kv_vram = snapshot.kv_bytes;
            request.desired_checkpoint_pinned = adaptive_cfg.pinned_budget_mb * 1024 * 1024;
            
            MemoryPlan plan = adaptive_rt->plan(snapshot, request);
            mem_plan.reset(new MemoryPlan(plan));
            
            fprintf(stderr, "[adaptive] memory plan: %s\n", mem_plan->explanation.c_str());
            fprintf(stderr, "[adaptive] expert_vram_budget=%.1f MB, kv_vram_budget=%.1f MB, checkpoint_pinned_budget=%.1f MB\n",
                    mem_plan->expert_vram_budget / 1e6, mem_plan->kv_vram_budget / 1e6, mem_plan->checkpoint_pinned_budget / 1e6);
        }

        // --- expert promotion tracking (runtime rebalance) ---
        // Count expert usage per layer per expert via on_route hook. After every Q4_PROMOTE_EVERY
        // tokens, promote most-used experts to VRAM and demote least-used to host pinned RAM.
        // Writes updated used.q4exp for persistence across restarts.
        const int NL = h.n_layer, NE = h.n_expert;
        const int promote_every = [] {
            const char* e = getenv("Q4_PROMOTE_EVERY");
            return e ? atoi(e) : 0;  // 0 = disabled
        }();
        const std::string promote_path = [] {
            const char* e = getenv("Q4_PROMOTE_PATH");
            return e ? std::string(e) : std::string("used.q4exp");
        }();
        // Cap per layer: quanti esperti sono marcati nella lista di calibrazione INIZIALE (quella
        // caricata all'avvio). Il promote runtime NON deve mai superare questo cap per layer:
        // se la lista iniziale aveva 100 esperti, al massimo 100 restano in VRAM.
        // Q4_PROMOTE_SHRINK=1 (default): in piu' stringe al set realmente HOT (count>0 nell'ultimo
        // window) cosi' se sono sempre gli stessi 8, restano 8 e non 100. =0: comportamento legacy
        // (top-n_keep da budget VRAM, ma sempre cappato dalla lista).
        std::vector<int> list_cap((size_t)NL, NE);
        const int promote_shrink = [] {
            const char* e = getenv("Q4_PROMOTE_SHRINK");
            return e ? atoi(e) : 1;
        }();
        {
            std::string init_path = expert_list;
            if (init_path.empty()) {
                const char* e = getenv("Q4_EXPERT_LIST");
                if (e && *e) init_path = e;
            }
            ExpertList init_el;
            if (!init_path.empty() && expert_list_load(init_path, init_el)
                && init_el.n_layer == NL && init_el.n_expert == NE) {
                int tot = 0;
                for (int il = 0; il < NL; ++il) {
                    int c = 0;
                    for (int e = 0; e < NE; ++e) if (init_el.used[il][e]) ++c;
                    list_cap[(size_t)il] = c > 0 ? c : NE;
                    tot += list_cap[(size_t)il];
                }
                fprintf(stderr, "[promote] cap dalla lista iniziale %s: %d/%d esperti marcati (media %.1f/layer, shrink=%d)\n",
                        init_path.c_str(), tot, NL * NE, NL ? (double)tot / NL : 0.0, promote_shrink);
            } else {
                fprintf(stderr, "[promote] nessuna lista iniziale valida: cap = %d esperti/layer (shrink=%d)\n", NE, promote_shrink);
            }
        }
        std::vector<std::vector<int>> exp_counts((size_t)NL, std::vector<int>((size_t)NE, 0));
        long long routed_tokens = 0;   // token visti davvero da on_route dall'ultimo rebalance (prefill + decode)
        // Statistiche del routing MoE in decodifica: quanti esperti per layer e per token, e quanti esperti DIVERSI
        // sono stati toccati in ogni layer durante la risposta. Attive solo tra rs_on=true e false (il solo decode).
        bool rs_on = false;
        int rs_k = 0;
        long long rs_tok = 0, rs_uniq = 0;
        std::vector<uint8_t> rs_seen((size_t)NL * (size_t)NE, 0);
        auto rs_rec = [&](int il, const int32_t* ids, int k) {
            if (!rs_on || il < 0 || il >= NL) return;
            if (il == 0) ++rs_tok;
            rs_k = k;
            for (int j = 0; j < k; ++j) {
                const int e = ids[j];
                if (e < 0 || e >= NE) continue;
                uint8_t& sn = rs_seen[(size_t)il * (size_t)NE + (size_t)e];
                if (!sn) { sn = 1; ++rs_uniq; }
            }
        };
        if (!(promote_every > 0 && gpu_full))
            fw.on_route = [&](int il, const int32_t* ids, const float* /*w*/, int k) { rs_rec(il, ids, k); };
        if (promote_every > 0 && gpu_full) {
            fw.on_route = [&](int il, const int32_t* ids, const float* /*w*/, int k) {
                rs_rec(il, ids, k);
                if (il < 0 || il >= NL) return;
                if (il == 0) ++routed_tokens;
                std::vector<int>& cnt = exp_counts[(size_t)il];
                for (int j = 0; j < k; ++j) {
                    const int e = ids[j];
                    if (e >= 0 && e < NE) ++cnt[e];
                }
            };
            fprintf(stderr, "[promote] active: every %d tokens, path=%s\n", promote_every, promote_path.c_str());
        }

        // MTP speculative decoding requires the model to ship the draft block.
        bool use_mtp = mtp && fw.mtp_available();
        if (mtp && !use_mtp) fprintf(stderr, gpu_full ? "WARN: --mtp con --gpu-full: il GGUF non ha il blocco MTP (tensori nextn_*) o Q4_MTP_GPU=0; decode normale\n"
                                                      : "WARN: --mtp requested but model has no MTP block; using plain decode\n");

        std::random_device rd;
        std::mt19937 mt(rd());

        fprintf(stdout, "READY model=%s vocab=%d ctx=%d cancel=1\n", path.c_str(), h.n_vocab, ctx);
        fflush(stdout);

        // Da qui in poi stdin lo legge SOLO il thread lettore (detach: se main esce per un'eccezione
        // non deve fare terminate() su un thread ancora bloccato in getline).
        std::thread(reader_thread).detach();

        long req_id = 0;
        std::string line;
        // Riuso del prefisso: token realmente passati al motore (prompt + generati) e modalita' (spec o no) dell'ultima
        // richiesta. DeltaNet e' ricorrente: non si puo' tornare indietro, si riusa solo se i vecchi token sono PREFISSO
        // ESATTO del nuovo prompt (e con almeno un token nuovo, che serve per i logits).
        std::vector<int> fed;
        bool fed_spec = false;
        // Checkpoint dello stato ricorrente (DeltaNet) in RAM host, presi durante il prefill ogni ck_every token e a fine prompt.
        // Permettono di riusare il prefisso COMUNE col turno precedente anche se il prompt cambia in coda (data/ora, contatori
        // di contesto, ...) o il client riscrive il testo generato in modo diverso. Q4_CKPT_EVERY=0 li spegne;
        // Q4_CKPT_MB = budget di RAM per i checkpoint.
        struct Ckpt { int pos; StateBlob b; };
        std::vector<Ckpt> ckpts;
        std::vector<int> ck_seq;   // prompt a cui corrispondono i checkpoint
        const char* ck_e1 = getenv("Q4_CKPT_EVERY");
        const char* ck_e2 = getenv("Q4_CKPT_MB");
        const int ck_every = ck_e1 ? atoi(ck_e1) : 2048;
        size_t ck_budget = (size_t)((ck_e2 ? atof(ck_e2) : 2048.0) * 1048576.0);
        
        // Adaptive runtime: use memory plan to cap checkpoint budget if available
        if (adaptive_enabled && mem_plan && adaptive_cfg.checkpoint_host) {
            size_t adaptive_budget = (size_t)mem_plan->checkpoint_pinned_budget;
            if (adaptive_budget > 0 && adaptive_budget < ck_budget) {
                fprintf(stderr, "[adaptive] checkpoint budget capped by memory plan: %.1f MB -> %.1f MB\n",
                        ck_budget / 1048576.0, adaptive_budget / 1048576.0);
                ck_budget = adaptive_budget;
            }
        }
        
        const size_t ck_base_bytes = fw.state_bytes();
        const bool ck_on = ck_every > 0 && ck_base_bytes > 0 && ck_budget > 0;

        if (ck_on) {
            fprintf(stderr,
                    "[ckpt] ogni %d token, budget dinamico %.1f MB (stato base %.1f MB)\n",
                    ck_every,
                    ck_budget / 1048576.0,
                    ck_base_bytes / 1048576.0);
        } else {
            fprintf(stderr,
                    "[ckpt] spenti (Q4_CKPT_EVERY=%d, stato base=%zu byte, budget=%zu byte)\n",
                    ck_every, ck_base_bytes, ck_budget);
        }

        // Stima della memoria realmente occupata da un checkpoint.
        // capacity() include anche l'eventuale capacità inutilizzata dei vector.
        auto ck_blob_bytes = [](const StateBlob& b) -> size_t {
            return sizeof(Ckpt) + b.data.capacity() * sizeof(float);
        };

        // Adaptive runtime: checkpoint persistence path (if enabled)
        std::string ckpt_persist_path;
        if (adaptive_enabled && adaptive_cfg.persist && adaptive_cfg.checkpoint_host) {
            const char* ckpt_file_env = getenv("Q4_CKPT_FILE");
            if (ckpt_file_env && ckpt_file_env[0]) {
                ckpt_persist_path = ckpt_file_env;
            } else {
                ckpt_persist_path = "q4_checkpoint.ckpt";
            }
            fprintf(stderr, "[adaptive] checkpoint persistence enabled: %s\n", ckpt_persist_path.c_str());
        }

        auto ck_save = [&](int at) {
            if (!ck_on) return;

            for (const Ckpt& c : ckpts)
                if (c.pos == at) return;

            // Adaptive runtime: PCIe admission control for the D2H state transfer.
            // observe_only: just account the transfer; otherwise reject when over quota.
            if (adaptive_enabled && adaptive_rt && adaptive_cfg.pcie_adaptive && ck_base_bytes > 0) {
                auto now_ms = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                bool admitted = adaptive_rt->pcie().try_admit(
                    TransferDirection::D2H, TransferClass::Checkpoint,
                    (uint64_t)ck_base_bytes, now_ms);
                if (!admitted && !adaptive_cfg.observe_only) {
                    fprintf(stderr, "[adaptive] ckpt pos=%d skipped: PCIe D2H quota exceeded\n", at);
                    return;
                }
            }

            Ckpt c;
            c.pos = at;

            bool ok = false;
            try {
                ok = fw.state_get(c.b);
            } catch (const std::exception& e) {
                fprintf(stderr, "[ckpt] non salvato: %s\n", e.what());
            }

            if (!ok) return;

            const size_t need = ck_blob_bytes(c.b);

            if (need > ck_budget) {
                fprintf(stderr,
                        "[ckpt] posizione %d non salvata: %.1f MB oltre il budget di %.1f MB\n",
                        at, need / 1048576.0, ck_budget / 1048576.0);
                return;
            }

            size_t used = 0;
            for (const Ckpt& old : ckpts)
                used += ck_blob_bytes(old.b);

            // Evict oldest-first finché il nuovo checkpoint entra nel budget.
            while (!ckpts.empty() && used > ck_budget - need) {
                size_t oldest = 0;
                for (size_t k = 1; k < ckpts.size(); ++k) {
                    if (ckpts[k].pos < ckpts[oldest].pos)
                        oldest = k;
                }

                used -= ck_blob_bytes(ckpts[oldest].b);
                ckpts.erase(ckpts.begin() + oldest);
            }

            ckpts.push_back(std::move(c));

            // Adaptive runtime: PCIe scheduler stats + checkpoint persistence
            if (adaptive_enabled && adaptive_rt) {
                auto now = std::chrono::steady_clock::now();
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
                
                // Log PCIe stats if adaptive mode is on
                if (adaptive_cfg.pcie_adaptive) {
                    auto stats = adaptive_rt->pcie().stats((uint64_t)ms);
                    fprintf(stderr, "[adaptive] PCIe stats: h2d=%.1f MB, d2h=%.1f MB, rejected_h2d=%llu, rejected_d2h=%llu\n",
                            stats.h2d_bytes / 1e6, stats.d2h_bytes / 1e6,
                            (unsigned long long)stats.rejected_h2d, (unsigned long long)stats.rejected_d2h);
                }
                
                // Persist checkpoint to disk if enabled
                if (!ckpt_persist_path.empty() && adaptive_cfg.persist && adaptive_cfg.checkpoint_host) {
                    std::vector<uint8_t> payload;
                    state_blob_serialize(ckpts.back().b, payload);
                    
                    CheckpointMetadata meta;
                    meta.model_id = path;  // Use model path as identifier
                    meta.hardware_fingerprint = hw_profile.fingerprint;
                    meta.state_schema = 1;
                    meta.flags = CheckpointFlagModelState;
                    meta.token_position = (uint64_t)at;
                    
                    std::string err;
                    if (CheckpointManager::save(ckpt_persist_path, meta, payload.data(), payload.size(), &err)) {
                        fprintf(stderr, "[adaptive] checkpoint persisted to %s (pos=%d, %.1f MB)\n",
                                ckpt_persist_path.c_str(), at, payload.size() / 1e6);
                    } else {
                        fprintf(stderr, "[adaptive] checkpoint persist failed: %s\n", err.c_str());
                    }
                }
            }

            fprintf(stderr,
                    "[ckpt] salvato pos=%d, %.1f MB, totale %.1f / %.1f MB (%zu snapshot)\n",
                    at,
                    need / 1048576.0,
                    (used + need) / 1048576.0,
                    ck_budget / 1048576.0,
                    ckpts.size());
        };

        // Prefill batched: di default come prima (solo se i checkpoint sono spenti). Q4_BATCH_PREFILL=1 lo forza anche
        // con i checkpoint, Q4_BATCH_PREFILL=0 lo spegne.
        const char* bp_env = getenv("Q4_BATCH_PREFILL");
        const bool batch_pf = bp_env ? atoi(bp_env) != 0 : !ck_on;
        
        // Adaptive runtime: periodic PCIe stats logging
        auto last_pcie_log = std::chrono::steady_clock::now();
        const auto pcie_log_interval = std::chrono::milliseconds(adaptive_cfg.sample_interval_ms);
        
        while (next_request(req_id, line)) {
            // Adaptive runtime: periodic PCIe stats logging
            if (adaptive_enabled && adaptive_rt && adaptive_cfg.pcie_adaptive) {
                auto now = std::chrono::steady_clock::now();
                if (now - last_pcie_log >= pcie_log_interval) {
                    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
                    auto stats = adaptive_rt->pcie().stats((uint64_t)ms);
                    fprintf(stderr, "[adaptive] PCIe stats: h2d=%.1f MB, d2h=%.1f MB, rejected_h2d=%llu, rejected_d2h=%llu\n",
                            stats.h2d_bytes / 1e6, stats.d2h_bytes / 1e6,
                            (unsigned long long)stats.rejected_h2d, (unsigned long long)stats.rejected_d2h);
                    last_pcie_log = now;
                }
            }
            auto cancelled = [&]() { return g_cancel_upto.load() >= req_id; };
            std::string prompt; std::vector<int> ids; int max_tokens; double temperature; bool stream = false;
            Sampling sp;
            if (!parse_request(line, prompt, ids, max_tokens, temperature, stream, sp)) {
                printf("{\"error\":\"bad json\"}\n"); fflush(stdout); continue;
            }
            if (max_tokens < 0) max_tokens = 0;
            if (sp.seed >= 0) mt.seed((unsigned)sp.seed);
            // Defaults declared by the GGUF (general.sampling.*): apply only when the request
            // leaves the sampler off (top_k=0 / top_p=1). An explicit request always wins.
            // Without them the sampler runs over the full 248k vocab and degenerates into
            // repetition loops (the model was quantized/trained expecting top_k=20, top_p=0.95).
            if (sp.top_k == 0 && h.smp_top_k > 0) sp.top_k = h.smp_top_k;
            if (sp.top_p >= 1.0 && h.smp_top_p > 0.0 && h.smp_top_p < 1.0) sp.top_p = h.smp_top_p;

            std::vector<int> seq;
            if (!ids.empty()) { seq = ids; }
            else if (!prompt.empty() && has_vocab) { seq = Vocab::encode(voc, prompt, true); }
            if (seq.empty() || cancelled()) {
                const char* fr = seq.empty() ? "stop" : "cancelled";
                if (stream) { printf("{\"done\":true,\"finish_reason\":\"%s\",\"tokens\":0,\"prefill_ms\":0.0,\"decode_ms\":0.0}\n", fr); fflush(stdout); }
                else { printf("{\"text\":\"\",\"tokens\":0,\"finish_reason\":\"%s\"}\n", fr); fflush(stdout); }
                continue;
            }

            // Il prompt deve stare nel contesto; i token generati sono limitati allo spazio rimasto
            // (cosi' max_tokens enorme = "fino a EOS o contesto pieno", senza sforare la KV cache).
            const int n_prompt = (int)seq.size();
            if (n_prompt >= ctx) {
                printf("{\"error\":\"prompt of %d tokens does not fit in ctx=%d\"}\n", n_prompt, ctx); fflush(stdout); continue;
            }
            max_tokens = std::min(max_tokens, ctx - n_prompt);

            const bool spec_now = use_mtp && temperature <= 0.0 && !sp.penalties();
            size_t reuse = 0;
            const char* src = "nessuno";
            if (fed_spec != spec_now) ckpts.clear();   // i checkpoint includono la KV di draft solo in modalita' spec
            // lunghezza del prefisso comune tra il prompt dei checkpoint e il nuovo
            size_t lcp = 0;
            {
                const size_t lim = std::min(ck_seq.size(), seq.size());
                while (lcp < lim && ck_seq[lcp] == seq[lcp]) ++lcp;
            }
            if (!fed.empty() && fed.size() < seq.size() && fed_spec == spec_now && (int)fed.size() == fw.pos() &&
                std::equal(fed.begin(), fed.end(), seq.begin())) {
                reuse = fed.size(); src = "fed";
            } else if (!ckpts.empty()) {
                int best = -1;
                for (size_t k = 0; k < ckpts.size(); ++k)
                    if ((size_t)ckpts[k].pos <= lcp && (size_t)ckpts[k].pos < seq.size() &&
                        (best < 0 || ckpts[k].pos > ckpts[(size_t)best].pos)) best = (int)k;
                if (best >= 0) {
                    bool ok = false;
                    try { ok = fw.state_put(ckpts[(size_t)best].b); }
                    catch (const std::exception& e) { fprintf(stderr, "[ckpt] ripristino fallito: %s\n", e.what()); }
                    if (ok) { reuse = (size_t)ckpts[(size_t)best].pos; fed.assign(seq.begin(), seq.begin() + reuse); src = "checkpoint"; }
                }
            }
            if (reuse == 0) { fw.reset(); fed.clear(); ckpts.clear(); }
            else ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const Ckpt& c) { return (size_t)c.pos > lcp; }), ckpts.end());
            if (ck_on) ck_seq = seq;
            fed_spec = spec_now;
            fprintf(stderr, "[prefix] riuso %zu / %d token del prompt (%s) | prefisso comune col turno prima: %zu token, checkpoint: %zu\n",
                    reuse, n_prompt, src, lcp, ckpts.size());
            std::vector<int> out;
            const int eos = h.eos_id;
            std::string finish = "max_tokens";
            // Rilevatore di loop di ripetizione (vedi src/loop_detect.h): se il modello ripete
            // lo stesso n-gram di token piu' volte, la generazione e' un loop e si interrompe.
            LoopDetector loop_det;
            {
                static const int  LD_NGRAM  = [] { const char* e = getenv("Q4_LOOP_NGRAM");     return e ? atoi(e) : 8; }();
                static const int  LD_THRESH = [] { const char* e = getenv("Q4_LOOP_THRESHOLD"); return e ? atoi(e) : 3; }();
                static const bool LD_ON     = [] { const char* e = getenv("Q4_LOOP_DETECT");    return !e || atoi(e) != 0; }();
                loop_det.configure(LD_NGRAM, LD_THRESH, LD_ON);
            }
            // Lo speculative decode MTP e' greedy: con campionamento o penalita' si usa il percorso normale.
            const bool spec = use_mtp && temperature <= 0.0 && !sp.penalties();

            // ---- Prefill: trunk + (if MTP) warm the draft KV over the SAME accepted prefix ----
            const float* lg = nullptr;
            const auto t_prefill0 = std::chrono::steady_clock::now();
            // Prefill batched a blocchi: funziona anche con i checkpoint (ogni blocco si ferma al checkpoint
            // successivo) e il cancel e' controllato fra un blocco e l'altro. Con spec (MTP) resta per token,
            // perche' serve anche il warm del draft.
            if (batch_pf && !spec && !cancelled()) {
                static const int CS = [] { const char* e = getenv("Q4_PREFILL_CHUNK"); const int v = e ? atoi(e) : 0; return v > 0 ? v : 256; }();
                static const int BLK = [] { const char* e = getenv("Q4_PREFILL_BLOCK"); const int v = e ? atoi(e) : 0; return v > 0 ? v : 4 * CS; }();

                auto t_last = t_prefill0;
                int i_last = (int)reuse;
                int i = (int)reuse;
                while (i < n_prompt && !cancelled()) {
                    int stop = n_prompt;
                    if (ck_on) stop = std::min(stop, (i / ck_every + 1) * ck_every);   // prossimo checkpoint
                    const int n = std::min(stop - i, BLK);          // blocco per chiamata; prefill() lo spezza in chunk da CS
                    const bool last = (i + n == n_prompt);
                    const float* l = fw.prefill(seq.data() + i, n, last, CS);
                    for (int k = 0; k < n; ++k) fed.push_back(seq[i + k]);
                    if (last) lg = l;
                    i += n;
                    if (ck_on && i % ck_every == 0 && i < n_prompt) ck_save(i);
                    const auto now = std::chrono::steady_clock::now();
                    const double dt = std::chrono::duration<double>(now - t_last).count();
                    if (dt >= 1.0) {
                        const double tot =
                            std::chrono::duration<double>(now - t_prefill0).count();
                        const int done = i - (int)reuse;
                        const double inst = (i - i_last) / dt;
                        const double avg = tot > 0 ? done / tot : 0.0;
                        const double dev = inst - avg;
                        const double eta =
                            avg > 0 ? (n_prompt - i) / avg : 0.0;

                        fprintf(stderr,
                            "[prefill] %d/%d (%.1f%%) inst=%.0f tok/s avg=%.0f tok/s dev=%+.0f tok/s eta=%.0fs\n",
                            i, n_prompt, 100.0 * i / n_prompt,
                            inst, avg, dev, eta);
                        fflush(stderr);
                        t_last = now;
                        i_last = i;
                    }

                }
            } else {
            auto t_last = t_prefill0;
            int i_last = (int)reuse;
            for (int i = (int)reuse; i < n_prompt && !cancelled(); ++i) {
                // i logits servono solo dopo l'ultimo token del prompt: gli altri passi li saltano (testa LM + d2h)
                const float* l = fw.step(seq[i], i == n_prompt - 1);
                fed.push_back(seq[i]);
                if (i == n_prompt - 1) lg = l;
                if (spec) fw.mtp_warm(seq[i]);  // solo K/V di draft, niente logits; keeps mtp_pos_ == pos_
                if (ck_on && (i + 1) % ck_every == 0 && i + 1 < n_prompt) ck_save(i + 1);

                const auto now = std::chrono::steady_clock::now();
                const double dt = std::chrono::duration<double>(now - t_last).count();
                if (dt >= 1.0) {
                    const double tot  = std::chrono::duration<double>(now - t_prefill0).count();
                    const int    done = i + 1 - (int)reuse;
                    const double inst = (i + 1 - i_last) / dt;          // tok/s nell'ultimo secondo
                    const double avg  = done / tot;                     // tok/s medio dall'inizio
                    const double eta  = avg > 0 ? (n_prompt - i - 1) / avg : 0.0;
                    fprintf(stderr, "[prefill] %d/%d (%.1f%%) inst=%.0f tok/s avg=%.0f tok/s eta=%.0fs\n",
                            i + 1, n_prompt, 100.0 * (i + 1) / n_prompt, inst, avg, eta);
                    fflush(stderr);
                    t_last = now; i_last = i + 1;
                }
            }
            }
            {
                const double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefill0).count();
                const int done = (int)fed.size() - (int)reuse;
                fprintf(stderr, "[prefill] done %d tok in %.2fs = %.0f tok/s\n", done, tot, tot > 0 ? done / tot : 0.0);
                fflush(stderr);
            }
            const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill0).count();
            // checkpoint a fine prompt (prima di generare): il turno dopo riparte da qui se il suo prompt comincia con questo
            if (ck_on && !cancelled() && fed.size() == (size_t)n_prompt) ck_save(n_prompt);
            rs_tok = 0; rs_uniq = 0; rs_k = 0;
            std::fill(rs_seen.begin(), rs_seen.end(), (uint8_t)0);
            rs_on = true;
            const auto t_decode0 = std::chrono::steady_clock::now();

            // ---- Decode log: same format as the prefill progress, so the decode axis (tok/s in output)
            // is visible in Q4_LOG. At most one riga per second on stderr. Q4_DECODE_LOG=0 spegne. ----
            static const bool dec_log = [] { const char* e = getenv("Q4_DECODE_LOG"); return !e || atoi(e) != 0; }();
            auto t_dec_last = t_decode0;
            int i_dec_last = 0;
            auto dec_tick = [&]() {
                if (!dec_log) return;
                const auto now = std::chrono::steady_clock::now();
                const double dt = std::chrono::duration<double>(now - t_dec_last).count();
                if (dt < 1.0) return;
                const double tot = std::chrono::duration<double>(now - t_decode0).count();
                const int done = (int)out.size();
                const double inst = (done - i_dec_last) / dt;
                const double avg = tot > 0 ? done / tot : 0.0;
                const double eta = avg > 0 ? (max_tokens - done) / avg : 0.0;
                fprintf(stderr,
                        "[decode] %d/%d (%.1f%%) inst=%.0f tok/s avg=%.0f tok/s eta=%.0fs\n",
                        done, max_tokens, max_tokens > 0 ? 100.0 * done / max_tokens : 0.0,
                        inst, avg, eta);
                fflush(stderr);
                t_dec_last = now;
                i_dec_last = done;
            };

            // ---- Streaming: emit only the bytes of the single newly-accepted token.
            // Byte-level BPE: each token maps to whole bytes, but a multibyte UTF-8 character can be
            // split across tokens: the incomplete tail is held back (pending) and sent with the next
            // token. O(1) per token (no re-decode of the whole sequence). ----
            std::string pending;
            auto send_delta = [&](const std::string& s) {
                std::string d; json_escape(s, d);
                printf("{\"delta\":\"%s\",\"tokens\":1}\n", d.c_str());
                fflush(stdout);
            };
            auto emit_delta = [&](int tok) {
                if (!stream || !has_vocab) return;
                const std::vector<int> one(1, tok);
                pending += Vocab::decode(voc, one, false);
                const size_t n = utf8_ok_len(pending);
                if (n == 0) return;
                send_delta(pending.substr(0, n));
                pending.erase(0, n);
            };

            if (spec) {
                // ---- MTP-1 speculative decode (greedy). Invariant: pos_ == mtp_pos_ == accepted length,
                // both KV caches hold K/V for the accepted tokens at matching positions. ----
                while ((int)out.size() < max_tokens && lg && !cancelled()) {
                    const int t0 = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
                    if (eos >= 0 && t0 == eos) { finish = "eos"; break; }
                    // draft the next token from t0 using the current trunk residual
                    const float* dl = fw.mtp_draft(t0);
                    const int t1 = (int)(std::max_element(dl, dl + h.n_vocab) - dl);
                    // verify position of t0 with the trunk
                    lg = fw.step(t0); fed.push_back(t0);
                    out.push_back(t0);
                    emit_delta(t0);
                    if ((int)out.size() >= max_tokens) break;
                    const int t0v = (int)(std::max_element(lg, lg + h.n_vocab) - lg);
                    if (t0v == t1) {
                        // accept the draft token too, then feed t1 to BOTH to restore the invariant
                        if (eos >= 0 && t1 == eos) { finish = "eos"; out.push_back(t1); emit_delta(t1); break; }
                        out.push_back(t1);
                        emit_delta(t1);
                        lg = fw.step(t1); fed.push_back(t1);
                        fw.mtp_warm(t1);  // warm draft KV with accepted t1 (no logits)
                    }
                    dec_tick();   // one log riga per second (accepted tokens, not draft attempts)
                }
            } else {
                // ---- Plain single-token decode ----
                // Il prefill sopra ha gia' passato tutto il prompt al motore: qui si genera soltanto.
                // (La versione precedente rifaceva step() da seq[0], cioe' alimentava il prompt due volte.)
                for (int gen = 0; gen < max_tokens && lg && !cancelled(); ++gen) {
                    const int chosen = sample_token(lg, h.n_vocab, temperature, sp, out, mt);
                    if (eos >= 0 && chosen == eos) { finish = "eos"; break; }
                    out.push_back(chosen);
                    emit_delta(chosen);
                    if (loop_det.push(chosen)) {
                        finish = "loop";
                        fprintf(stderr, "[loop] loop di ripetizione rilevato a %d token (n-gram=%d, soglia=%d): interrompo\n",
                                (int)out.size(), loop_det.ngram, loop_det.threshold);
                        fflush(stderr);
                        break;
                    }
                    if (gen + 1 < max_tokens) { lg = fw.step(chosen); fed.push_back(chosen); }
                    dec_tick();
                }
            }
            if (finish == "max_tokens" && cancelled()) finish = "cancelled";
            rs_on = false;
            const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0).count();
            // Campi del routing MoE per il server (assenti se il motore non chiama on_route: es. modello non MoE).
            char ex[200] = "";
            if (rs_k > 0 && NL > 0)
                snprintf(ex, sizeof(ex), ",\"experts_k\":%d,\"layers\":%d,\"experts_total\":%d,\"experts_uniq\":%.1f,\"experts_tokens\":%lld",
                         rs_k, NL, NE, (double)rs_uniq / (double)NL, rs_tok);
            // Rieme il decode: token generated, seconds, tok/s in output (same format as [prefill] done).
            if (dec_log) {
                const double tot = decode_ms / 1000.0;
                fprintf(stderr, "[decode] done %d tok in %.2fs = %.0f tok/s\n",
                        (int)out.size(), tot, tot > 0 ? (double)(int)out.size() / tot : 0.0);
                fflush(stderr);
            }
            if (stream && has_vocab) {
                // Deltas already flushed per token; send any held-back bytes, then close with the usage line.
                if (!pending.empty()) send_delta(pending);
                printf("{\"done\":true,\"finish_reason\":\"%s\",\"tokens\":%d,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"prompt_tokens\":%d,\"cached_tokens\":%d%s}\n",
                       finish.c_str(), (int)out.size(), prefill_ms, decode_ms, n_prompt, (int)reuse, ex);
            } else {
                std::string esc;
                if (has_vocab) {
                    std::string text = Vocab::decode(voc, out, false);
                    json_escape(text, esc);
                    printf("{\"text\":\"%s\",\"tokens\":%d,\"finish_reason\":\"%s\",\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"prompt_tokens\":%d,\"cached_tokens\":%d%s}\n", esc.c_str(), (int)out.size(), finish.c_str(), prefill_ms, decode_ms, n_prompt, (int)reuse, ex);
                } else {
                    std::string ids_s;
                    for (size_t k = 0; k < out.size(); ++k) { if (k) ids_s += ","; ids_s += std::to_string(out[k]); }
                    printf("{\"ids\":[%s],\"tokens\":%d,\"finish_reason\":\"%s\",\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"prompt_tokens\":%d,\"cached_tokens\":%d%s}\n", ids_s.c_str(), (int)out.size(), finish.c_str(), prefill_ms, decode_ms, n_prompt, (int)reuse, ex);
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
            // --- expert promotion: rebalance after every promote_every tokens ---
            if (promote_every > 0 && gpu_full && routed_tokens >= (long long)promote_every) {
                fprintf(stderr, "[promote] statistiche raccolte su %lld token\n", routed_tokens);
                routed_tokens = 0;
                // Build ExpertList: the TOP-N most-used experts per layer, where N is the number
                // that actually fits the VRAM budget. Marking "count > 0" instead marks EVERY
                // expert ever touched: after a few thousand tokens that is all 256 (used.q4exp
                // measured 10210/10240 bits), so the rebalance gets no signal and the greedy-by-id
                // fill can put COLD experts in VRAM and hot ones in host pinned = pure PCIe cost.
                const Engine::EngineStats st = fw.stats();
                const double tot_exp = st.expert_vram_gb + st.expert_pinned_gb;
                double frac = tot_exp > 0.0 ? st.expert_vram_gb / tot_exp : 0.5;
                if (frac < 0.0) frac = 0.0;
                if (frac > 1.0) frac = 1.0;
                int n_keep_vram = (int)((double)NE * frac);
                if (n_keep_vram < 1) n_keep_vram = 1;
                if (n_keep_vram > NE) n_keep_vram = NE;

                // Keep per layer:
                //   cap = esperti marcati nella lista iniziale (tetto assoluto, mai superato)
                //   hot = esperti con count>0 nell'ultimo window (il set realmente caldo)
                //   shrink=1: keep = min(cap, hot)  -> se sono sempre gli stessi 8, tieni 8
                //   shrink=0: keep = min(cap, max(hot, n_keep_vram))  -> legacy, ma cappato dalla lista
                ExpertList elist;
                elist.n_layer = NL;
                elist.n_expert = NE;
                elist.used.assign((size_t)NL, std::vector<uint8_t>((size_t)NE, 0));
                int tot_keep = 0;
                for (int il = 0; il < NL; ++il) {
                    std::vector<int> order((size_t)NE);
                    for (int e = 0; e < NE; ++e) order[(size_t)e] = e;
                    const std::vector<int>& cnt = exp_counts[(size_t)il];
                    std::sort(order.begin(), order.end(), [&](int a, int b) {
                        if (cnt[a] != cnt[b]) return cnt[a] > cnt[b];
                        return a < b;
                    });
                    int hot = 0;
                    for (int e = 0; e < NE; ++e) if (cnt[e] > 0) ++hot;
                    const int cap = list_cap[(size_t)il];
                    int keep = promote_shrink
                        ? std::min(cap, std::max(hot, 1))
                        : std::min(cap, std::max(hot, n_keep_vram));
                    if (keep < 1) keep = 1;
                    if (keep > NE) keep = NE;
                    tot_keep += keep;
                    for (int j = 0; j < keep; ++j) elist.used[il][(size_t)order[(size_t)j]] = 1;
                }
                fprintf(stderr, "[promote] keep %d/%d experts (shrink=%d, VRAM frac=%.2f)\n", tot_keep, NL * NE, promote_shrink, frac);
                // Write updated used.q4exp
                if (!expert_list_save(promote_path, elist))
                    fprintf(stderr, "[promote] WARN: cannot write %s\n", promote_path.c_str());
                
                // Adaptive runtime: log PCIe scheduler stats before rebalance
                if (adaptive_enabled && adaptive_rt && adaptive_cfg.pcie_adaptive) {
                    auto now = std::chrono::steady_clock::now();
                    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
                    auto stats = adaptive_rt->pcie().stats((uint64_t)ms);
                    fprintf(stderr, "[adaptive] PCIe stats before rebalance: h2d=%.1f MB, d2h=%.1f MB, rejected_h2d=%llu, rejected_d2h=%llu\n",
                            stats.h2d_bytes / 1e6, stats.d2h_bytes / 1e6,
                            (unsigned long long)stats.rejected_h2d, (unsigned long long)stats.rejected_d2h);
                }
                
                // Rebalance: move most-used to VRAM, least-used to host pinned
                fw.rebalance_experts(elist, exp_counts);
                // Decay counts: halve to allow adaptation to new patterns
                for (int il = 0; il < NL; ++il)
                    for (int e = 0; e < NE; ++e)
                        exp_counts[(size_t)il][(size_t)e] /= 2;
                fprintf(stderr, "[promote] rebalanced experts (VRAM/RAM)\n");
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
