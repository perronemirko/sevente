// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_q36_prefill: cross-check the BATCHED prefill of Q36GpuForward against the per-token
// step() loop. Both must produce the SAME logits for the last token and leave the same
// internal state (verified by continuing generation one token further with step()).
// Uso: test_q36_prefill <cartella-mini-gguf> [chunk]
//   chunk > 0 => Q4_PREFILL_CHUNK=chunk (force multi-chunk to test the chunk boundaries).
// C++14 only. Build CUDA: link q4gpu (Q4_GPU_FULL).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../src/qwen/3.6/forward_cuda.h"

using namespace q4;

static std::vector<float> grab_last_logits(Q36GpuForward& fw, const std::vector<int32_t>& tok, bool batched,
                                           int chunk, int V) {
    fw.reset();
    const int n = (int)tok.size();
    if (batched) {
        const float* lg = fw.prefill(tok.data(), n, true, chunk);
        if (!lg) return {};
        return std::vector<float>(lg, lg + V);
    }
    const float* lg = nullptr;
    for (int i = 0; i < n; ++i) lg = fw.step(tok[i], true);
    if (!lg) return {};
    return std::vector<float>(lg, lg + V);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <cartella> [chunk]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int chunk = argc >= 3 ? atoi(argv[2]) : 0;
    try {
        GGUFFile g(dir + "/mini.gguf");
        Model m = Model::load(g);
        if (m.hp.arch != Arch::QWEN35MOE) { fprintf(stderr, "ERRORE: arch != qwen35moe\n"); return 1; }

        // tokens from the reference file (same sequence the numpy ref used)
        std::ifstream f(dir + "/ref.bin", std::ios::binary);
        if (!f) { fprintf(stderr, "manca %s/ref.bin\n", dir.c_str()); return 2; }
        int32_t T, V, NL, K;
        f.read((char*)&T, 4); f.read((char*)&V, 4); f.read((char*)&NL, 4); f.read((char*)&K, 4);
        std::vector<int32_t> tok(T);
        f.read((char*)tok.data(), 4 * T);

        // Opzionali via env (default invariato): Q36_KV_Q8=1 abilita la KV cache Q8 (batched e per-token
        // devono combaciare), Q36_EXPERT_PCT=<p> limita la VRAM expert (il resto in host pinned).
        const bool kv_q8 = getenv("Q36_KV_Q8") && atoi(getenv("Q36_KV_Q8")) != 0;
        const bool kv_host = getenv("Q36_KV_HOST") && atoi(getenv("Q36_KV_HOST")) != 0;
        const double evp = getenv("Q36_EXPERT_PCT") ? atof(getenv("Q36_EXPERT_PCT")) : -1.0;
        Q36GpuForward fwA(m, 64, evp, std::string(), kv_host, kv_q8, false), fwB(m, 64, evp, std::string(), kv_host, kv_q8, false);

        const std::vector<float> a = grab_last_logits(fwA, tok, false, 0, V);
        const std::vector<float> b = grab_last_logits(fwB, tok, true, chunk, V);
        if (a.size() != b.size() || a.empty()) { fprintf(stderr, "ERRORE: logits missing\n"); return 1; }

        double worst = 0.0, scale = 1e-9;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = std::fabs((double)a[i] - (double)b[i]);
            if (d > worst) worst = d;
            const double s = std::fabs((double)a[i]);
            if (s > scale) scale = s;
        }
        printf("last-token logits: max|diff|=%.3g  max|logit|=%.3f  relative=%.3g\n",
               worst, scale, worst / scale);

        // state equivalence: continue one token further with step() on BOTH forwards
        const int32_t extra = tok[T - 1];
        const float* la = fwA.step(extra, true);
        const float* lb = fwB.step(extra, true);
        double worst2 = 0.0, scale2 = 1e-9;
        if (la && lb) {
            for (int i = 0; i < V; ++i) {
                const double d = std::fabs((double)la[i] - (double)lb[i]);
                if (d > worst2) worst2 = d;
                if (std::fabs((double)la[i]) > scale2) scale2 = std::fabs((double)la[i]);
            }
        }
        printf("state after +1 token: max|diff|=%.3g  relative=%.3g\n", worst2, worst2 / scale2);

        bool ok = (worst / scale < 1e-3) && (worst2 / scale2 < 1e-3);
        printf("%s\n", ok ? "OK" : "ERRORE");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
}
