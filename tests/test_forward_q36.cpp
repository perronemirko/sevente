// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_forward_q36: carica mini.gguf (generato da gen_mini_model_q36.py, arch qwen35moe), esegue Q36Forward
// sui token di ref.bin e confronta logits + routing dei esperti con el reference numpy.
//   uso: test_forward_q36 <cartella con mini.gguf e ref.bin>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../src/qwen/3.6/forward_cpu.h"

using namespace q4;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <cartella>\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    try {
        std::ifstream f(dir + "/ref.bin", std::ios::binary);
        if (!f) { fprintf(stderr, "manca %s/ref.bin\n", dir.c_str()); return 2; }
        int32_t T, V, NL, K;
        f.read((char*)&T, 4); f.read((char*)&V, 4); f.read((char*)&NL, 4); f.read((char*)&K, 4);
        std::vector<int32_t> tok(T), route((size_t)T * NL * K);
        std::vector<float> ref((size_t)T * V);
        f.read((char*)tok.data(), 4 * T);
        f.read((char*)ref.data(), 4 * ref.size());
        f.read((char*)route.data(), 4 * route.size());

        GGUFFile g(dir + "/mini.gguf");
        std::vector<std::string> warn;
        Model m = Model::load(g, &warn);
        for (auto& w : warn) printf("ATTENZIONE: %s\n", w.c_str());
        if (m.hp.arch != Arch::QWEN35MOE) { fprintf(stderr, "ERRORE: arch != qwen35moe\n"); return 1; }
        Q36Forward fw(m, 64);

        int cur_t = 0, bad_route = 0;
        fw.on_route = [&](int il, const int32_t* ids, const float*, int k) {
            for (int i = 0; i < k; ++i)
                if (ids[i] != route[((size_t)cur_t * NL + il) * K + i]) { ++bad_route; break; }
        };
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            cur_t = t;
            const float* lg = fw.step(tok[t]);
            double mx = 0, scale = 0;
            for (int v = 0; v < V; ++v) {
                mx = std::max(mx, (double)std::fabs(lg[v] - ref[(size_t)t * V + v]));
                scale = std::max(scale, (double)std::fabs(ref[(size_t)t * V + v]));
            }
            printf("token %2d (id %2d): max|diff|=%.3g  max|logit|=%.3f\n", t, tok[t], mx, scale);
            worst = std::max(worst, mx / std::max(scale, 1e-9));
        }
        printf("errore relativo peggiore: %.3g   choices experts diverse: %d/%d\n", worst, bad_route, T * NL);
        bool ok = worst < 1e-3 && bad_route == 0;

        // --- KV quantizzato Q8 (CPU path): compare against the numpy reference (looser tolerance).
        {
            Q36Forward fwq(m, 64, true);   // kv_q8 = true
            int cur_t2 = 0, bad_route2 = 0;
            fwq.on_route = [&](int il, const int32_t* ids, const float*, int k) {
                for (int i = 0; i < k; ++i)
                    if (ids[i] != route[((size_t)cur_t2 * NL + il) * K + i]) { ++bad_route2; break; }
            };
            double worst2 = 0;
            for (int t = 0; t < T; ++t) {
                cur_t2 = t;
                const float* lg = fwq.step(tok[t]);
                double mx = 0, scale = 0;
                for (int v = 0; v < V; ++v) {
                    mx = std::max(mx, (double)std::fabs(lg[v] - ref[(size_t)t * V + v]));
                    scale = std::max(scale, (double)std::fabs(ref[(size_t)t * V + v]));
                }
                worst2 = std::max(worst2, mx / std::max(scale, 1e-9));
            }
            printf("kv-q8 (cpu) vs ref: error relative peor: %.3g   choices experts diverse: %d/%d\n", worst2, bad_route2, T * NL);
            ok = ok && (worst2 < 5e-2 && bad_route2 == 0);
        }

        printf("%s\n", ok ? "OK" : "ERRORE");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
}
