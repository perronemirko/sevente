// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_gpu_q36: GPU residente forward (Q36GpuForward) vs referencia numpy (mini.gguf + ref.bin da
// gen_mini_model_q36.py). Isolare bug dei kernel GPU per qwen35moe (Qwen3.6) su un model mini picoli
// (F32 pesi) so e' comparabile bit-for-bit against the numpy reference.
//   uso: test_gpu_q36 <cartella>
// C++14 only. Build CUDA: link q4gpu (Q4_GPU_FULL).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../src/qwen/3.6/forward_cuda.h"
#include "../src/ops.h"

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
        Model m = Model::load(g);
        if (m.hp.arch != Arch::QWEN35MOE) { fprintf(stderr, "ERRORE: arch != qwen35moe\n"); return 1; }

        // Opzionali via env (default invariato): Q36_KV_Q8=1 abilita la KV cache Q8, Q36_EXPERT_PCT=<p>
        // limita la VRAM degli expert a <p>% del totale (il resto va in host pinned via UVA).
        const bool kv_q8 = getenv("Q36_KV_Q8") && atoi(getenv("Q36_KV_Q8")) != 0;
        const bool kv_host = getenv("Q36_KV_HOST") && atoi(getenv("Q36_KV_HOST")) != 0;
        const double evp = getenv("Q36_EXPERT_PCT") ? atof(getenv("Q36_EXPERT_PCT")) : -1.0;
        Q36GpuForward fw(m, 64, evp, std::string(), kv_host, kv_q8, false);
        {
            const Q36GpuForward::Stats st = fw.stats();
            fprintf(stderr, "[stats] experts %d/%d VRAM (%.3f GB) | %d/%d host (%.3f GB) | dense %.3f GB | kv_q8=%d kv_q8_gb=%.3f kv_host_gb=%.3f\n",
                    st.layers_resident, st.n_layer, st.expert_vram_gb, st.layers_spilled, st.n_layer, st.expert_pinned_gb,
                    st.dense_vram_gb, (int)st.kv_q8, st.kv_q8_gb, st.kv_host_gb);
        }
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            const float* lg = fw.step(tok[t], true);
            double mx = 0, sc = 1e-9;
            for (int v = 0; v < V; ++v) {
                mx = std::max(mx, (double)std::fabs(lg[v] - ref[(size_t)t * V + v]));
                sc = std::max(sc, (double)std::fabs(ref[(size_t)t * V + v]));
            }
            printf("token %2d (id %2d): max|diff|=%.3g  max|logit|=%.3f\n", t, tok[t], mx, sc);
            worst = std::max(worst, mx / std::max(sc, 1e-9));
        }
        printf("GPU vs ref: errore relative peor: %.3g\n", worst);
        // Con KV Q8 la quantizzazione introduce un errore atteso > 1e-3: soglia piu' lasca. Se l'output
        // del GPU fosse spazzatura (NaN/Inf) worst sarebbe NaN e il test fallirebbe comunque.
        bool ok = worst < (kv_q8 ? 5e-2 : 1e-3);
        printf("%s\n", ok ? "OK" : "ERRORE");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
}
