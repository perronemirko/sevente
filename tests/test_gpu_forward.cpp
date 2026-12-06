// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_gpu_forward: (1) forward GPU residente vs riferimento numpy (mini.gguf + ref.bin da gen_mini_model.py);
// (2) matvec dei kernel GPU vs matvec CPU su blocchi casuali di tutti gli 8 tipi (cartella di gen_dequant_ref.py).
//   uso: test_gpu_forward <cartella mini> [<cartella dequant>]
// Si compila con nvcc/clang (GPU vera) oppure con l'emulatore CPU (-DQ4_CUDA_EMU, vedi tests/emu_build.sh).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "../src/forward_cuda.h"
#include "../src/ops.h"

using namespace q4;

static std::vector<char> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "manca %s\n", p.c_str()); exit(2); }
    return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

static int test_dtypes(const std::string& dir) {
    const struct { const char* n; DType t; } T[] = {{"Q8_0", DType::Q8_0}, {"Q4_K", DType::Q4_K}, {"Q5_K", DType::Q5_K},
        {"Q6_K", DType::Q6_K}, {"IQ4_NL", DType::IQ4_NL}, {"F16", DType::F16}, {"BF16", DType::BF16}, {"F32", DType::F32}};
    int bad = 0;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& e : T) {
        std::vector<char> raw;
        if (e.t == DType::F32) {
            std::vector<float> v(16 * 128);
            for (auto& x : v) x = nd(rng);
            raw.assign((const char*)v.data(), (const char*)v.data() + v.size() * 4);
        } else {
            raw = slurp(dir + "/" + e.n + ".bin");
        }
        const int64_t be = dtype_block_elems(e.t);
        const int64_t total_elems = (int64_t)(raw.size() / (be > 1 ? dtype_block_bytes(e.t) : dtype_block_bytes(e.t))) * be;
        const std::vector<int64_t> Ks = be > 1 ? std::vector<int64_t>{be * 2, be * 4, be * 16} : std::vector<int64_t>{32, 128, 512};
        for (int64_t K : Ks) {
            TensorInfo w;
            w.name = e.n;
            w.type = e.t;
            w.n_dims = 2;
            w.ne[0] = K;
            w.ne[1] = total_elems / K;
            w.nbytes = (uint64_t)(w.ne[1] * dtype_row_bytes(e.t, K));
            w.data = (const uint8_t*)raw.data();
            std::vector<float> x(w.ne[0]), yc(w.ne[1]), yg(w.ne[1]);
            for (auto& v : x) v = nd(rng);
            matvec(w, 0, w.ne[1], x.data(), yc.data());
            GpuForward::test_matvec(w, 0, w.ne[1], x.data(), yg.data());
            double mx = 0, sc = 1e-9;
            for (int64_t r = 0; r < w.ne[1]; ++r) { mx = std::max(mx, (double)std::fabs(yc[r] - yg[r])); sc = std::max(sc, (double)std::fabs(yc[r])); }
            const bool ok = mx / sc < 1e-4;
            printf("matvec %-7s rows=%3lld K=%4lld  max|diff|/max|y|=%.2e  %s\n", e.n, (long long)w.ne[1], (long long)w.ne[0], mx / sc, ok ? "OK" : "ERRORE");
            bad += !ok;
        }
    }
    return bad;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <cartella mini> [<cartella dequant>]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    int bad = 0;
    try {
        if (argc > 2) bad += test_dtypes(argv[2]);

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
        std::vector<float> base_lg[2];   // logits del percorso base (fuse=0 graph=0), per vr, per confronto esatto
        const int modes[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};   // {Q4_FUSE, Q4_GRAPH}
        for (int mi = 0; mi < 4; ++mi)
        for (int vi = 0; vi < 2; ++vi) {   // 2 passate: esperti in VRAM, poi tutti nell'host mappato (percorso zero-copy)
            const double vr = vi == 0 ? -1.0 : 0.0;
            setenv("Q4_FUSE", modes[mi][0] ? "1" : "0", 1);
            setenv("Q4_GRAPH", modes[mi][1] ? "1" : "0", 1);
            printf("=== Q4_FUSE=%d Q4_GRAPH=%d ===\n", modes[mi][0], modes[mi][1]);
            GpuForward fw(m, 64, vr);
            std::vector<float> all_lg;
            double worst_vs_base = 0;
            const GpuForward::Stats st = fw.stats();
            printf("[expert_vram_gb=%.1f] esperti: %d layer in VRAM (%.4f GB), %d layer host (%.4f GB); pesi densi %.4f GB\n", vr, st.layers_resident,
                   st.expert_vram_gb, st.layers_spilled, st.expert_pinned_gb, st.dense_vram_gb);
            int cur_t = 0, bad_route = 0;
            fw.on_route = [&](int il, const int32_t* ids, const float*, int k) {
                for (int i = 0; i < k; ++i)
                    if (ids[i] != route[((size_t)cur_t * NL + il) * K + i]) { ++bad_route; break; }
            };
            double worst = 0;
            for (int t = 0; t < T; ++t) {
                cur_t = t;
                const float* lg = fw.step(tok[t]);
                double mx = 0, sc = 0;
                for (int v = 0; v < V; ++v) {
                    mx = std::max(mx, (double)std::fabs(lg[v] - ref[(size_t)t * V + v]));
                    sc = std::max(sc, (double)std::fabs(ref[(size_t)t * V + v]));
                }
                printf("token %2d (id %2d): max|diff|=%.3g  max|logit|=%.3f\n", t, tok[t], mx, sc);
                worst = std::max(worst, mx / std::max(sc, 1e-9));
                all_lg.insert(all_lg.end(), lg, lg + V);
            }
            if (mi == 0) base_lg[vi] = all_lg;
            else {
                for (size_t i = 0; i < all_lg.size(); ++i) worst_vs_base = std::max(worst_vs_base, (double)std::fabs(all_lg[i] - base_lg[vi][i]));
                printf("vs percorso base: max|diff| = %.3g %s\n", worst_vs_base, worst_vs_base == 0 ? "(bit-identico)" : "");
                bad += !(worst_vs_base < 1e-5);
            }
            printf("errore relativo peggiore: %.3g   scelte esperti diverse: %d/%d\n", worst, bad_route, T * NL);
                bad += !(worst < 1e-3 && bad_route == 0);
            if (vr == 0.0) bad += !(st.layers_spilled == NL);
        }
        unsetenv("Q4_FUSE");
        unsetenv("Q4_GRAPH");
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
    printf("%s\n", bad ? "ERRORE" : "OK");
    return bad ? 1 : 0;
}
