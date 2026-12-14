// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1 - Copyright (c) 2026 Mirko Perrone - see LICENSE.
// Stage 1 test dei kerneli QSA indexer (k_idx_q, k_idx_pool, k_idx_score).
// The indexer is computed as a SIDE path (raw key + pooled key + score) but the attention stays DENSE
// (selection not wired yet). So the GPU logits MUST equal the CPU forward (always dense), whether or not
// Q4_QSA=1 is set in the environment. This proves the kernels run, the caches are sized right, and nothing
// corrupts the forward. Run it twice: once with Q4_QSA unset, once with Q4_QSA=1 -> both must print OK.
// Build with the emulator: see tests/emu_build.sh pattern (define Q4_CUDA_EMU, include forward_cuda.cu).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "model.h"
#include "qwen/4/forward_cpu.h"
#include "qwen/4/forward_cuda.h"

using namespace q4;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_qsa_indexer <mini-dir>\n"); return 2; }
    const std::string dir = argv[1];
    GGUFFile g(dir + "/mini.gguf");
    Model m = Model::load(g);
    const Hparams& h = m.hp;

    int full = -1;
    for (int il = 0; il < h.n_layer; ++il) if (!h.recr(il)) { full = il; break; }
    if (full < 0) { fprintf(stderr, "no full-attention layer in the mini model\n"); return 2; }
    printf("indexer hparams: idx_n_head=%d idx_head_size=%d idx_top_k=%d idx_kpool=%d\n",
           h.idx_n_head, h.idx_head_size, h.idx_top_k, h.idx_kpool);
    printf("first full-attention layer: %d\n", full);

    const int tok[] = {5, 17, 3, 22, 5, 17, 40, 3, 3, 9, 31, 5, 17, 22, 49, 0};
    const int ntok = (int)(sizeof(tok) / sizeof(tok[0]));
    const int ctx = 64;

    // CPU oracle: always dense.
    std::vector<float> base;
    {
        CpuForward cf(m, ctx);
        for (int i = 0; i < ntok; ++i) {
            const float* lg = cf.step(tok[i]);
            if (i + 1 == ntok) base.assign(lg, lg + h.n_vocab);
        }
    }

    // GPU: Q4_QSA is read from the environment by the constructor.
    std::vector<float> gpu;
    {
        GpuForward fw(m, ctx, 0.0);
        for (int i = 0; i < ntok; ++i) {
            const float* lg = fw.step(tok[i], true);
            if (i + 1 == ntok) gpu.assign(lg, lg + h.n_vocab);
        }
    }

    if (base.size() != gpu.size()) { printf("SIZE MISMATCH: base=%zu gpu=%zu\n", base.size(), gpu.size()); return 1; }
    double worst = 0;
    for (size_t i = 0; i < base.size(); ++i) worst = std::max(worst, (double)std::fabs(base[i] - gpu[i]));
    printf("max|logit diff| (GPU vs CPU dense) = %.3e\n", worst);
    if (worst > 1e-4) { printf("FAIL: the indexer side path corrupted the forward\n"); return 1; }
    printf("OK: indexer kernels run without breaking the dense forward\n");

    // Numerical oracle check: the indexer SCORE must match CPU vs GPU (both computed at the last step).
    // Re-run both forwards to the same position, then dump the score of the first full-attention layer.
    {
        CpuForward cf(m, ctx);
        for (int i = 0; i < ntok; ++i) cf.step(tok[i]);
        std::vector<float> cs(256);
        int cn = 0;
        cf.qsa_get_score(full, cs.data(), &cn);

        GpuForward fw(m, ctx, 0.0);
        for (int i = 0; i < ntok; ++i) fw.step(tok[i], true);
        std::vector<float> gs(256);
        int gn = 0;
        fw.qsa_get_score(full, gs.data(), &gn);

        printf("indexer score length: cpu=%d gpu=%d\n", cn, gn);
        if (gn == 0) { printf("(GPU indexer off: Q4_QSA unset) score check SKIPPED\n"); return 0; }
        if (cn != gn) { printf("FAIL: score length mismatch\n"); return 1; }
        double sw = 0;
        for (int i = 0; i < cn; ++i) {
            const bool ci = std::isinf(cs[i]), gi = std::isinf(gs[i]);
            if (ci != gi) { printf("FAIL: mask mismatch at pool %d\n", i); return 1; }
            if (!ci) sw = std::max(sw, (double)std::fabs(cs[i] - gs[i]));
        }
        printf("max|score diff| (CPU vs GPU) = %.3e\n", sw);
        if (sw > 1e-4) { printf("FAIL: indexer score mismatch\n"); return 1; }
        printf("OK: indexer score matches CPU oracle\n");
    }
    return 0;
}
