// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_row_dot_q36: confronta la GPU matvec di qwen3.6 (k_matvec -> row_dot, namespace gk) vs
//   la CPU matvec (ops.cpp), su TENSORI REAL del GGUF, at real K (2048). This is the ONLY
//   path qwen3.6 GPU uses (row_dot), NOT the deq_elem path tested by test_cuda_matvec.
//   uso: test_row_dot_q36 <model.gguf>
#include "gguf.h"
#include "ops.h"
#include "cuda_rt.h"
#include "forward_cuda_launch.h"
#include "forward_cuda_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace q4;

static float frand() { return (float)rand() / (float)RAND_MAX - 0.5f; }

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <model.gguf>\n", argv[0]); return 2; }
    try {
        GGUFFile g(argv[1]);

        // pick one tensor per quant dtype actually present (the ones qwen3.6 uses)
        const int want[] = {8, 11, 12, 14, 20, 21};  // Q8_0 Q3_K Q4_K Q6_K IQ4_NL IQ3_S
        std::vector<const TensorInfo*> pick;
        for (int tn : want) {
            for (const TensorInfo& t : g.tensors()) {
                if ((int)t.type == tn) { pick.push_back(&t); break; }
            }
        }

        int fails = 0;
        for (const TensorInfo* t : pick) {
            const int64_t K = t->ne[0];
            const int64_t total = t->nelems() / K;
            const int64_t nrows = total < 16 ? total : 16;
            std::vector<float> x((size_t)K);
            for (int64_t i = 0; i < K; ++i) x[i] = frand();
            std::vector<float> yc((size_t)nrows), yg((size_t)nrows);

            // CPU ground truth
            matvec(*t, 0, nrows, x.data(), yc.data());

            // GPU path: upload weights + x, launch k_matvec (same as q4_serve_q36 mv())
            const int type = (int)t->type;
            const int64_t rb = dtype_row_bytes(t->type, K);
            const int nl = pick_nl(type, (int)K);
            const int blk = mv_block(nrows, nl, kMvBlock);
            const int rpb = (blk / 32) * (32 / nl);

            uint8_t* wdev = (uint8_t*)dmalloc(t->nbytes);
            h2d(wdev, t->data, t->nbytes);
            float* xdev = (float*)dmalloc((size_t)K * sizeof(float));
            h2d(xdev, x.data(), (size_t)K * sizeof(float));
            float* ydev = (float*)dmalloc((size_t)nrows * sizeof(float));
            dzero(ydev, (size_t)nrows * sizeof(float));

            Q4_LAUNCH(gk::k_matvec, cdiv(nrows, rpb), blk, xs_bytes((int)K),
                      type, wdev, rb, (int)K, (int)nrows, xdev, ydev, nl);
            dsync();
            d2h(yg.data(), ydev, (size_t)nrows * sizeof(float));

            dfree(wdev); dfree(xdev); dfree(ydev);

            double maxe = 0, denom = 0;
            for (int64_t r = 0; r < nrows; ++r) {
                maxe = std::max(maxe, (double)std::fabs(yc[r] - yg[r]));
                denom = std::max(denom, (double)std::fabs(yc[r]));
            }
            double rel = maxe / (denom + 1e-6);
            bool ok = rel <= 1e-3;
            printf("  dtype=%d K=%lld rows=%lld nl=%d  max_abs=%.3e rel=%.3e  %s\n",
                   type, (long long)K, (long long)nrows, nl, maxe, rel, ok ? "OK" : "FAIL");
            if (!ok) ++fails;
        }
        printf("RESULT: %d fails\n", fails);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
}
