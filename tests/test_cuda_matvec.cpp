// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_cuda_matvec: confronta matvec_gpu (kernel CUDA) vs matvec (CPU) su tensor real GGUF.
//   uso: test_cuda_matvec <shard1.gguf>
// For each quant dtype present, pick a tensor, run both, compare max abs error.
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/gguf.h"
#include "../src/ops.h"
#include "../src/ops_cuda.h"

using namespace q4;

static float frand() { return (float)rand() / (float)RAND_MAX - 0.5f; }

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <shard1.gguf>\n", argv[0]); return 2; }
    try {
        GGUFFile g(argv[1]);
        // pick one tensor per dtype
        std::vector<const TensorInfo*> pick;
        const char* want[] = {"F32", "F16", "BF16", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS"};
        for (const char* tn : want) {
            for (const TensorInfo& t : g.tensors()) {
                if (std::string(dtype_name(t.type)) == tn) { pick.push_back(&t); break; }
            }
        }
        int fails = 0;
        for (const TensorInfo* t : pick) {
            const int64_t K = t->ne[0];
            const int64_t total = t->nelems() / K;
            const int64_t nrows = total < 8 ? total : 8;
            std::vector<float> x((size_t)K);
            for (int64_t i = 0; i < K; ++i) x[i] = frand();
            std::vector<float> yc((size_t)nrows), yg((size_t)nrows);
            matvec(*t, 0, nrows, x.data(), yc.data());
            matvec_gpu(*t, 0, nrows, x.data(), yg.data());
            double maxe = 0, denom = 0;
            for (int64_t r = 0; r < nrows; ++r) {
                maxe = std::max(maxe, (double)std::fabs(yc[r] - yg[r]));
                denom = std::max(denom, (double)std::fabs(yc[r]));
            }
            bool ok = maxe <= 1e-2 * (denom + 1e-6) + 1e-3;
            printf("  %-8s K=%lld rows=%lld  max_abs_err=%.3e  %s\n",
                   dtype_name(t->type), (long long)K, (long long)nrows, maxe, ok ? "OK" : "FAIL");
            if (!ok) ++fails;
        }
        printf("RESULT: %d fails\n", fails);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
}
