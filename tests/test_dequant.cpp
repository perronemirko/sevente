// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// Confronta dequant_row con i risultati di gguf-py. Uso: test_dequant <cartella generata da gen_dequant_ref.py>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/dequant.h"
using namespace q4;

static std::vector<char> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "manca %s\n", p.c_str()); exit(2); }
    return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const struct { const char* n; DType t; } T[] = {{"Q8_0", DType::Q8_0}, {"Q4_K", DType::Q4_K}, {"Q5_K", DType::Q5_K},
        {"Q6_K", DType::Q6_K}, {"IQ4_NL", DType::IQ4_NL}, {"Q2_K", DType::Q2_K}, {"Q3_K", DType::Q3_K},
        {"IQ4_XS", DType::IQ4_XS}, {"Q4_0", DType::Q4_0}, {"Q4_1", DType::Q4_1},
        {"Q5_0", DType::Q5_0}, {"Q5_1", DType::Q5_1}, {"Q8_1", DType::Q8_1}, {"F16", DType::F16}, {"BF16", DType::BF16}};
    int bad = 0;
    for (auto& e : T) {
        auto raw = slurp(std::string(argv[1]) + "/" + e.n + ".bin");
        auto exp = slurp(std::string(argv[1]) + "/" + e.n + ".f32");
        const int64_t n = (int64_t)(exp.size() / 4);
        std::vector<float> got(n);
        dequant_row(e.t, raw.data(), got.data(), n);
        const float* ex = (const float*)exp.data();
        double maxerr = 0, maxabs = 0;
        for (int64_t i = 0; i < n; ++i) { maxerr = std::max(maxerr, (double)std::fabs(got[i] - ex[i])); maxabs = std::max(maxabs, (double)std::fabs(ex[i])); }
        const bool ok = maxerr <= 1e-6 * std::max(1.0, maxabs);
        printf("%-7s n=%6lld  max|err|=%.3g  max|val|=%.3g  %s\n", e.n, (long long)n, maxerr, maxabs, ok ? "OK" : "ERRORE");
        bad += !ok;
    }
    return bad ? 1 : 0;
}
