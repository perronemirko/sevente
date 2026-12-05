// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// tensor_peek: dequantizza una riga di un tensore e ne stampa statistiche (controllo di sanita' sul file reale).
//   uso: tensor_peek <primo-shard.gguf> <nome-tensore> [riga=0] [riga2 ...]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/dequant.h"
using namespace q4;

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "uso: %s <shard1.gguf> <tensore> [righe...]\n", argv[0]); return 2; }
    try {
        GGUFFile f(argv[1]);
        const TensorInfo* t = f.find(argv[2]);
        if (!t) { fprintf(stderr, "tensore non trovato: %s\n", argv[2]); return 1; }
        printf("%s  tipo=%s  ne=[%lld,%lld,%lld,%lld]  %.2f MB\n", t->name.c_str(), dtype_name(t->type), (long long)t->ne[0],
               (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], t->nbytes / 1e6);
        std::vector<float> v(t->ne[0]);
        for (int a = 3; a < argc || a == 3; ++a) {
            const long long row = a < argc ? atoll(argv[a]) : 0;
            dequant_tensor_row(*t, row, v.data());
            double s = 0, s2 = 0, mx = 0;
            int bad = 0;
            for (float x : v) { if (!std::isfinite(x)) ++bad; s += x; s2 += (double)x * x; mx = std::max(mx, (double)std::fabs(x)); }
            printf("riga %lld: media=%.5f  rms=%.5f  max|x|=%.4f  non-finiti=%d  primi:", row, s / v.size(), std::sqrt(s2 / v.size()), mx, bad);
            for (int i = 0; i < 6 && i < (int)v.size(); ++i) printf(" %.4f", v[i]);
            printf("\n");
        }
    } catch (const std::exception& e) { fprintf(stderr, "ERRORE: %s\n", e.what()); return 1; }
}
