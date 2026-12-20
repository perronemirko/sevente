// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_qsa_prefill: parity gate del path QSA sparse prefill PER-TOKEN
// (plans/qsa-prefill-per-token-plan.md, F4). Confronta, sullo stesso mini-modello qwen4:
//   A) prefill batched denso (Q4_QSA=0, percorso di riferimento: attention causale full)
//   B) prefill batched con Q4_QSA=1 + Q4_QSA_FORCE=1 (forza il path sparse per-token a
//      qualsiasi contesto: il mini-modello ha ctx < kSelMax, senza force non si attiverebbe)
//   C) loop step() per-token (decode denso, oracle interno)
// Gate: B deve stare vicino ad A (la selection QSA e' APPROSSIMATA: non si aspetta
// bit-identity, ma una divergenza grossa = selection rotta = il loop di 55ae4fc).
// Uso: test_qsa_prefill <cartella mini> [chunk]
// Build CUDA: link q4gpu (Q4_GPU_FULL). Emulatore: vedi tests/emu_build.sh pattern.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../src/qwen/4/forward_cpu.h"
#include "../src/qwen/4/forward_cuda.h"

using namespace q4;

static std::vector<float> grab_last_logits(GpuForward& fw, const std::vector<int>& tok, int chunk, int V) {
    fw.reset();
    const float* lg = fw.prefill(tok.data(), (int)tok.size(), true, chunk);
    if (!lg) return {};
    return std::vector<float>(lg, lg + V);
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <cartella mini> [chunk]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int chunk = argc >= 3 ? atoi(argv[2]) : 4096;
    try {
        GGUFFile g(dir + "/mini.gguf");
        Model m = Model::load(g);
        const Hparams& h = m.hp;
        if (h.idx_head_size <= 0 || h.idx_kpool <= 0) {
            printf("modello senza indexer: SALTATO\n");
            return 0;
        }
        std::ifstream f(dir + "/ref.bin", std::ios::binary);
        if (!f) { fprintf(stderr, "manca %s/ref.bin\n", dir.c_str()); return 2; }
        int32_t T, V, NL, K;
        f.read((char*)&T, 4); f.read((char*)&V, 4); f.read((char*)&NL, 4); f.read((char*)&K, 4);
        std::vector<int> tok(T);
        f.read((char*)tok.data(), 4 * T);

        // A) dense batched (QSA off)
        setenv("Q4_QSA", "0", 1);
        GpuForward fwD(m, 64, -1.0);
        const std::vector<float> a = grab_last_logits(fwD, tok, chunk, V);

        // C) oracle: loop step() per-token (QSA off: dense)
        CpuForward cf(m, 64);
        const float* lc = nullptr;
        for (int i = 0; i < T; ++i) lc = cf.step(tok[i]);
        std::vector<float> c(lc, lc + V);

        // B) sparse per-token (QSA on + force: il path sparse si attiva a qualsiasi ctx)
        setenv("Q4_QSA", "1", 1);
        setenv("Q4_QSA_FORCE", "1", 1);
        GpuForward fwS(m, 64, -1.0);
        const std::vector<float> b = grab_last_logits(fwS, tok, chunk, V);
        unsetenv("Q4_QSA");
        unsetenv("Q4_QSA_FORCE");

        if (a.empty() || b.empty() || c.empty()) { fprintf(stderr, "ERRORE: logits missing\n"); return 1; }
        double wAD = 0, sAD = 1e-9, wDC = 0, sDC = 1e-9;
        for (int v = 0; v < V; ++v) {
            const double dAD = std::fabs((double)a[v] - (double)b[v]);
            const double dDC = std::fabs((double)a[v] - (double)c[v]);
            if (dAD > wAD) wAD = dAD;
            if (dDC > wDC) wDC = dDC;
            const double s = std::fabs((double)a[v]);
            if (s > sAD) sAD = s;
            if (s > sDC) sDC = s;
        }
        printf("sparse-per-token vs dense batched: max|diff|=%.3g relative=%.3g\n", wAD, wAD / sAD);
        printf("dense batched vs oracle CPU:       max|diff|=%.3g relative=%.3g\n", wDC, wDC / sDC);

        // Gate 1 (bloccante): il percorso denso batched deve restare fedele all'oracle.
        // Gate 2 (bloccante): lo sparse per-token NON deve divergere dal dense piu' di quanto
        // la selection approssimata giustifica. Soglia volutamente larga (1e-2 relativa):
        // sotto, la selection e' corrotta (il loop di 55ae4fc divergeva di ordini di grandezza).
        const bool ok = (wDC / sDC < 1e-3) && (wAD / sAD < 1e-2);
        printf("%s\n", ok ? "OK" : "ERRORE");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
}