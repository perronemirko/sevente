// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// loop_detect.h - ferma la generazione quando la coda e' lo stesso blocco
// ripetuto di seguito almeno `threshold` volte.
#pragma once
#include <cstddef>
#include <vector>

namespace q4 {

struct LoopDetector {
    int ngram = 8;          // tenuto per compatibilita' (compare nel log), non usato
    int threshold = 3;      // copie consecutive del blocco
    int min_span = 96;      // lunghezza minima (token) della zona ripetuta
    int max_period = 512;   // lunghezza massima del blocco
    bool enabled = true;

    void configure(int ng, int th, bool en) {
        ngram = ng > 0 ? ng : 8;
        threshold = th > 1 ? th : 3;
        enabled = en;
        reset();
    }
    void reset() { hist.clear(); run.assign((size_t)max_period + 1, 0); }

    bool push(int tok) {
        if (!enabled) return false;
        if (run.empty()) reset();
        const int n = (int)hist.size();
        bool loop = false;
        for (int p = 1; p <= max_period && p <= n; ++p) {
            // run[p] = token consecutivi uguali a quello p posizioni prima
            run[p] = hist[n - p] == tok ? run[p] + 1 : 0;
            // if (run[p] >= threshold && run[p] + p >= min_span) loop = true;
            if (run[p] >= (threshold - 1) * p && run[p] + p >= min_span) loop = true;

        }
        hist.push_back(tok);
        return loop;
    }

private:
    std::vector<int> hist;  // token generati
    std::vector<int> run;
};

}  // namespace q4