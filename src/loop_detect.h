// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// loop_detect.h - rilevatore di loop di ripetizione nel token stream generato.
//
// Un "accumulatore" (LoopDetector) conta quante volte l'n-gram finale (gli ultimi
// `ngram` token generati) e' gia' comparso nella generazione corrente. Se lo stesso
// n-gram supera `threshold` volte, la generazione e' un loop (il modello ripete lo
// stesso ragionamento in tondo, es. "Let me read X... Actually I already read X...")
// e il chiamante puo' interromperla con finish_reason "loop".
//
// Header-only, C++14, nessuna dipendenza oltre a <cstdint>/<unordered_map>/<vector>.
// Usato dal daemon q4_serve (loop di decode). La detection e' per-token e O(1) ammortizzato.
#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace q4 {

struct LoopDetector {
    int ngram = 8;        // lunghezza n-gram (token): piu' e' alto, meno falsi positivi
    int threshold = 3;    // volte che lo stesso n-gram deve comparire per dichiarare un loop
    bool enabled = true;

    void configure(int ng, int th, bool en) {
        ngram = ng > 0 ? ng : 8;
        threshold = th > 1 ? th : 3;
        enabled = en;
        reset();
    }
    void reset() { seen.clear(); hist.clear(); }

    // Chiama per ogni token generato (dopo l'append in out). Ritorna true se rileva un loop.
    bool push(int tok) {
        if (!enabled || ngram <= 0) return false;
        hist.push_back(tok);
        if ((int)hist.size() > ngram) hist.erase(hist.begin());   // tieni solo gli ultimi ngram
        if ((int)hist.size() < ngram) return false;
        uint64_t h = 1469598103934665603ULL;                      // FNV-1a 64
        for (int t : hist) { h ^= (uint64_t)(uint32_t)t; h *= 1099511628211ULL; }
        return ++seen[h] >= threshold;
    }

private:
    std::unordered_map<uint64_t, int> seen;   // hash n-gram -> volte visto
    std::vector<int> hist;                    // ultimi ngram token
};

}  // namespace q4