// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_launch.h - namespace gdet: host launch helpers (Dev, pick_nl, mv_block...).
#pragma once
#include <cstdint>
#include <cstdlib>
namespace q4 {
namespace gdet {
struct Dev {
    uint8_t* p = nullptr;
    int type = 0, K = 0;
    int64_t rows = 0, rb = 0;
};

inline unsigned cdiv(int64_t a, int64_t b) { return (unsigned)((a + b - 1) / b); }
// byte di shared per x con padding (4 float ogni 32, piu' margine)
inline size_t xs_bytes(int K) { return (size_t)(K + ((K >> 5) << 2) + 16) * sizeof(float); }
// unita' di lavoro per riga (stessa suddivisione di row_dot) e lane per riga: potenza di 2 <= unita', max 32
inline int work_units(int type, int K) {
    switch (type) {
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: return K / 32;
        case 12: case 13: return (K / 256) * 4;
        case 14: return (K / 256) * 2;
        case 11: case 21: case 23: return (K / 256) * 8;
        default: return K;
    }
}
// Q4_NL_THRESH: con >= soglia unita' per riga si usa il warp intero (comportamento originale); 1<<30 = sempre
inline int nl_thresh() {
    static const int t = [] { const char* e = getenv("Q4_NL_THRESH"); return e ? atoi(e) : 16; }();
    return t;
}
inline int pick_nl(int type, int K) {
    const int u = work_units(type, K);
    if (u >= nl_thresh()) return 32;
    int nl = 32;
    while (nl > 1 && nl > u) nl >>= 1;
    return nl;
}
// Q4_MV_MINBLK: numero minimo di blocchi per una matvec (default 0 = sempre il blocco massimo: i blocchi piccoli
// sono risultati PIU' LENTI, 115 -> 97 tok/s con 256).
// Riduce il blocco (maxblk, maxblk/2, ... fino a 64 thread) finche' la griglia ha almeno MINBLK blocchi.
inline int mv_minblk() {
    static const int t = [] { const char* e = getenv("Q4_MV_MINBLK"); return e ? atoi(e) : 0; }();
    return t;
}
inline int mv_block(int64_t rows, int nl, int maxblk) {
    const int mb = mv_minblk();
    int blk = maxblk;
    if (mb > 0)
        while (blk > 64 && (int64_t)cdiv(rows, (blk / 32) * (32 / nl)) < mb) blk >>= 1;
    return blk;
}
}  // namespace gdet
using gdet::Dev;
using gdet::cdiv;
using gdet::pick_nl;
using gdet::xs_bytes;
using gdet::mv_block;
}  // namespace q4
