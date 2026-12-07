// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// expert_list.h - lista di "prerendering" dei experts: per layer, i experts che e' realmente used
// (bit per expert). Produza da tools/q4_experts.cpp (calibrazion over prompts), letta da GpuForward
// at startup to promote in VRAM only the experts in the list. C++14 only, header-only.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace q4 {

// used[il] = bitmap di n_expert bits (uint8_t 0/1 per expert).
struct ExpertList {
    int n_layer = 0;
    int n_expert = 0;
    std::vector<std::vector<uint8_t>> used;   // [n_layer][n_expert]
};

// ------------------------------------------------------------------ save / load (binary)
// Format: magic "Q4EXPL" | int32 n_layer | int32 n_expert | per layer ceil(n_expert/8) bytes (bit e = expert e).
static const char kExpertMagic[6] = {'Q', '4', 'E', 'X', 'P', 'L'};

static bool expert_list_save(const std::string& path, const ExpertList& el) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fwrite(kExpertMagic, 1, sizeof(kExpertMagic), f);
    int32_t nl = el.n_layer, ne = el.n_expert;
    fwrite(&nl, sizeof(int32_t), 1, f);
    fwrite(&ne, sizeof(int32_t), 1, f);
    const size_t stride = (size_t)((ne + 7) / 8);
    std::vector<uint8_t> row(stride, 0);
    for (int il = 0; il < nl; ++il) {
        if (stride) {
            memset(row.data(), 0, stride);
            const std::vector<uint8_t>& u = el.used[il];
            for (int e = 0; e < ne; ++e) if (u[e]) row[(size_t)e >> 3] |= (uint8_t)(1u << (e & 7));
            fwrite(row.data(), 1, stride, f);
        }
    }
    fclose(f);
    return true;
}

static bool expert_list_load(const std::string& path, ExpertList& el) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[6];
    if (fread(magic, 1, 6, f) != 6) { fclose(f); return false; }
    if (memcmp(magic, kExpertMagic, 6) != 0) { fclose(f); return false; }
    int32_t nl = 0, ne = 0;
    if (fread(&nl, sizeof(int32_t), 1, f) != 1) { fclose(f); return false; }
    if (fread(&ne, sizeof(int32_t), 1, f) != 1) { fclose(f); return false; }
    if (nl < 0 || ne < 0) { fclose(f); return false; }
    el.n_layer = (int)nl;
    el.n_expert = (int)ne;
    el.used.assign((size_t)nl, std::vector<uint8_t>((size_t)ne, 0));
    const size_t stride = (size_t)((ne + 7) / 8);
    std::vector<uint8_t> row(stride, 0);
    for (int il = 0; il < nl; ++il) {
        if (stride && fread(row.data(), 1, stride, f) != stride) {
            fclose(f);
            el.n_layer = el.n_expert = 0;
            el.used.clear();
            return false;
        }
        for (int e = 0; e < ne; ++e)
            el.used[il][e] = (uint8_t)((row[(size_t)e >> 3] >> (e & 7)) & 1u);
    }
    fclose(f);
    return true;
}

}  // namespace q4
