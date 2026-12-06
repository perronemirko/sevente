// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// tokenizer.h - tokenizer e detokenizer da GGUF (tokenizer.ggml.*).
// Qwen4 = BPE GPT-2 byte-level (Ġ = space, byte-fallback sui 256 byte di single-char tokeni,
// NO <0xNN>). Pre-tokenizer = regex GPT-2 (llama.cpp pre "qwen4" -> fallback DEFAULT/GPT2).
// Special/control tokeni = quelle nome <|...|> (23 in Qwen4). add_bos/eos = false in Qwen4.
// C++14 only.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.h"

namespace q4 {

struct Vocab {
    std::vector<std::string> tokens;          // id -> byte-level string (UTF-8), grei GGUF
    std::vector<uint8_t> is_special;          // id -> 1 si control <|...|>
    std::vector<int> byte_to_token;           // 256 -> id di single-byte token (-1 = absent)
    std::unordered_map<uint64_t, int> pair_rank;  // (left<<32)|right -> rank de merge (lower = first)
    std::unordered_map<uint64_t, int> pair_id;    // (left<<32)|right -> id di merged token
    std::unordered_map<std::string, int> special_map;  // nome <|...|> -> id
    int eos_id = -1, pad_id = -1, unk_id = -1;
    int n_vocab = 0;

    // Build da GGUF. Lancia std::runtime_error si tokenizer.ggml.model != "gpt2" (serve BPE GPT-2).
    static Vocab load(const GGUFFile& f);

    // text -> id. parse_special=true spezzat sui control tokeni <|...|>, rest BPE. add_bos si serve.
    static std::vector<int> encode(const Vocab& v, const std::string& text, bool parse_special = true);

    // id -> text. Skip control tokeni (special=true -> le e nome fra tra < >).
    static std::string decode(const Vocab& v, const std::vector<int>& ids, bool special = false);
};

}  // namespace q4
