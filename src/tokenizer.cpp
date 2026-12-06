// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// tokenizer.cpp - BPE GPT-2 byte-level da GGUF. See tokenizer.h.
// Vocab strings are byte-level (Ġ = space). I convert each token string -> raw bytes via the
// inverse of GPT-2 bytes_to_unicode, then BPE works on raw bytes. C++14 only.
#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <map>

namespace q4 {
namespace {

// ---- GPT-2 bytes_to_unicode: byte -> codepoint. Inverse: codepoint -> byte.
// Build the inverse table cp_to_byte (size 0x200). Identity for printable ranges, else 0x100+.
struct ByteLevel {
    int cp_to_byte[0x200];
    ByteLevel() {
        for (int i = 0; i < 0x200; ++i) cp_to_byte[i] = -1;
        std::vector<int> bs;
        for (int b = 0x21; b <= 0x7E; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(0x100 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) cp_to_byte[cs[i]] = bs[i];
    }
};

// Decode a UTF-8 string (the byte-level token) into raw bytes via cp_to_byte.
// Returns false si a UTF-8 invalid or a codepoint out of the table.
static bool bl_to_bytes(const std::string& s, const int cp_to_byte[0x200], std::string& out) {
    out.clear();
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        unsigned cp;
        int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 0x6) { cp = c & 0x1F; len = 2; }
        else if ((c >> 4) == 0xE) { cp = c & 0x0F; len = 3; }
        else if ((c >> 3) == 0x1E) { cp = c & 0x07; len = 4; }
        else return false;
        if (i + (size_t)len > n) return false;
        for (int k = 1; k < len; ++k) {
            unsigned char cc = (unsigned char)s[i + k];
            if ((cc >> 6) != 0x2) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        i += len;
        if (cp >= 0x200 || cp_to_byte[(int)cp] < 0) return false;
        out.push_back((char)cp_to_byte[(int)cp]);
    }
    return true;
}

// ---- GPT-2 pre-tokenizer (regex GPT-2, byte-level approximation).
static int byte_class(unsigned char c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C) return 0; // WS
    if (c >= '0' && c <= '9') return 1;   // NUM
    if (c >= 0x80) return 2;              // LET (multibyte UTF-8)
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') return 2; // LET
    return 3;                            // OTH
}

static bool is_contraction_at(const std::string& t, size_t i, size_t& len) {
    static const char* suf[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    if (i >= t.size() || t[i] != '\'') return false;
    for (const char* s : suf) {
        size_t L = std::strlen(s);
        if (i + 1 + L <= t.size() && std::memcmp(t.data() + i + 1, s, L) == 0) {
            // next char must not be a letter (word boundary)
            if (i + 1 + L < t.size()) {
                unsigned char nx = (unsigned char)t[i + 1 + L];
                if (byte_class(nx) == 2) continue;
            }
            len = 1 + L;
            return true;
        }
    }
    return false;
}

static std::vector<std::string> pre_split(const std::string& text) {
    std::vector<std::string> pieces;
    size_t i = 0, n = text.size();
    while (i < n) {
        size_t clen;
        if (is_contraction_at(text, i, clen)) { pieces.push_back(text.substr(i, clen)); i += clen; continue; }
        int cls = byte_class((unsigned char)text[i]);
        if (cls == 0) {
            size_t j = i;
            while (j < n && byte_class((unsigned char)text[j]) == 0) ++j;
            if (j < n) {
                int c2 = byte_class((unsigned char)text[j]);
                size_t k = j;
                while (k < n && byte_class((unsigned char)text[k]) == c2) ++k;
                pieces.push_back(text.substr(i, k - i));
                i = k;
            } else {
                pieces.push_back(text.substr(i, j - i));
                i = j;
            }
            continue;
        }
        size_t j = i;
        while (j < n && byte_class((unsigned char)text[j]) == cls) ++j;
        pieces.push_back(text.substr(i, j - i));
        i = j;
    }
    return pieces;
}

}  // namespace

// ---- Vocab::load
Vocab Vocab::load(const GGUFFile& f) {
    const std::string model = f.get_s("tokenizer.ggml.model");
    if (model != "gpt2") throw std::runtime_error("tokenizer: serve model gpt2, found " + model);

    const KV& tk = f.kv("tokenizer.ggml.tokens");
    Vocab v;
    v.tokens = tk.as;
    v.n_vocab = (int)v.tokens.size();

    ByteLevel bl;
    // raw bytes per token + string->id map (for merge resolution)
    std::vector<std::string> raw(v.n_vocab);
    std::map<std::string, int> str_to_id;
    v.is_special.assign(v.n_vocab, 0);
    v.byte_to_token.assign(256, -1);
    for (int id = 0; id < v.n_vocab; ++id) {
        if (!bl_to_bytes(v.tokens[id], bl.cp_to_byte, raw[id]))
            throw std::runtime_error("tokenizer: token " + std::to_string(id) + " not byte-level decodable");
        str_to_id[raw[id]] = id;
        // special = name <|...|>
        if (raw[id].size() >= 4 && raw[id].compare(0, 2, "<|") == 0 &&
            raw[id].compare(raw[id].size() - 2, 2, "|>") == 0) {
            v.is_special[id] = 1;
            v.special_map[v.tokens[id]] = id;  // name is plain ASCII <|...|>
        }
        if (raw[id].size() == 1) v.byte_to_token[(unsigned char)raw[id][0]] = id;
    }

    // merges -> pair_rank + pair_id
    const KV& mg = f.kv("tokenizer.ggml.merges");
    for (const std::string& line : mg.as) {
        // split on first space
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string la, ra, merged;
        if (!bl_to_bytes(line.substr(0, sp), bl.cp_to_byte, la)) continue;
        if (!bl_to_bytes(line.substr(sp + 1), bl.cp_to_byte, ra)) continue;
        auto li = str_to_id.find(la), ri = str_to_id.find(ra);
        if (li == str_to_id.end() || ri == str_to_id.end()) continue;
        uint64_t key = ((uint64_t)li->second << 32) | (uint32_t)ri->second;
        if (!v.pair_rank.count(key)) v.pair_rank[key] = (int)v.pair_rank.size();
        std::string cat = la + ra;
        auto mi = str_to_id.find(cat);
        if (mi != str_to_id.end()) v.pair_id[key] = mi->second;
    }

    v.eos_id = (int)f.get_u_or("tokenizer.ggml.eos_token_id", (uint64_t)-1);
    v.pad_id = (int)f.get_u_or("tokenizer.ggml.padding_token_id", (uint64_t)-1);
    return v;
}

// ---- encode
std::vector<int> Vocab::encode(const Vocab& v, const std::string& text, bool parse_special) {
    std::vector<int> out;
    size_t i = 0, n = text.size();
    while (i < n) {
        // special token <|...|>
        if (parse_special && text.compare(i, 2, "<|") == 0) {
            size_t end = text.find("|>", i + 2);
            if (end != std::string::npos) {
                std::string name = text.substr(i, end + 2 - i);
                auto it = v.special_map.find(name);
                if (it != v.special_map.end()) { out.push_back(it->second); i = end + 2; continue; }
            }
        }
        // pre-split one piece starting at i
        std::string rest = text.substr(i);
        std::vector<std::string> pieces = pre_split(rest);
        if (pieces.empty()) { out.push_back(v.byte_to_token[(unsigned char)text[i]] >= 0 ? v.byte_to_token[(unsigned char)text[i]] : v.unk_id); i += 1; continue; }
        const std::string& piece = pieces[0];
        size_t plen = piece.size();
        // BPE on the piece (raw bytes)
        std::vector<int> toks;
        for (unsigned char b : piece) {
            int id = v.byte_to_token[b];
            if (id >= 0) toks.push_back(id);
        }
        // greedy merge
        while (toks.size() >= 2) {
            int best = -1, bestpos = -1;
            for (size_t k = 0; k + 1 < toks.size(); ++k) {
                uint64_t key = ((uint64_t)toks[k] << 32) | (uint32_t)toks[k + 1];
                auto it = v.pair_rank.find(key);
                if (it != v.pair_rank.end() && (best < 0 || it->second < best)) { best = it->second; bestpos = (int)k; }
            }
            if (best < 0) break;
            uint64_t key = ((uint64_t)toks[bestpos] << 32) | (uint32_t)toks[bestpos + 1];
            toks[bestpos] = v.pair_id.at(key);
            toks.erase(toks.begin() + bestpos + 1);
        }
        for (int t : toks) out.push_back(t);
        i += plen;
    }
    return out;
}

// ---- decode
std::string Vocab::decode(const Vocab& v, const std::vector<int>& ids, bool special) {
    // rebuild raw bytes per token lazily (decode needs the raw bytes; recompute via bl)
    ByteLevel bl;
    std::string out;
    for (int id : ids) {
        if (id < 0 || id >= v.n_vocab) continue;
        if (v.is_special[id]) {
            if (special) out += v.tokens[id];  // name <|...|> is plain ASCII
            continue;
        }
        std::string raw;
        if (bl_to_bytes(v.tokens[id], bl.cp_to_byte, raw)) out += raw;
    }
    return out;
}

}  // namespace q4
