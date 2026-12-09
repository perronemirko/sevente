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

// ---- pre-tokenizer di Qwen (pretokenize_regex di tokenizer_config.json), scritto a mano:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Per il non-ASCII le categorie sono approssimate a intervalli (spazi, punteggiatura, simboli; il resto = lettera).
enum Cls { LET, NUM, SPC, OTH };

static Cls cp_class(unsigned cp) {
    if (cp < 0x80) {
        if (cp == ' ' || (cp >= 9 && cp <= 13)) return SPC;
        if (cp >= '0' && cp <= '9') return NUM;
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return LET;
        return OTH;
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) return SPC;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE)) return NUM;
    if (cp == 0xAA || cp == 0xB5 || cp == 0xBA) return LET;
    if (cp < 0xC0 || cp == 0xD7 || cp == 0xF7) return OTH;
    if ((cp >= 0x200B && cp <= 0x206F) || (cp >= 0x20A0 && cp <= 0x20CF) || (cp >= 0x2190 && cp <= 0x245F) ||
        (cp >= 0x2500 && cp <= 0x2775) || (cp >= 0x2794 && cp <= 0x2BFF) || (cp >= 0x3001 && cp <= 0x3004) ||
        (cp >= 0x3008 && cp <= 0x3020) || (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0x1F000 && cp <= 0x1FAFF)) return OTH;
    return LET;
}

// Classe del carattere UTF-8 che inizia in i; len = byte occupati (byte non validi: 1 byte, OTH).
static Cls class_at(const std::string& t, size_t i, size_t end, size_t& len) {
    const unsigned char c = (unsigned char)t[i];
    unsigned cp = c;
    len = 1;
    if (c >= 0x80) {
        size_t L = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
        if (!L || i + L > end) return OTH;
        cp = c & (0xFF >> (L + 1));
        for (size_t k = 1; k < L; ++k) cp = (cp << 6) | ((unsigned char)t[i + k] & 0x3F);
        len = L;
    }
    return cp_class(cp);
}

// Fine del pezzo che inizia in i (i < end).
static size_t next_piece(const std::string& t, size_t i, size_t end) {
    if (t[i] == '\'') {
        static const char* suf[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (const char* s : suf) {
            const size_t L = std::strlen(s);
            if (i + 1 + L > end) continue;
            size_t k = 0;
            while (k < L && (t[i + 1 + k] | 0x20) == s[k]) ++k;
            if (k == L) return i + 1 + L;
        }
    }
    size_t len, len2;
    const Cls c = class_at(t, i, end, len);
    auto run = [&](size_t j, Cls want) {
        size_t l;
        while (j < end && class_at(t, j, end, l) == want) j += l;
        return j;
    };
    if (c == LET) return run(i, LET);
    // un carattere qualsiasi (non CR/LF, non cifra) davanti a una parola resta attaccato
    if (c != NUM && t[i] != '\r' && t[i] != '\n' && i + len < end && class_at(t, i + len, end, len2) == LET)
        return run(i + len, LET);
    if (c == NUM) return i + len;   // una cifra = un pezzo
    if (c == OTH || (t[i] == ' ' && i + 1 < end && class_at(t, i + 1, end, len2) == OTH)) {
        size_t j = run(c == OTH ? i : i + 1, OTH);
        while (j < end && (t[j] == '\r' || t[j] == '\n')) ++j;
        return j;
    }
    // spazi: fino all'ultimo a-capo; altrimenti lascia l'ultimo spazio al pezzo successivo
    size_t j = i, after_nl = 0, last = i;
    while (j < end) {
        size_t l;
        if (class_at(t, j, end, l) != SPC) break;
        last = j;
        j += l;
        if (t[last] == '\r' || t[last] == '\n') after_nl = j;
    }
    if (after_nl) return after_nl;
    if (j < end && last > i) return last;
    return j;
}

// BPE di testo senza token speciali, [i, end): ogni pezzo una volta sola (lineare nella lunghezza del testo).
static void encode_plain(const Vocab& v, const std::string& text, size_t i, size_t end, std::vector<int>& out) {
    std::vector<int> toks;
    while (i < end) {
        const size_t j = next_piece(text, i, end);
        toks.clear();
        for (; i < j; ++i) {
            const int id = v.byte_to_token[(unsigned char)text[i]];
            if (id >= 0) toks.push_back(id);
        }
        while (toks.size() >= 2) {   // greedy merge
            int best = -1, bestpos = -1;
            for (size_t k = 0; k + 1 < toks.size(); ++k) {
                const uint64_t key = ((uint64_t)toks[k] << 32) | (uint32_t)toks[k + 1];
                auto it = v.pair_rank.find(key);
                if (it != v.pair_rank.end() && (best < 0 || it->second < best)) { best = it->second; bestpos = (int)k; }
            }
            if (best < 0) break;
            const uint64_t key = ((uint64_t)toks[bestpos] << 32) | (uint32_t)toks[bestpos + 1];
            toks[bestpos] = v.pair_id.at(key);
            toks.erase(toks.begin() + bestpos + 1);
        }
        out.insert(out.end(), toks.begin(), toks.end());
    }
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
        // Token di controllo di Qwen senza la forma <|...|>: riconosciuti in encode, ma NON in is_special,
        // cosi' decode continua a mostrarli (il server li deve vedere).
        static const char* const tags[] = {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                                           "<think>", "</think>"};
        for (const char* tag : tags)
            if (v.tokens[id] == tag) v.special_map[tag] = id;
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
// Prima si taglia sui token speciali (ovunque siano), poi si fa il BPE del testo fra l'uno e l'altro.
std::vector<int> Vocab::encode(const Vocab& v, const std::string& text, bool parse_special) {
    std::vector<int> out;
    size_t seg = 0, i = 0;
    while (parse_special && (i = text.find('<', i)) != std::string::npos) {
        const size_t lim = std::min(text.size(), i + 64);
        size_t e = i + 1;
        while (e < lim && text[e] != '>') ++e;
        if (e < lim) {
            auto it = v.special_map.find(text.substr(i, e + 1 - i));
            if (it != v.special_map.end()) {
                encode_plain(v, text, seg, i, out);
                out.push_back(it->second);
                i = seg = e + 1;
                continue;
            }
        }
        ++i;
    }
    encode_plain(v, text, seg, text.size(), out);
    return out;
}

// ---- decode
std::string Vocab::decode(const Vocab& v, const std::vector<int>& ids, bool special) {
    // rebuild raw bytes per token lazily (decode needs the raw bytes; recompute via bl)
    static const ByteLevel bl;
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
