// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// test_tokenizer: round-trip text -> ids -> text da GGUF tokenizer. Fast (no forward).
//   uso: test_tokenizer <shard1.gguf>
// Check: encode/decode identity su ASCII + UTF-8 + special <|...|>; id di "hello" == 14556 (ground truth).
#include <cstdio>
#include <string>
#include <vector>

#include "../src/tokenizer.h"

using namespace q4;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "uso: %s <shard1.gguf>\n", argv[0]); return 2; }
    try {
        GGUFFile g(argv[1]);
        Vocab v = Vocab::load(g);
        printf("vocab=%d special=%d eos=%d pad=%d\n", v.n_vocab, (int)v.special_map.size(), v.eos_id, v.pad_id);

        // ground truth single tokens
        auto check_id = [&](const std::string& s, int want) {
            std::vector<int> t = Vocab::encode(v, s, false);
            bool ok = t.size() == 1 && t[0] == want;
            printf("  encode(\"%s\") -> %zu ids", s.c_str(), t.size());
            for (int x : t) printf(" %d", x);
            printf("  %s\n", ok ? "OK" : "FAIL");
        };
        check_id("hello", 14556);
        check_id(" the", 279);
        check_id(" ", 220);  // single space -> byte-level space token

        // round-trip
        const char* samples[] = {
            "Hello, world!",
            "Ciao, wie geht's da?",
            "The capital of France is Paris.",
            "Numbers 12345 and 678.",
            "Multi\nline\ttab",
            "Unicode: caf\u00e9 \xe2\x82\xac \xf0\x9f\x98\x90",
            "<|im_start|>user\nhi<|im_end|>",
        };
        int fails = 0;
        for (const std::string& s : samples) {
            std::vector<int> ids = Vocab::encode(v, s, true);
            std::string back = Vocab::decode(v, ids, true);  // special=true -> faithful round-trip
            bool ok = (back == s);
            printf("  [%zu ids] roundtrip %s\n", ids.size(), ok ? "OK" : "FAIL");
            if (!ok) {
                printf("    in : %s\n    out: %s\n", s.c_str(), back.c_str());
                ++fails;
            }
        }
        printf("RESULT: %d fails\n", fails);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERRORE: %s\n", e.what());
        return 1;
    }
}
