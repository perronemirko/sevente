// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// safetensors.h - auto-detect del sorgami model: GGUF passthrough; safetensors (HF Qwen4-35B-A3B,
// https://huggingface.co/Qwen/Qwen4-35B-A3B) -> sidecar GGUF via tools/safetensors_to_gguf.py.
// The engine reads ONLY GGUF (mmap + quant layout); safetensors e' BF16 native, so the conversion
// happens ONE time and is cached: sidecar .q4.gguf reused if newer than the source.
// C++14 only.
#pragma once
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>

namespace q4 {

namespace {

time_t mtime_of(const std::string& p) {
    struct stat st;
    if (stat(p.c_str(), &st) != 0) return 0;
    return st.st_mtime;
}

// Newest mtime among *.safetensors (file or dir).
time_t newest_safetensors_mtime(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) return st.st_mtime;
    std::string cmd = "find " + path + " -name '*.safetensors' -printf '%T@\\n' 2>/dev/null | sort -nr | head -1";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return 0;
    double t = 0;
    int ok = (fscanf(p, "%lf", &t) == 1);
    pclose(p);
    return ok ? (time_t)t : 0;
}

bool has_safetensors(const std::string& path) {
    if (path.size() > 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0) return true;
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    FILE* p = popen(("find " + path + " -name '*.safetensors' -print -quit 2>/dev/null").c_str(), "r");
    if (!p) return false;
    char buf[4] = {0};
    int got = (int)fread(buf, 1, 1, p);
    pclose(p);
    return got > 0;
}

}  // namespace

// Resolve a GGUF path. If the input is safetensors: sidecar <base>-q4.gguf next to the source;
// regenerate only if missing or older than the newest source. Returns the path to give GGUFFile.
// Throws std::runtime_error if the conversion fails.
inline std::string resolve_model_path(const std::string& path, const std::string& converter = "tools/safetensors_to_gguf.py") {
    if (!has_safetensors(path)) return path;
    std::string base = path;
    if (base.size() > 12 && base.compare(base.size() - 12, 12, ".safetensors") == 0)
        base = base.substr(0, base.size() - 12);
    else {
        while (!base.empty() && base.back() == '/') base.pop_back();
        base += "/model";
    }
    const std::string gguf = base + "-q4.gguf";
    const time_t src = newest_safetensors_mtime(path);
    if (mtime_of(gguf) >= src && src != 0) return gguf;  // cache hit
    // run the converter. NB: stdout e' REDIRECTTA in stderr: quando genitore e' la daemon de q4_serve,
    // la stdout e' la pipe JSON-LINES dei protocol; la output dei python ("safetensors tensori: N",
    // "wrote ...") e' lae in pipe BEFORE la riga READY e spezza la handshake dei app.py
    // ("engine daemon not ready (rc=None)"). La stderr e' la log dei Q4_LOG, safe.
    const std::string cmd = "python3 " + converter + " " + path + " " + gguf + " 1>&2";
    const int rc = std::system(cmd.c_str());
    if (rc != 0)
        throw std::runtime_error("conversion safetensors -> GGUF fallita (rc " + std::to_string(rc) +
                                 "): python3 " + converter + " <dir | shard1.safetensors> <out.gguf> [--qtype q8_0|bf16|f32]");
    return gguf;
}

}  // namespace q4
