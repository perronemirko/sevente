// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// model.cpp - dispatcher: read general.architecture and call the per-arch loader.
// The qwen4exp loader lives in src/qwen/4/model.cpp; the qwen35moe (Qwen3.6) loader in src/qwen/3.6/model.cpp.
#include "model.h"

#include <string>

namespace q4 {

Model Model::load(const GGUFFile& f, std::vector<std::string>* warn) {
    const std::string arch = f.get_s("general.architecture");
    Model m;
    m.src_ = &f;
    if (arch == "qwen4exp") {
        load_qwen4(f, m, warn);
    } else if (arch == "qwen35moe") {
        load_qwen36(f, m, warn);
    } else {
        throw std::runtime_error("architettura " + arch + ", atteso qwen4exp | qwen35moe");
    }
    return m;
}

}  // namespace q4
