// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// emu_globals.cpp - single definition of the CUDA built-in emulator globals declared
// extern in src/cuda_emu.h. C++14 has no "inline" variables (C++17), and tests/emu_build.sh
// links the emulator from several translation units, so the variables need external
// linkage with exactly one definition. Compile this TU once and link it.
#include "cuda_emu.h"

dim3 threadIdx;
dim3 blockIdx, blockDim, gridDim;
