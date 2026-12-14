// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// Compila i kernel di src/CUDA/forward_cuda_*.cu come C++ puro con l'emulatore CPU (src/cuda_emu.h):
// prova dei kernel senza GPU. Unity build: i 4 TU (kernels, orchestration, prefill, thin) e' included
// aqui in ONE translation unit, so i cross-TU calls resolve in the same TU (the emulator has no
// separate-compilation launch runtime). For the real multi-TU emu build use tests/emu_build.sh.
#ifndef Q4_CUDA_EMU
#define Q4_CUDA_EMU 1
#endif
#include "../src/qwen/4/CUDA/forward_cuda_kernels.cu"
#include "../src/qwen/4/CUDA/forward_cuda_orchestration.cu"
#include "../src/qwen/4/CUDA/forward_cuda_prefill.cu"
#include "../src/qwen/4/CUDA/forward_cuda.cu"
