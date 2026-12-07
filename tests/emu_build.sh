#!/bin/sh
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1 - Copyright (c) 2026 Mirko Perrone - see LICENSE.
# Prova i kernel di src/forward_cuda.cu SENZA GPU, con l'emulatore a thread (src/cuda_emu.h).
#   sh tests/emu_build.sh /tmp/mini /tmp/dq        (cartelle di gen_mini_model.py e gen_dequant_ref.py)
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p /tmp/q4emu
printf '#define Q4_CUDA_EMU 1\n#include "%s/src/forward_cuda.cu"\n' "$R" > /tmp/q4emu/forward_cuda_emu.cpp
g++ -std=c++17 -O2 -pthread -DQ4_CUDA_EMU -I"$R/src" -fopenmp -o /tmp/q4emu/test_gpu_forward_emu \
    "$R/tests/test_gpu_forward.cpp" /tmp/q4emu/forward_cuda_emu.cpp \
    "$R/src/ops.cpp" "$R/src/dequant.cpp" "$R/src/model.cpp" "$R/src/gguf.cpp" "$R/src/forward_cpu.cpp"
/tmp/q4emu/test_gpu_forward_emu "$@"
