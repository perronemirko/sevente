#!/bin/sh
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1 - Copyright (c) 2026 Mirko Perrone - see LICENSE.
# Prova i kernel di src/CUDA/forward_cuda_*.cu SENZA GPU, con l'emulatore a thread (src/cuda_emu.h).
#   sh tests/emu_build.sh /tmp/mini /tmp/dq        (cartella di gen_mini_model.py e gen_dequant_ref.py)
# Multi-TU: i 4 .cu (kernels, orchestration, prefill, thin) e' compilada come C++ (-x c++)
# with -DQ4_CUDA_EMU and linked together. The .cu extension is forced to C++ via -x c++.
set -e
R=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p /tmp/q4emu
# Compile each CUDA TU as C++ (the emulator turns __global__/__device__ into plain functions).
CU=""
for f in forward_cuda_kernels forward_cuda_orchestration forward_cuda_prefill forward_cuda_spec forward_cuda; do
  o="/tmp/q4emu/${f}.o"
  g++ -std=c++14 -O2 -pthread -DQ4_CUDA_EMU -x c++ -I"$R/src" -I"$R/src/qwen/4/CUDA" -c "src/qwen/4/CUDA/${f}.cu" -o "$o"
  CU="$CU $o"
done
# C++14: the emulator globals (threadIdx/blockIdx/...) are extern in cuda_emu.h and defined
# once in tests/emu_globals.cpp; link that TU.
g++ -std=c++14 -O2 -pthread -DQ4_CUDA_EMU -I"$R/src" -c "$R/tests/emu_globals.cpp" -o /tmp/q4emu/emu_globals.o
g++ -std=c++14 -O2 -pthread -DQ4_CUDA_EMU -I"$R/src" -o /tmp/q4emu/test_gpu_forward_emu \
    "$R/tests/test_gpu_forward.cpp" /tmp/q4emu/emu_globals.o $CU \
    "$R/src/ops.cpp" "$R/src/dequant.cpp" "$R/src/model.cpp" "$R/src/gguf.cpp" "$R/src/qwen/4/model.cpp" "$R/src/qwen/4/forward_cpu.cpp"
/tmp/q4emu/test_gpu_forward_emu "$@"
