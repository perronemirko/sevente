# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
cmake_minimum_required(VERSION 3.24)
project(sevente LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# CUDA si abilita dalla Fase 4 dei kernel: cmake -DQ4_CUDA=ON
option(Q4_CUDA "Abilita i kernel CUDA" OFF)
if(Q4_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 14)
  set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4090, Ada Lovelace / CC 8.9
endif()

find_package(OpenMP)
# q4core = shared infra (gguf/model-dispatch/dequant/ops/tokenizer) + per-arch loaders + per-arch CPU forwards.
# model.cpp is the dispatcher; the qwen4exp loader/forward live in src/qwen/4/, the qwen35moe (Qwen3.6) in src/qwen/3.6/.
add_library(q4core STATIC
  src/gguf.cpp src/model.cpp src/dequant.cpp src/ops.cpp src/tokenizer.cpp
  src/qwen/4/model.cpp src/qwen/4/forward_cpu.cpp
  src/qwen/3.6/model.cpp src/qwen/3.6/forward_cpu.cpp
)
if(OpenMP_CXX_FOUND)
  target_link_libraries(q4core PUBLIC OpenMP::OpenMP_CXX)
endif()
target_include_directories(q4core PUBLIC src src/qwen/4 src/qwen/3.6)
target_compile_options(q4core PRIVATE -Wall -Wextra)

add_executable(gguf_check tools/gguf_check.cpp)
target_link_libraries(gguf_check q4core)

add_executable(test_dequant tests/test_dequant.cpp)
target_link_libraries(test_dequant q4core)

add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model q4core)

add_executable(run_cpu tools/run_cpu.cpp)
target_link_libraries(run_cpu q4core)

add_executable(test_forward tests/test_forward.cpp)
target_link_libraries(test_forward q4core)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer q4core)

# OpenAI-compatible server backend: persistent engine daemon (JSON-lines stdin/stdout).
add_executable(q4_serve tools/q4_serve.cpp)
target_link_libraries(q4_serve q4core)

# Calibration "prerendering" dei experts: produce the list of experts actually used per layer
# (consumed at startup by GpuForward via --expert-list). CPU forward (oracolo), no CUDA needed.
add_executable(q4_experts tools/q4_experts.cpp)
target_link_libraries(q4_experts q4core)

# Test dei kernel di forward_cuda.cu SENZA GPU: lo stesso sorgente compilato come C++ con l'emulatore src/cuda_emu.h
find_package(Threads REQUIRED)
add_executable(test_gpu_forward_emu tests/test_gpu_forward.cpp tests/emu_forward_cuda.cpp tests/emu_globals.cpp)
set_target_properties(test_gpu_forward_emu PROPERTIES CXX_STANDARD 14)
target_compile_definitions(test_gpu_forward_emu PRIVATE Q4_CUDA_EMU=1)
target_include_directories(test_gpu_forward_emu PRIVATE src/qwen/4/CUDA)
target_link_libraries(test_gpu_forward_emu q4core Threads::Threads)

# Fase 4: kernel CUDA (RTX 4090 / CC 8.9). cmake -DQ4_CUDA=ON
if(Q4_CUDA)
  add_library(q4cuda STATIC src/ops_cuda.cu)
  set_property(TARGET q4cuda PROPERTY CUDA_STANDARD 14)
  set_property(TARGET q4cuda PROPERTY CUDA_ARCHITECTURES 89)
  target_include_directories(q4cuda PUBLIC src)
  add_executable(test_cuda_matvec tests/test_cuda_matvec.cpp)
  target_link_libraries(test_cuda_matvec q4core)
  target_link_libraries(test_cuda_matvec "-Wl,--whole-archive" q4cuda "-Wl,--no-whole-archive")
  # Cross-check the kernel dequantizer (deq_elem in ops_cuda.cu) vs the CPU dequantizer (dequant_row)
  # on random block bytes, for every quant type (needs the CUDA build / GPU).
  add_executable(test_dequant_cuda tests/test_dequant_cuda.cpp)
  target_link_libraries(test_dequant_cuda "-Wl,--whole-archive" q4cuda "-Wl,--no-whole-archive")
  target_link_libraries(test_dequant_cuda q4core)
  add_executable(run_cpu_cuda tools/run_cpu.cpp)
  target_link_libraries(run_cpu_cuda q4core)
  target_link_libraries(run_cpu_cuda "-Wl,--whole-archive" q4cuda "-Wl,--no-whole-archive")
  add_executable(q4_serve_cuda tools/q4_serve.cpp)
  target_link_libraries(q4_serve_cuda q4core)
  target_link_libraries(q4_serve_cuda "-Wl,--whole-archive" q4cuda "-Wl,--no-whole-archive")

  # Forward GPU residente (--gpu-full): arkhitektura multi-TU in src/CUDA/.
  # kernels (namespace gk) + orchestration (Impl methods) + prefill (batched) + thin (ctor/step/MTP).
  add_library(q4gpu STATIC
    src/qwen/4/CUDA/forward_cuda_kernels.cu
    src/qwen/4/CUDA/forward_cuda_orchestration.cu
    src/qwen/4/CUDA/forward_cuda_prefill.cu
    src/qwen/4/CUDA/forward_cuda_spec.cu
    src/qwen/4/CUDA/forward_cuda_spec_impl.cu
    src/qwen/4/CUDA/forward_cuda.cu
    src/qwen/3.6/CUDA/forward_cuda.cu
  )
  set_property(TARGET q4gpu PROPERTY CUDA_STANDARD 14)
  set_property(TARGET q4gpu PROPERTY CUDA_ARCHITECTURES 89)
  target_include_directories(q4gpu PUBLIC src src/qwen/4 src/qwen/4/CUDA src/qwen/3.6)
  target_link_libraries(q4gpu PUBLIC q4core)
  add_executable(test_gpu_forward tests/test_gpu_forward.cpp)
  target_link_libraries(test_gpu_forward q4gpu)
  target_compile_definitions(run_cpu_cuda PRIVATE Q4_GPU_FULL)
  target_link_libraries(run_cpu_cuda q4gpu)
  target_compile_definitions(q4_serve_cuda PRIVATE Q4_GPU_FULL)
  target_link_libraries(q4_serve_cuda q4gpu)

  # Tool one-shot minimale per Qwen3.6 (debug: niente riuso/ckpt/MTP/streaming).
  add_executable(q4_serve_q36 tools/q4_serve_q36.cpp)
  target_compile_definitions(q4_serve_q36 PRIVATE Q4_GPU_FULL)
  target_link_libraries(q4_serve_q36 q4gpu)

  # Speculative multi-token decode standalone (MTP chain + verifica batchata + rollback stato).
  # Non tocca q4_serve.cpp: binario separato, greedy only, flag --spec-n N.
  add_executable(q4_serve_spec tools/q4_serve_spec.cpp)
  target_compile_definitions(q4_serve_spec PRIVATE Q4_GPU_FULL)
  target_link_libraries(q4_serve_spec q4gpu)

  # Daemon JSON-lines per app.py: stesso protocollo di q4_serve_cuda ma con spec decode.
  add_executable(q4_serve_spec_cuda tools/q4_serve_spec_daemon.cpp)
  target_compile_definitions(q4_serve_spec_cuda PRIVATE Q4_GPU_FULL)
  target_link_libraries(q4_serve_spec_cuda q4gpu)

  # GPU forward (Q36GpuForward) vs numpy reference su mini.gguf: isolate bug dei kernel GPU qwen35moe.
  add_executable(test_gpu_q36 tests/test_gpu_q36.cpp)
  target_compile_definitions(test_gpu_q36 PRIVATE Q4_GPU_FULL)
  target_link_libraries(test_gpu_q36 q4gpu)

  # Cross-check: BATCHED prefill of Q36GpuForward vs the per-token step() loop (same logits +
  # same internal state). chunk > 0 forces multi-chunk to test the chunk boundaries.
  add_executable(test_q36_prefill tests/test_q36_prefill.cpp)
  target_compile_definitions(test_q36_prefill PRIVATE Q4_GPU_FULL)
  target_link_libraries(test_q36_prefill q4gpu)

  # Parity gate del QSA sparse prefill PER-TOKEN (plans/qsa-prefill-per-token-plan.md F4):
  # sparse per-token vs dense batched vs oracle CPU. chunk > kSelMax attiva il path sparse.
  add_executable(test_qsa_prefill tests/test_qsa_prefill.cpp)
  target_compile_definitions(test_qsa_prefill PRIVATE Q4_GPU_FULL)
  target_link_libraries(test_qsa_prefill q4gpu)

  # Direct cross-check of the qwen3.6 GPU matvec path (k_matvec -> row_dot) vs CPU matvec
  # on REAL tensors at real K (2048). Isolates the GPU-specific dequant/reduction bug.
  add_executable(test_row_dot_q36 tests/test_row_dot_q36.cu)
  set_property(TARGET test_row_dot_q36 PROPERTY CUDA_STANDARD 14)
  set_property(TARGET test_row_dot_q36 PROPERTY CUDA_ARCHITECTURES 89)
  target_link_libraries(test_row_dot_q36 q4gpu)

  # GPU variant of the calibration tool: run the experts list on the GPU-resident forward (--gpu).
  add_executable(q4_experts_cuda tools/q4_experts.cpp)
  target_link_libraries(q4_experts_cuda q4core)
  target_link_libraries(q4_experts_cuda "-Wl,--whole-archive" q4cuda "-Wl,--no-whole-archive")
  target_compile_definitions(q4_experts_cuda PRIVATE Q4_GPU_FULL)
  target_link_libraries(q4_experts_cuda q4gpu)
endif()
# Adaptive Runtime - compilazione indipendente dal backend CUDA
add_library(q4adaptive STATIC
    src/adaptive_runtime/hardware_profiler.cpp
    src/adaptive_runtime/adaptive_config.cpp
    src/adaptive_runtime/memory_planner.cpp
    src/adaptive_runtime/pcie_scheduler.cpp
    src/adaptive_runtime/checkpoint_manager.cpp
    src/adaptive_runtime/adaptive_runtime.cpp
)

set_target_properties(q4adaptive PROPERTIES
    CXX_STANDARD 14
    CXX_STANDARD_REQUIRED ON
)

target_include_directories(q4adaptive PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(q4adaptive PRIVATE
    -Wall -Wextra -Wpedantic
)

# Collega il runtime al server CUDA e CPU
target_link_libraries(q4_serve q4adaptive)
if(Q4_CUDA)
    target_link_libraries(q4_serve_cuda q4adaptive)
endif()
# Adaptive Runtime tests
enable_testing()

add_executable(test_adaptive_runtime
    tests/test_adaptive_runtime.cpp
)

set_target_properties(test_adaptive_runtime PROPERTIES
    CXX_STANDARD 14
    CXX_STANDARD_REQUIRED ON
)

target_link_libraries(test_adaptive_runtime
    PRIVATE q4adaptive
)

add_test(
    NAME adaptive_runtime
    COMMAND test_adaptive_runtime
)