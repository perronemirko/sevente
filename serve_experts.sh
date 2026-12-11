#!/bin/bash
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
# serve_experts.sh - "does everything": build (CPU + GPU), calibrate the experts list, then
# serve with --gpu-full promoting ONLY the used experts in VRAM.
#   uso: ./serve_experts.sh [prompt] [--ctx C] [--n N] [--expert-vram-gb X] [--prompts FILE] [--mmap]
#   --mmap: push the WHOLE model in VRAM with ONE bulk transfer (cudaHostRegister + single
#   cudaMemcpyAsync). Fastest load; bypasses the expert-list/budget logic (all experts resident).
#   default prompt = "The capital of France is", n=16, ctx=2048.
#   NOTE: this engine supports ctx <= 2048 (dense attention + QSA indexer top_k=2048). Larger
#   ctx (e.g. 136000) is NOT supported: the decode kernel shared-mem (scap=pos+1) blows past the
#   CUDA per-block limit and the indexer approximation is invalid. We warn and clamp.
set -u

cd "$(dirname "$0")"

# ---- parse args ----
PROMPT="The capital of France is"
N=16
CTX=2048
EVGB=""
PROMPTS=""
MMAP=""
args=("$@")
i=0
while [ $i -lt ${#args[@]} ]; do
  case "${args[$i]}" in
    --ctx)            CTX="${args[$((i+1))]}"; i=$((i+2)) ;;
    --n)              N="${args[$((i+1))]}"; i=$((i+2)) ;;
    --expert-vram-gb) EVGB="${args[$((i+1))]}"; i=$((i+2)) ;;
    --prompts)        PROMPTS="${args[$((i+1))]}"; i=$((i+2)) ;;
    --mmap)           MMAP="--mmap"; i=$((i+1)) ;;
    --*)              i=$((i+1)) ;;
    *)                PROMPT="${args[$i]}"; break ;;
  esac
done

MAXCTX=2048
if [ "$CTX" -gt "$MAXCTX" ]; then
  echo "WARN: ctx=$CTX exceeds the supported ceiling ($MAXCTX)."
  echo "      dense-attention decode shared-mem (scap=pos+1) and QSA indexer top_k=$MAXCTX"
  echo "      do NOT support ctx>$MAXCTX. Clamping to $MAXCTX."
  CTX=$MAXCTX
fi

MODEL="models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
if [ ! -f "$MODEL" ]; then
  echo "ERRORE: model GGUF not found at $MODEL"
  echo "        set MODEL=.../....gguf or fix the path."
  exit 2
fi

LIST="used.q4exp"

# Resolve a working nvcc: the /usr/bin/nvcc wrapper can be broken, so prefer the real CUDA toolkit.
NVCC="$(command -v nvcc || true)"
if [ -x /usr/local/cuda-12.8/bin/nvcc ]; then NVCC=/usr/local/cuda-12.8/bin/nvcc; fi
CUDA_CFG=""
[ -n "$NVCC" ] && CUDA_CFG="-DCMAKE_CUDA_COMPILER=$NVCC"

echo "== [1/3] BUILD CPU (q4_experts) =="
cmake -S . -B build >/dev/null 2>&1
cmake --build build --target q4_experts -j || { echo "BUILD CPU FAILED"; exit 1; }

# Build the GPU calibration tool too (same forward, faster). Skipped if no usable nvcc.
HAVE_GPU=0
if [ -n "$NVCC" ]; then
  echo "-- BUILD GPU calibration (q4_experts_cuda) --"
  if cmake -S . -B build_cuda -DQ4_CUDA=ON $CUDA_CFG >/dev/null 2>&1 \
     && cmake --build build_cuda --target q4_experts_cuda q4_serve_cuda -j; then
    HAVE_GPU=1
  else
    echo "WARN: GPU build failed -> falling back to CPU calibration + CPU serve."
  fi
fi

echo
echo "-- [2/3] CALIBRATE experts list (q4_experts) --"
# Prefer the GPU-resident forward (q4_experts_cuda --gpu) when the CUDA build is available;
# routing is identical to the CPU path, so the list is the same. Fall back to CPU q4_experts.
# CAL=""
# PROMPTS="calib.txt"
# [ -n "$PROMPTS" ] && CAL="--prompts $PROMPTS" || CAL="--stdin"
# if [ "$HAVE_GPU" = "1" ] && [ -f build_cuda/q4_experts_cuda ]; then
#   printf '%s\n' "$PROMPT" | ./build_cuda/q4_experts_cuda "$MODEL" "$LIST" --ctx "$CTX" --gpu --prompts $CAL
# else
#   printf '%s\n' "$PROMPT" | ./build/q4_experts "$MODEL" "$LIST" --ctx "$CTX" --prompts $CAL
# fi
# [ -f "$LIST" ] || { echo "ERRORE: experts list not produced"; exit 1; }

# echo
echo "== [3/3] SERVE --gpu-full --expert-list =="
if [ "$HAVE_GPU" != "1" ]; then
  echo "WARN: no GPU build -> cannot serve --gpu-full. CPU daemon would need Q4_SERVE_BIN path."
  exit 0
fi

EVARG=""
[ -n "$EVGB" ] && EVARG="--expert-vram-gb $EVGB"

# --mmap: bulk single-transfer load (whole model in VRAM). Bypasses the expert-list/budget logic.
if [ -n "$MMAP" ]; then
  printf '{"prompt":"%s","max_tokens":%d,"temperature":0}\n' "$PROMPT" "$N" \
    | ./build_cuda/q4_serve_cuda "$MODEL" --ctx "$CTX" --mmap
else
  printf '{"prompt":"%s","max_tokens":%d,"temperature":0}\n' "$PROMPT" "$N" \
    | ./build_cuda/q4_serve_cuda "$MODEL" --ctx "$CTX" --gpu-full --expert-list "$LIST" $EVARG
fi
