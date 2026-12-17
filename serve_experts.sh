#!/bin/bash
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
# serve_experts.sh - "does everything": build (CPU + GPU), calibrate the experts list, then
# serve with --gpu-full promoting ONLY the used experts in VRAM.
#   uso: ./serve_experts.sh [prompt] [--ctx C] [--n N] [--expert-vram-gb X] [--prompts FILE] [--mmap]
#        [--model PATH]
#   --model PATH: explicit path to model GGUF (auto-detected if omitted).
#   --mmap: push the WHOLE model in VRAM with ONE bulk transfer (cudaHostRegister + single
#   cudaMemcpyAsync). Fastest load; bypasses the expert-list/budget logic (all experts resident).
#   default prompt = "The capital of France is", n=16, ctx=2048.
#   MODEL detection: auto-detects qwen4exp vs qwen35moe from GGUF header.
#   Qwen4 (qwen4exp): ctx <= 2048 by default. NOT a kernel limit and NOT the QSA threshold:
#   the QSA "2048" is the selection ceiling kSelMax = kpool*(top_k/kpool)+kpool-1 = 2052, and
#   stages 4/5 (k_idx_topk / k_sel_expand / k_attn_sparse) exist: above 2052 the attention
#   switches to a CONSTANT-cost sparse scan. The decode attention smem is fixed
#   (k_attn_part/k_attn_comb, kAttnChunk=512): no O(pos) shared. The ceiling is VRAM (KV Q8 +
#   QSA indexer cache + one CUDA graph per 256-pos bucket); the engine preflight prints the
#   real maximum. CAVEAT: the sparse path needs qsa_on && !graph_on, so with Q4_GRAPH=1 it
#   never runs and the dense O(pos) scan is the cost at long ctx.
#   Qwen3.6 (qwen35moe): supports larger ctx (e.g. 136000).
set -u

cd "$(dirname "$0")"

# ---- parse args ----
PROMPT="The capital of France is"
N=16
CTX=2048
EVGB=""
PROMPTS=""
MMAP=""
MODEL=""
args=("$@")
i=0
while [ $i -lt ${#args[@]} ]; do
  case "${args[$i]}" in
    --ctx)            CTX="${args[$((i+1))]}"; i=$((i+2)) ;;
    --n)              N="${args[$((i+1))]}"; i=$((i+2)) ;;
    --expert-vram-gb) EVGB="${args[$((i+1))]}"; i=$((i+2)) ;;
    --prompts)        PROMPTS="${args[$((i+1))]}"; i=$((i+2)) ;;
    --mmap)           MMAP="--mmap"; i=$((i+1)) ;;
    --model|-m)       MODEL="${args[$((i+1))]}"; i=$((i+2)) ;;
    --*)              i=$((i+1)) ;;
    *)                PROMPT="${args[$i]}"; break ;;
  esac
done

# ---- auto-detect model architecture from GGUF header ----
# Reads general.architecture from the GGUF file without loading the full model.
# Returns: "qwen4exp" or "qwen35moe"
detect_arch() {
  local gguf_path="$1"
  if [ ! -f "$gguf_path" ]; then
    echo "WARN: model file not found at $gguf_path, cannot detect architecture." >&2
    echo "      Defaulting to qwen4exp." >&2
    echo "qwen4exp"
    return
  fi

  local arch=""

  # Method 1: Use python3 to parse GGUF properly (most reliable)
  if command -v python3 &>/dev/null; then
    arch=$(python3 -c "
import struct, sys
path = sys.argv[1]
with open(path, 'rb') as f:
    magic = f.read(4)
    if magic != b'GGUF':
        sys.exit(0)
    ver = struct.unpack('<I', f.read(4))[0]
    num_tensors = struct.unpack('<Q', f.read(8))[0]
    num_kv = struct.unpack('<Q', f.read(8))[0]
    for _ in range(num_kv):
        klen = struct.unpack('<Q', f.read(8))[0]
        key = f.read(klen).decode('utf-8', errors='replace')
        val_type = struct.unpack('<I', f.read(4))[0]
        # GGUF value types: 0=bool,1=int8,2=int16,3=int32,4=int64,5=float32,6=float64,7=string,8=array,...
        if val_type == 7:  # string
            vlen = struct.unpack('<Q', f.read(8))[0]
            val = f.read(vlen).decode('utf-8', errors='replace')
            if key == 'general.architecture':
                print(val)
                sys.exit(0)
        elif val_type == 8:  # array
            atype = struct.unpack('<I', f.read(4))[0]
            alen = struct.unpack('<Q', f.read(8))[0]
            f.read(alen * {4:4,8:8}.get(atype, 4))
        elif val_type >= 9:  # typed arrays (skip raw bytes)
            alen = struct.unpack('<Q', f.read(8))[0]
            item_size = {9:1,10:1,11:2,12:4,13:8,14:4,15:8}.get(val_type - 9, 4)
            f.read(alen * item_size)
        else:  # simple types
            sz = {0:1,1:1,2:2,3:4,4:8,5:4,6:8}.get(val_type, 4)
            f.read(sz)
" "$gguf_path" 2>/dev/null)
  fi

  # Method 2: Fallback - binary grep for architecture name
  if [ -z "$arch" ]; then
    if strings "$gguf_path" 2>/dev/null | grep -q "qwen35moe"; then
      arch="qwen35moe"
    elif strings "$gguf_path" 2>/dev/null | grep -q "qwen4exp"; then
      arch="qwen4exp"
    fi
  fi

  # Method 3: Last resort - check filename heuristics
  if [ -z "$arch" ]; then
    local fname
    fname=$(basename "$gguf_path" | tr '[:lower:]' '[:upper:]')
    if echo "$fname" | grep -q "QWEN3\.6\|Q36\|QWEN35MOE"; then
      arch="qwen35moe"
    elif echo "$fname" | grep -q "QWEN4\|Q4\|QWEN4EXP"; then
      arch="qwen4exp"
    fi
  fi

  if [ -z "$arch" ]; then
    echo "WARN: could not detect architecture from $gguf_path" >&2
    echo "      Defaulting to qwen4exp." >&2
    arch="qwen4exp"
  fi

  echo "$arch"
}

# If MODEL not set via --model, try to find it
if [ -z "$MODEL" ]; then
  # Check common model paths
  if [ -d "models/unsloth/Qwen4-35B-A3B-GGUF" ]; then
    MODEL=$(find "models/unsloth/Qwen4-35B-A3B-GGUF" -name "*.gguf" -type f 2>/dev/null | head -1)
  elif [ -d "models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF" ]; then
    MODEL=$(find "models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF" -name "*.gguf" -type f 2>/dev/null | head -1)
  fi
fi

if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
  echo "ERRORE: model GGUF not found."
  echo "        Set MODEL=.../....gguf or use --model <path>."
  exit 2
fi

# Detect architecture from the GGUF file
ARCH=$(detect_arch "$MODEL")
echo "DETECTED arch=$ARCH from $MODEL"

# ---- Configure per-architecture settings ----
if [ "$ARCH" = "qwen35moe" ]; then
  # Qwen3.6 settings
  MODEL_TYPE="qwen36"
  LIST="used.q36exp"
  MAXCTX=136000
  EXPERT_VRAM_PCT=67
  echo "==> Qwen3.6 mode: ctx ceiling=$MAXCTX, expert_vram_pct=$EXPERT_VRAM_PCT"
else
  # Qwen4 settings (default)
  MODEL_TYPE="qwen4"
  LIST="used.q4exp"
  MAXCTX=2048
  EXPERT_VRAM_PCT=67
  echo "==> Qwen4 mode: ctx ceiling=$MAXCTX, expert_vram_pct=$EXPERT_VRAM_PCT"
fi

# ---- ctx ceiling check (per-architecture) ----
if [ "$CTX" -gt "$MAXCTX" ]; then
  echo "WARN: ctx=$CTX exceeds the $MODEL_TYPE ceiling ($MAXCTX)."
  if [ "$MODEL_TYPE" = "qwen4" ]; then
    echo "      the decode attention smem is FIXED (k_attn_part/k_attn_comb, kAttnChunk=512):"
    echo "      the QSA threshold is kSelMax=2052, above which the attention is sparse and"
    echo "      CONSTANT-cost (needs Q4_QSA=1 + Q4_GRAPH=0); the limit is VRAM (KV Q8 + QSA"
    echo "      indexer cache + one CUDA graph per 256-pos bucket). The engine preflight prints"
    echo "      the real ceiling; clamping to $MAXCTX."
  else
    echo "      Qwen3.6 supports larger ctx, but engine may have practical limits. Clamping to $MAXCTX."
  fi
  CTX=$MAXCTX
fi

# Resolve a working nvcc: the /usr/bin/nvcc wrapper can be broken, so prefer the real CUDA toolkit.
NVCC="$(command -v nvcc || true)"
if [ -x /usr/local/cuda-12.8/bin/nvcc ]; then NVCC=/usr/local/cuda-12.8/bin/nvcc; fi
CUDA_CFG=""
[ -n "$NVCC" ] && CUDA_CFG="-DCMAKE_CUDA_COMPILER=$NVCC"

echo "== [1/3] BUILD CPU ($MODEL_TYPE) =="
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
echo "-- [2/3] CALIBRATE experts list ($MODEL_TYPE) --"
# Prefer the GPU-resident forward (q4_experts_cuda --gpu) when the CUDA build is available;
# routing is identical to the CPU path, so the list is the same. Fall back to CPU q4_experts.
CAL_PROMPTS="calib.txt"
if [ "$HAVE_GPU" = "1" ] && [ -f build_cuda/q4_experts_cuda ]; then
  printf '%s\n' "$PROMPT" | ./build_cuda/q4_experts_cuda "$MODEL" "$LIST" --ctx "$CTX" --gpu --prompts "$CAL_PROMPTS"
else
  printf '%s\n' "$PROMPT" | ./build/q4_experts "$MODEL" "$LIST" --ctx "$CTX" --prompts "$CAL_PROMPTS"
fi
[ -f "$LIST" ] || { echo "ERRORE: experts list not produced"; exit 1; }

echo
echo "== [3/3] SERVE $MODEL_TYPE --gpu-full --expert-list =="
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
