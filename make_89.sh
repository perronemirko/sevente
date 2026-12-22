#!/bin/bash
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
# make_89.sh - build optimized for the RTX 4090 (sm_89 / Ada) and then launch the server
# (server/app.py) with the Q4_* environment variables read from a .conf file.
#
#   uso: ./make_89.sh [--conf serve_89.conf] [--host 127.0.0.1] [--port 4332] [--no-build] [--spec]
#
#   --conf FILE   .conf di env var (default: serve_89.conf, next to this script).
#   --host H      host for uvicorn (default: from conf, else 127.0.0.1).
#   --port P      port for uvicorn (default: from conf, else 4332).
#   --no-build    skip the build, only launch (reuse an existing build_cuda).
#   --spec        usa il daemon speculative multi-token (q4_serve_spec_cuda) invece di q4_serve_cuda.
#                 Imposta Q4_SERVE_BIN + Q4_MTP_GPU=1; N draft per iterazione da Q4_SPEC_N (conf, default 4).
#
# The build uses the REAL nvcc (the /usr/bin/nvcc wrapper needs CUDAVER set) and targets
# sm_89 with -O3 + --ptxas-options=-O3 (max SASS optimization for the 4090).
#
# Expert Streaming Ring (port da Strata):
#   Q4_PF_RING=384           # ring slots (0 = disattiva, default 0)
#   Q4_PF_RING_BUDGET=512    # budget MB (default 512)
#   Q4_PF_STREAM_MIN=1024    # floor token (default 1024)
#
# Prefill optimization:
#   Q4_PREFILL_CHUNK=1024    # chunk size (default 256)
#   Q4_PF_PROF=1             # profiling (default 0)
#   Q4_PF_GEMM=1             # GEMM batch (default 1)
#   Q4_PF_MOE=1              # MoE grouped (default 1)
set -u

cd "$(dirname "$0")"


# ---- parse args ----
CONF="serve_89.conf"
HOST=""
PORT=""
NO_BUILD=0
SPEC=0
args=("$@")
i=0
while [ $i -lt ${#args[@]} ]; do
  case "${args[$i]}" in
    --conf)     CONF="${args[$((i+1))]}"; i=$((i+2)) ;;
    --host)     HOST="${args[$((i+1))]}"; i=$((i+2)) ;;
    --port)     PORT="${args[$((i+1))]}"; i=$((i+2)) ;;
    --no-build) NO_BUILD=1; i=$((i+1)) ;;
    --spec)     SPEC=1; i=$((i+1)) ;;
    --*)        i=$((i+1)) ;;
    *)          i=$((i+1)) ;;
  esac
done

# ---- resolve a working nvcc + CUDAVER (the wrapper /usr/bin/nvcc needs CUDAVER) ----
CUDA_HOME=""
for v in 13.1 13.0 12.8; do
  if [ -x "/usr/local/cuda-$v/bin/nvcc" ]; then CUDA_HOME="/usr/local/cuda-$v"; break; fi
done
if [ -z "$CUDA_HOME" ]; then
  echo "ERRORE: no /usr/local/cuda-*/bin/nvcc found. Cannot build the GPU targets."
  [ "$NO_BUILD" = "1" ] || exit 2
fi
CUDAVER="${CUDA_HOME#/usr/local/cuda-}"
export CUDAVER

# ---- [1/2] BUILD optimized sm_89 ----
if [ "$NO_BUILD" != "1" ]; then
  echo "== [1/2] BUILD sm_89 (nvcc -O3 --ptxas-options=-O3) =="
  rm build_cuda/ -r
  if [ -n "$CUDA_HOME" ]; then
    cmake -S . -B build_cuda \
      -DQ4_CUDA=ON \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_FLAGS="-O3 --ptxas-options=-O3" >/dev/null
    cmake --build build_cuda -j"$(nproc)" || { echo "BUILD FAILED"; exit 1; }
  fi
fi
[ -f build_cuda/q4_serve_cuda ] || { echo "ERRORE: build_cuda/q4_serve_cuda not found (build skipped/failed)."; exit 2; }

# ---- [2/2] LOAD conf -> export Q4_* -> LAUNCH server ----
if [ ! -f "$CONF" ]; then
  echo "ERRORE: conf not found at $CONF"
  exit 2
fi
echo "== [2/2] LAUNCH server (env from $CONF) =="

# Read KEY=VALUE lines (skip comments/blank), export them into the environment.
while IFS= read -r line || [ -n "$line" ]; do
  line="${line%%#*}"                       # strip trailing comment
  line="${line#"${line%%[![:space:]]*}"}" # ltrim
  line="${line%"${line##*[![:space:]]}"}" # rtrim
  [ -z "$line" ] && continue
  case "$line" in
    *=*) ;;
    *) continue ;;
  esac
  key="${line%%=*}"; val="${line#*=}"
  key="${key#"${key%%[![:space:]]*}"}"; key="${key%"${key##*[![:space:]]}"}"
  val="${val#"${val%%[![:space:]]*}"}"; val="${val%"${val##*[![:space:]]}"}"
  case "$key" in
    Q4_*|HOST|PORT|Q4_PF_RING|Q4_PF_RING_BUDGET|Q4_PF_STREAM_MIN|Q4_PREFILL_CHUNK|Q4_PF_PROF|Q4_PF_GEMM|Q4_PF_MOE) export "$key=$val" ;;
  esac
done < "$CONF"

# ---- calibrate experts list (reuse the conf's model/ctx/list) ----
MODEL="${Q4_MODEL:-}"
LIST="${Q4_EXPERT_LIST:-hot.q4exp}"
CTX="${Q4_CTX:-2048}"
PROMPT="The capital of France is"
PROMPTS=""
HAVE_GPU=0
[ -f build_cuda/q4_experts_cuda ] && HAVE_GPU=1
if [ ! -f "$MODEL" ]; then
  echo "ERRORE: model GGUF not found at $MODEL (set Q4_MODEL in $CONF)"
  exit 2
fi
echo "-- [2/3] CALIBRATE experts list (q4_experts) --"
# Arch detection: qwen35moe (Qwen3.6) carica TUTTI i pesi in VRAM con Q36GpuForward e ignora
# expert-list/budget -> niente calibrazione, niente used.q4exp.
ARCH="$(python3 tools/gguf_dump.py "$MODEL" 2>/dev/null | grep -m1 'general.architecture' | awk '{print $NF}')"
if [ "$ARCH" = "qwen35moe" ]; then
  echo "arch=qwen35moe (Qwen3.6): skip calibrazione esperti (forward all-in-VRAM, niente host-spill)"
  unset Q4_EXPERT_LIST Q4_EXPERT_VRAM_PCT Q4_PROMOTE_EVERY
  # Tool di debug one-shot (niente riuso/ckpt/MTP/streaming) per isolare bug del forward:
  echo "debug tool: ./build_cuda/q4_serve_q36 $MODEL --ctx $CTX --max 64 --temp 0.7 \"prompt\""
else
  # Prefer the GPU-resident forward (q4_experts_cuda --gpu) when the CUDA build is available;
  # routing is identical to the CPU path, so the list is the same. Fall back to CPU q4_experts.
  CAL="calib.txt"
  [ -n "$PROMPTS" ] && CAL="--prompts $PROMPTS" || CAL="--stdin"
  if [ "$HAVE_GPU" = "1" ] && [ -f build_cuda/q4_experts_cuda ]; then
    printf '%s\n' "$PROMPT" | ./build_cuda/q4_experts_cuda "$MODEL" "$LIST" --ctx "$CTX" --topk 16  --gpu --prompts $CAL
  else
    printf '%s\n' "$PROMPT" | ./build/q4_experts "$MODEL" "$LIST" --ctx "$CTX" --topk 16 --prompts $CAL
  fi
  [ -f "$LIST" ] || { echo "ERRORE: experts list not produced"; exit 1; }
fi

echo
# CLI overrides win over the conf.
[ -n "$HOST" ] && export HOST
[ -n "$PORT" ] && export PORT
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-4332}"

# --spec: daemon speculative multi-token (gestione separata dal daemon standard).
if [ "$SPEC" = "1" ]; then
  export Q4_SERVE_BIN=./build_cuda/q4_serve_spec_cuda
  export Q4_MTP_GPU=1
  [ -f "$Q4_SERVE_BIN" ] || { echo "ERRORE: $Q4_SERVE_BIN non trovato (build fallita?)"; exit 2; }
  echo "spec: daemon=$Q4_SERVE_BIN Q4_SPEC_N=${Q4_SPEC_N:-4}"
fi

echo "env: $(env | grep -oE '^Q4_[A-Z_]+' | sort | tr '\n' ' ')"
echo "prefill/ring env:"
echo "  Q4_PF_RING=${Q4_PF_RING:-0} (slots, 0=disattiva)"
echo "  Q4_PF_RING_BUDGET=${Q4_PF_RING_BUDGET:-512} (MB)"
echo "  Q4_PF_STREAM_MIN=${Q4_PF_STREAM_MIN:-1024} (floor token)"
echo "  Q4_PREFILL_CHUNK=${Q4_PREFILL_CHUNK:-256} (chunk size)"
echo "  Q4_PF_PROF=${Q4_PF_PROF:-0} (profiling)"
echo "  Q4_PF_GEMM=${Q4_PF_GEMM:-1} (GEMM batch)"
echo "  Q4_PF_MOE=${Q4_PF_MOE:-1} (MoE grouped)"
echo "  Q4_MODEL=${Q4_MODEL:-1} (QWEN MODEL USED"
echo "uvicorn server.app:app --host $HOST --port $PORT"
uvicorn server.app:app --host "$HOST" --port "$PORT" --reload 
