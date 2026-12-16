#!/usr/bin/env bash
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
# repro_promote.sh - reproduce the crash of the two-turn promote run with the EXACT
# environment dumped by the engine in engine.log (42 Q4_* vars), so the fault is
# reproducible under gdb. Usage: bash tools/repro_promote.sh [--gdb]
set -u
cd "$(dirname "$0")/.."

BIN=./build_cuda/q4_serve_cuda
MODEL="${MODEL:-models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}"

# env exactly as logged in engine.log (run 2/3)
export Q4_ADAPTIVE=1
export Q4_ADAPTIVE_CONF=src/adaptive_runtime/adaptive_runtime.conf
export Q4_BATCH_PREFILL=1 Q4_CKPT_EVERY=4096 Q4_CKPT_MB=4096 Q4_CTX=136000
export Q4_DBG_RES=0 Q4_DEBUG_LAYER32=0 Q4_DENSE_ON_RAM=0
export Q4_EXPERT_LIST=used.q4exp Q4_EXPERT_VRAM_PCT=99
export Q4_FUSE=1 Q4_GPU=1 Q4_GRAPH=1 Q4_GRAPH_MARGIN_MB=1024
export Q4_KV_HOST=0 Q4_KV_Q8=1 Q4_MMAP=0 Q4_MTP_GPU=1
export Q4_MV_MINBLK=0 Q4_NANCHECK=0 Q4_NL_THRESH=16
export Q4_PF_ATT=1 Q4_PF_DN=1 Q4_PF_GEMM=1 Q4_PF_GEMM_DIAG=0
export Q4_PF_HC=1 Q4_PF_MOE=1 Q4_PF_PROF=1 Q4_PF_RING=28
export Q4_PF_RING_BUDGET=0 Q4_PF_STREAM_MIN=0 Q4_PREFILL_BLOCK=0
export Q4_PREFILL_CHUNK=1024 Q4_PROMOTE_EVERY=4096 Q4_PROMOTE_PATH=repro.q4exp
export Q4_QSA=1 Q4_VRAM_MARGIN_MB=256

python3 - << 'PY'
import glob, json
text = "".join(open(f, encoding="utf-8", errors="ignore").read()
               for f in sorted(glob.glob("src/qwen/4/CUDA/*.cu")))[:120000]
q = "Explain in one short sentence what this C++/CUDA file implements.\n"
with open("repro_req.jsonl", "w", encoding="utf-8") as out:
    for turn in ("Primo turno.\n", "Secondo turno.\n"):
        req = {"prompt": "<|im_start|>user\n" + turn + text + q + "<|im_end|>\n<|im_start|>assistant\n",
               "max_tokens": 64, "temperature": 0.7, "seed": 1}
        out.write(json.dumps(req, ensure_ascii=False) + "\n")
PY

if [ "${1:-}" = "--gdb" ]; then
  gdb -q -batch -ex run -ex "bt 25" -ex "info registers rip" \
      --args "$BIN" "$MODEL" --gpu-full --mtp --kv-q8 --ctx 136000 --expert-list used.q4exp \
      < repro_req.jsonl > repro_out.jsonl 2> repro_gdb.log
else
  "$BIN" "$MODEL" --gpu-full --mtp --kv-q8 --ctx 136000 --expert-list used.q4exp \
      < repro_req.jsonl > repro_out.jsonl 2> repro_run.log
fi
rc=$?
echo "rc=$rc"
tail -n 12 "${2:-repro_run.log}" 2>/dev/null || true
