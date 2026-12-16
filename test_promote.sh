#!/usr/bin/env bash
# Test a due turni del promote. Non serve il server: lancia direttamente il motore.
# Variabili copiate da engine.log. Uso: bash test_promote.sh [cartella del repo]
set -eu
cd "${1:-/home/albus/workspaces/sevente}"
if pgrep -x q4_serve_cuda >/dev/null; then echo "q4_serve_cuda è già acceso: ferma il server (serve la VRAM)"; exit 1; fi

BIN=./build_cuda/q4_serve_cuda
# default Q3_K_XL: the ONLY UD file with IQ4_XS (type 23) expert weights (layers 24-39).
# Q4_K_XL has zero type-23 tensors, so it cannot exercise the case-23 kernel path.
MODEL="${MODEL:-models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}"

export Q4_ADAPTIVE=0 Q4_BATCH_PREFILL=1 Q4_CKPT_EVERY=4096 Q4_CTX=126000 Q4_DENSE_ON_RAM=0
export Q4_EXPERT_LIST=used.q4exp Q4_EXPERT_VRAM_GB=40 Q4_EXPERT_VRAM_PCT=99
export Q4_FUSE=1 Q4_GPU=1 Q4_GRAPH=1 Q4_KV_HOST=0 Q4_KV_Q8=1 Q4_MMAP=0 Q4_MTP_GPU=1
export Q4_PF_MOE=1 Q4_PF_PROF=1 Q4_PREFILL_CHUNK=1024 Q4_QSA=1
# il promote scrive su un file a parte: used.q4exp non viene toccato
export Q4_PROMOTE_EVERY=4096 Q4_PROMOTE_PATH=test_promote.q4exp

# due prompt lunghi diversi fin dall'inizio: nessun riuso, prefill completo in entrambi.
# temperature > 0: con MTP attivo e temperature 0 il prefill andrebbe token per token.
python3 - << 'PY'
import glob, json
text = "".join(open(f, encoding="utf-8", errors="ignore").read()
               for f in sorted(glob.glob("src/qwen/4/CUDA/*.cu")))[:120000]
# chat template <|im_start|>...<|im_end|>: the model is instruction-tuned, raw code
# without a question makes it ramble/repeat even when the forward is correct.
q = "Explain in one short sentence what this C++/CUDA file implements.\n"
with open("test_req.jsonl", "w", encoding="utf-8") as out:
    for turn in ("Primo turno.\n", "Secondo turno.\n"):
        req = {"prompt": "<|im_start|>user\n" + turn + text + q + "<|im_end|>\n<|im_start|>assistant\n",
               "max_tokens": 64, "temperature": 0.7, "seed": 1}
        out.write(json.dumps(req, ensure_ascii=False) + "\n")
PY

echo "In corso, ci vogliono alcuni minuti (per seguirlo: tail -f test_promote.log)"
"$BIN" "$MODEL" --gpu-full --mtp --kv-q8 --ctx 126000 --expert-list used.q4exp \
    < test_req.jsonl > test_out.jsonl 2> test_promote.log \
    || { echo "il motore è uscito con un errore:"; tail -n 20 test_promote.log; exit 1; }

echo "=== risultato ==="
grep -E '\[gpu-full\] pesi|\[promote\]|\[prefix\]|prefill\] done' test_promote.log
echo "=== generated text (must be coherent, no repetition loop) ==="
python3 - << 'PY'
import json
for i, l in enumerate(open("test_out.jsonl")):
    try: d = json.loads(l)
    except Exception: continue
    print(f"--- turn {i}: {d.get('tokens')} tok, finish={d.get('finish_reason')}")
    print(d.get("text", "")[:400])
PY