# Sevente LLM

Engine C++17/CUDA da zero per Qwen4-35B-A3B (GGUF Unsloth UD-Q4_K_XL). Stato: **Fase 3 (forward CPU di riferimento) scritta e verificata su mini-modello; da validare sul modello reale**.

| File | Cosa fa | Stato |
|---|---|---|
| `src/gguf.*` | parser GGUF v3, multi-shard, mmap | provato su GGUF finto con le shape reali |
| `src/model.*` | iperparametri + mappa di tutti i 912 tensori con controllo di nome, shape, tipo | idem |
| `tools/gguf_check.cpp` | valida il file e stampa il piano memoria con le dimensioni REALI degli esperti | |
| `src/dequant.*` | dequantizzazione CPU Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL/BF16/F16/F32 | identica a gguf-py (errore 0) |
| `src/ops.*` | rmsnorm, l2norm, softmax, matvec quantizzato (OpenMP), RoPE | |
| `src/forward_cpu.*` | forward FP32 un token alla volta: HC, DeltaNet, full attention, MoE, PLE, logits | = numpy a 1e-6 sul mini-modello |
| `src/tokenizer.*` | tokenizer + detokenizer da GGUF: BPE GPT-2 byte-level (Ġ=space, byte-fallback sui 256 byte, NO `<0xNN>`), regex pre-tokenizer GPT-2, special `<\|...\|>` | round-trip 0 fails sul GGUF reale; id "hello"=14556 |
| `src/ops_cuda.*` | kernel CUDA (RTX 4090 / CC 8.9): matvec dequantizate on-the-fly (F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL), block-per-row + warp reduce | = CPU matvec a 1e-7 sul GGUF reale (0 fails, 8 dtype) |
| `src/forward_cuda.*` + `src/cuda_rt.h` | forward GPU RESIDENTE (`--gpu-full`): 21 kernel, routing MoE sul device, un solo sync per token; esperti in VRAM o host pinned zero-copy | emulato = numpy a 1.8e-6, compila per sm_89 (clang+ptxas); **da provare su GPU vera** |
| `src/cuda_emu.h` + `tests/test_gpu_forward.cpp` | emulatore CPU dei kernel + test (8 dtype vs CPU, forward vs numpy) | |
| `src/forward_cuda.*` (QSA) + `src/forward_cpu.*` (QSA) + `tests/test_qsa_indexer.cpp` | indexer QSA stage 1: kerneli CUDA `k_idx_q`/`k_idx_pool`/`k_idx_score` (`Q4_QSA=1`) + oracolo CPU `qsa_indexer`; test = score CPU==GPU (3.1e-6) | side path: attention e mai densa, ctx <= 2048 unchanged |
| `src/engine.h` | adattatore CPU / GPU-full per `run_cpu` e `q4_serve` | |
| `tools/run_cpu.cpp` | inferenza su `--prompt` text (via tokenizer) ou id (`--ids`); `--detok` stampat i generated token su text; `--trace` registra routing | coherent sentence sul GGUF reale |
| `tests/gen_mini_model.py` + `tests/test_forward.cpp` | mini-modello GGUF casuale + riferimento numpy indipendente | |
| `ref/FORMULE.md` | formule del forward lette da `qwen4exp.cpp` di llama.cpp | da confermare numericamente |
| `tests/make_fake_gguf.py` | genera due shard finti sparsi (nessuno spazio reale) | |

## Build (senza CUDA, per ora)
```bash
g++ -std=c++17 -O2 -Wall -Wextra -o gguf_check tools/gguf_check.cpp src/gguf.cpp src/model.cpp
./gguf_check /percorso/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 17
```
Oppure `cmake -S . -B build && cmake --build build -j`.
Il secondo argomento sono i GB di VRAM per gli esperti. Copia prima i due shard su ext4/xfs, non su NTFS.

## Test
```bash
python3 tests/gen_mini_model.py /tmp/mini
g++ -std=c++14 -O2 -fopenmp -o test_forward tests/test_forward.cpp src/forward_cpu.cpp src/ops.cpp src/dequant.cpp src/model.cpp src/gguf.cpp
./test_forward /tmp/mini
```

## Inferenza di riferimento sul modello reale (lenta: CPU, FP32)
```bash
g++ -std=c++14 -O3 -march=native -fopenmp -o run_cpu tools/run_cpu.cpp src/forward_cpu.cpp src/ops.cpp src/dequant.cpp src/model.cpp src/gguf.cpp
./run_cpu models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ids 1,2,3 --n 8 --trace /tmp/tr --debug
python3 tools/trace_to_npz.py /tmp/tr 40 8     # -> /tmp/tr.npz per expert_policy_sim.py
```

## Prompt di TEXT (tokenizer + detokenizer)
```bash
./build/run_cpu models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --prompt "The capital of France is" --n 8 --detok
# -> gen (text):  Paris. The capital of France is not   (coherent)
./build/test_tokenizer models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   # round-trip, 0 fails
```

## Build CUDA (Fase 4: kernel RTX 4090 / CC 8.9)
NOTE: `/usr/bin/nvcc` is a wrapper that needs `$CUDAVER` set (empty -> tries `/usr/local/cuda-/bin/nvcc`).
Point CMake at the real toolkit, and wipe any stale `build_cuda` cache from another workspace:
```bash
rm -rf build_cuda
cmake -S . -B build_cuda -DQ4_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```
(Or `export CUDAVER=13.1` so the wrapper resolves; then plain `-DQ4_CUDA=ON` works.)
```bash
cmake --build build_cuda --target test_cuda_matvec -j
./build_cuda/test_cuda_matvec models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
# -> 8 dtype GPU matvec == CPU a 1e-7 (0 fails)

# full inference with matvec on GPU (--gpu): SAME forward, weights streamed from mmap
cmake --build build_cuda --target run_cpu_cuda -j
./build_cuda/run_cpu_cuda models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --prompt "The capital of France is" --n 8 --detok --gpu
# -> gen (text):  Paris. The capital of France is not   (== CPU, top-5 identical)
```

## MTP speculative decoding (`--mtp`)
The model ships an MTP draft block (`nextn_predict_layers>=1`, block `il=n_layer`). `q4_serve --mtp`
runs MTP-1 speculation (greedy): trunk proposes `t0`, the draft block proposes `t1` from the trunk
residual, the trunk verifies `t0`; if `t0`'s own top-1 equals `t1` we accept both. The draft KV cache
is kept aligned with the accepted prefix (warmed during prefill). Correct by construction: output is
identical to plain greedy decode, only faster when the draft agrees. Falls back to plain decode if the
GGUF has no MTP block or `temperature>0`.
```bash
./build_cuda/q4_serve_cuda models/.../...-00001-of-00002.gguf --gpu --mtp
```

## GPU throughput (sync collapse)
`ops_cuda.cu` resident path now launches ALL rows of a tensor in ONE kernel (grid=nrows) and does a
SINGLE D2H copy, instead of one launch+sync per 192MB tile. The per-tile device sync was the dominant
decode cost (~2560 syncs/token). Streaming fallback still tiles (weights not resident).

## VRAM-max (resident weight cache, strategy A)
`ops_cuda.cu` now pins weights **compressed** on the GPU (kernel dequantizes on the fly) under a byte budget,
so the H2D weight copy is skipped on a cache hit. Tier 0 (shared expert, norms, attention, output proj) = always
pinned; Tier 1 (the 256 MoE experts) = pinned on demand, LRU-evicted.
```bash
Q4_VRAM_PIN_GB=20 ./build_cuda/q4_serve_cuda models/.../...-00001-of-00002.gguf --gpu   # cap pinned bytes
# unset Q4_VRAM_PIN_GB -> auto: cudaMemGetInfo free minus 1 MB margin
```
Model 36 GB > 23 GB VRAM: not all weights fit; tier-0 + as many hot experts as fit stay resident, the rest stream.
Tune `Q4_VRAM_PIN_GB` to fill VRAM without OOM (start ~20, watch `nvidia-smi`).
```
NOTE: model 36 GB > 23 GB VRAM -> full forward su GPU NO fit. Fase 4 = kerneli correct +
validated vs CPU; full GPU forward serve expert streaming (upload 1 expert at a time) ou
quantizate su GPU.

## Forward GPU residente (`--gpu-full`)
Il percorso `--gpu` offloada solo le matvec (H2D + kernel + D2H + sync a ogni chiamata). `--gpu-full` tiene tutto sul device:
residua HC, DeltaNet (stato 128x128 per head), KV cache, PLE, router MoE (softmax + top-8 + pesi) e proiezione finale.
Unico sync per token = copia dei logits. Pesi non-esperti (~2.5 GB) in VRAM; esperti: i primi N layer in VRAM, gli altri
in memoria host **pinned e mappata**, letta dai kernel via PCIe (nessuna copia, nessun sync: gli indici degli esperti
non tornano mai all'host). N dipende dalla VRAM libera (override: `--expert-vram-gb X`; il margine lasciato libero e' 700 MB, regolabile con `Q4_VRAM_MARGIN_MB`).
```bash
cmake -S . -B build_cuda -DQ4_CUDA=ON && cmake --build build_cuda --target test_gpu_forward run_cpu_cuda q4_serve_cuda -j
# 1) test numerico sulla GPU vera (mini-modello + 8 dtype): atteso OK, errore ~1e-6
python3 tests/gen_mini_model.py /tmp/mini && python3 tools/gen_dequant_ref.py /tmp/dq
./build_cuda/test_gpu_forward /tmp/mini /tmp/dq
# 2) modello reale: stessi id => stessi top-5 del percorso CPU
./build_cuda/run_cpu_cuda models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --prompt "The capital of France is" --n 8 --detok --gpu-full
# 3) server
./build_cuda/q4_serve_cuda models/.../...-00001-of-00002.gguf --gpu-full --expert-vram-gb 17
```
Limiti: niente MTP con `--gpu-full` (il draft block gira solo su CpuForward); contesto <= 2048 (attention densa, come la CPU).
NOTE: `Q4_MTP_GPU=1` abilita the MTP draft block ON the GPU (works WITH `--gpu-full`); the "niente MTP"
above applies only to the plain `--mtp` CPU path. With `Q4_MTP_GPU=1` the draft KV cache lives on the device.

## QSA indexer (stage 1: raw key + pooled key + score)
The QSA indexer selects blocks of `compress_ratio`=`kpool`=4 tokens (max `top_k/kpool`=512 blocks + the
incomplete tail). For context <= 2048 the selection covers everything, so DENSE attention is equivalent
(see `ref/FORMULE.md` §4). Beyond 2048 the indexer is required; it is NOT implemented yet.
Stage 1 computes the indexer as a SIDE path (raw key + pooled key + score) WITHOUT changing the attention:
- GPU: `k_idx_q` / `k_idx_pool` / `k_idx_score` in `src/forward_cuda.cu`, gated by `Q4_QSA=1` (direct exec only).
- CPU oracle: `qsa_indexer` in `src/forward_cpu.cpp` (always computed), getter `qsa_get_score`.
- Test: `tests/test_qsa_indexer.cpp` -> score CPU==GPU (3.1e-6) and the side path never breaks the dense forward.
Semantica letta da `ref/qwen4exp.cpp` `build_qsa_sel`: pooling PRECEDE norm e rope; the pooled key is
rotated to the position of the FIRST member of the block. Still pending: `k_idx_topk` -> `sel_idx`, then
`k_attn_sparse` (two-pass/split-K, no O(pos) shared) to lift the 2048 ceiling, then batched prefill.
Roadmap + memory numbers (KV Q8 ~10.4 KB/token, indexer cache ~1.6-10 GB at 1M): see `plans/qsa-indexer-plan.md`.
Senza GPU i kernel si provano con l'emulatore: `cmake --build build --target test_gpu_forward_emu && ./build/test_gpu_forward_emu /tmp/mini /tmp/dq`
(oppure `sh tests/emu_build.sh /tmp/mini /tmp/dq`). L'emulatore verifica indici, riduzioni e barriere, non le prestazioni.

## Server OpenAI-compatible (FastAPI)
`tools/q4_serve.cpp` = daemon del motor: loada la modell ONE time, loop su JSON-lines stdin/stdout.
`server/app.py` = FastAPI proxy OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`).

```bash
# 1) build engine daemon
cmake -S . -B build && cmake --build build --target q4_serve -j
# (GPU variant: cmake -S . -B build_cuda -DQ4_CUDA=ON && cmake --build build_cuda --target q4_serve_cuda -j)

# 2) install deps
pip install -r server/requirements.txt

# 3) start server (daemon stays resident, model loaded once)
Q4_MODEL=models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
Q4_SERVE_BIN=./build/q4_serve Q4_MODEL_ID=qwen4-35b \
uvicorn server.app:app --host 0.0.0.0 --port 8000

# 3b) GPU-full + promote ONLY the calibrated experts in VRAM (needs the CUDA build)
# first generate the list once (CPU):
cmake --build build --target q4_experts -j
./build/q4_experts "$Q4_MODEL" used.q4exp --ctx 2048 --prompts calib.txt
# then serve with --gpu-full --expert-list:
Q4_MODEL=models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
Q4_SERVE_BIN=./build_cuda/q4_serve_cuda Q4_GPU=1 Q4_EXPERT_LIST=used.q4exp \
Q4_MODEL_ID=qwen4-35b \
uvicorn server.app:app --host 0.0.0.0 --port 8000
# optional hard VRAM cap for the promoted experts: Q4_EXPERT_VRAM_GB=10 (omit = auto free-minus-margin)

# 4) call like OpenAI
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"temperature":0}'
```
NOTE: chat template `<|im_start|>role\n...<|im_end|>` is a fallback; if the GGUF ships `tokenizer.chat_template`, use it.

### Server logs
The engine daemon's stderr is captured so crashes are visible. Set `Q4_LOG=/tmp/q4.log` to write it to a file;
otherwise it inherits into the uvicorn log. On any daemon failure the response `content` carries
`ERR: ... | log tail: <real cause>` (e.g. `architettura strata-ple, atteso qwen4exp` = wrong GGUF arch).
```bash
Q4_LOG=/tmp/q4.log Q4_MODEL=... Q4_SERVE_BIN=... uvicorn server.app:app --host 0.0.0.0 --port 8000
tail -f /tmp/q4.log    # watch the engine
```

### Chat frontend (pure HTML/CSS/JS, served by FastAPI)
`server/static/index.html` = zero-dependency chat UI (dark theme, streaming-style cursor, temp/max controls).
FastAPI serves it at `/` (and `/static/{name}`). Open the browser on the server URL:
```bash
# after starting uvicorn as above
xdg-open http://localhost:8000/    # or any browser
```
The page POSTs to `/v1/chat/completions` (same-origin, no CORS needed).

## Prossimo passo
QSA indexer beyond stage 1 (see `plans/qsa-indexer-plan.md`): `k_idx_topk` -> `sel_idx`, then `k_attn_sparse`
(two-pass/split-K, no O(pos) shared) to lift the 2048 ceiling, then batched prefill (3-6h -> minutes for 1M).
Memory for 1M: KV Q8 ~10.4 GB + indexer cache ~1.6-10 GB -> competes with the experts; use `--kv-q8` +
`--kv-host`/`--expert-list` rebalancing. Also: read GGUF `attention.indexer.types` to know which full layers
have a "shared" indexer (reuse `last_top_k`) before computing one per layer.
