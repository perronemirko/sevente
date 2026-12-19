# Sevente LLM

Engine C++14/17 + CUDA da zero per **Qwen4-35B-A3B** (GGUF Unsloth UD-Q4_K_XL: MoE 256 esperti, ibrido DeltaNet + full attention, HC, PLE, blocco MTP). Target GPU: **RTX 4090 (sm_89 / Ada, CC 8.9)**.

Stato: forward CPU di riferimento verificato (= numpy a 1e-6); forward GPU residente validato sul GGUF reale (stessi top-5 del percorso CPU); MTP speculative decoding (CPU e GPU); QSA indexer stages 1-5 (indexer + top-k selection + sparse attention); server OpenAI-compatible; adaptive runtime. **ctx 2048 e' NO mai lae lae ceiling**: lae real lae e' lae cross-over densa/sparse at `kSelMax`=2052 ([`forward_cuda_kernels.h`](src/qwen/4/CUDA/forward_cuda_kernels.h:180)); above it the cost is CONSTANT in ctx and the only real ceiling is VRAM, measured by the ctor preflight. Prossimo passo: sparse prefill + `attention.indexer.types` (shared indexer), see [`qsa-indexer-plan.md`](plans/qsa-indexer-plan.md).

## Architettura

```
client (curl / server/static/index.html)
   |  HTTP OpenAI-compatible
server/app.py  (FastAPI proxy, zero inferenza)
   |  JSON-lines su stdin/stdout (processo figlio)
tools/q4_serve.cpp  (daemon: load 1 volta, sampling, cancel, streaming)
   |
src/engine.h  (Engine: adattatore CpuForward <-> GpuForward)
   |                          |
src/forward_cpu.cpp      src/CUDA/ (GpuForward, --gpu-full)
(oracolo FP32)           kernels + orchestrazione + prefill batched
   |                          |
q4core: gguf / model / dequant / ops / tokenizer   ops_cuda.cu (matvec + cache VRAM)
```

- **`src/engine.h`** — stessa interfaccia (`step`, `prefill`, `mtp_step`, `save_state/restore_state`) per CPU e GPU-full; usato da `run_cpu` e `q4_serve`.
- **`src/CUDA/`** — forward GPU residente diviso in 4 TU (vedi `plans/forward-cuda-split.md`): `forward_cuda_kernels.cu` (kernel namespace `gk`), `forward_cuda_orchestration.cu` (metodi `Impl`), `forward_cuda_prefill.cu` (prefill batched), `forward_cuda.cu` (thin: ctor/step/MTP).
- **`src/adaptive_runtime/`** — libreria `q4adaptive` (C++17, indipendente da CUDA): profiler hardware, memory planner, scheduler PCIe, checkpoint manager; configurata da `adaptive_runtime.conf`, linkata in `q4_serve` e `q4_serve_cuda`. Integrata nel daemon: config + hardware profile + memory plan + admission control PCIe sui checkpoint + persistenza checkpoint su disco (vedi sezione "Adaptive runtime").
- **`server/app.py`** — proxy FastAPI OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`); fa spawn del daemon e fa da ponte HTTP <-> JSON-lines. Tutta la config via env `Q4_*` (vedi tabella sotto).
- **`tools/q4_serve.cpp`** — daemon del motore: JSON-lines su stdin/stdout, sampling (top_k/top_p/min_p/penalties), cancel, streaming, MTP, expert promotion runtime.

## Componenti

| File | Cosa fa | Stato |
|---|---|---|
| `src/gguf.*` | parser GGUF v3, multi-shard, mmap | provato su GGUF finto con le shape reali |
| `src/model.*` | iperparametri + mappa di tutti i 912 tensori con controllo di nome, shape, tipo | idem |
| `tools/gguf_check.cpp` | valida il file e stampa il piano memoria con le dimensioni REALI degli esperti | |
| `src/dequant.*` | dequantizzazione CPU Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/BF16/F16/F32 | identica a gguf-py (errore 0, 10 dtype) |
| `src/ops.*` | rmsnorm, l2norm, softmax, matvec quantizzato (OpenMP), RoPE | |
| `src/forward_cpu.*` | forward FP32 un token alla volta: HC, DeltaNet, full attention, MoE, PLE, logits, MTP, oracolo QSA | = numpy a 1e-6 sul mini-modello |
| `src/tokenizer.*` | tokenizer + detokenizer da GGUF: BPE GPT-2 byte-level (Ġ=space, byte-fallback sui 256 byte, NO `<0xNN>`), regex pre-tokenizer GPT-2, special `<\|...\|>` | round-trip 0 fails sul GGUF reale; id "hello"=14556 |
| `src/ops_cuda.*` | kernel CUDA (RTX 4090 / CC 8.9): matvec dequantizate on-the-fly (F32/F16/BF16/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS), block-per-row + warp reduce; cache pesi compressi in VRAM (tier 0 sempre pin, tier 1 esperti LRU) | = CPU matvec a 1e-7 sul GGUF reale (0 fails, 11 dtype) |
| `src/CUDA/` + `src/cuda_rt.h` | forward GPU RESIDENTE (`--gpu-full`): routing MoE sul device, un solo sync per token; esperti in VRAM o host pinned zero-copy; prefill batched (GEMM a tile); CUDA graph per bucket di pos; MTP sul device (`Q4_MTP_GPU=1`) | emulato = numpy a 1.8e-6; validato su GPU vera (stessi top-5 del CPU) |
| `src/cuda_emu.h` + `tests/test_gpu_forward.cpp` | emulatore CPU dei kernel + test (8 dtype vs CPU, forward vs numpy, MTP GPU) | |
| QSA indexer (stage 1-5) | kerneli CUDA `k_idx_q`/`k_idx_pool`/`k_idx_score` + `k_idx_topk`/`k_sel_expand`/`k_attn_sparse(_q8)` (`Q4_QSA=1`, direct exec) + oracolo CPU `qsa_indexer`; test = score CPU==GPU (3.1e-6) | stage 1 = side path (attention densa); stage 4/5 = sparse attention, live ONLY siem `pos+1 > kSelMax=2052` AND `Q4_GRAPH=0`; ctx ceiling = VRAM, not 2048 |
| `src/engine.h` | adattatore CPU / GPU-full per `run_cpu` e `q4_serve` | |
| `src/expert_list.h` | lista binaria per-layer degli esperti realmente usati (formato `Q4EXPL`), letta da GpuForward all'avvio | |
| `src/adaptive_runtime/` | profiler HW + memory planner + PCIe scheduler + checkpoint manager (`q4adaptive`, C++17); integrato nel daemon (config, memory plan, PCIe admission, checkpoint su disco) | testato (`tests/test_adaptive_runtime.cpp`) + integrato in `q4_serve` |
| `tools/run_cpu.cpp` | inferenza su `--prompt` text (via tokenizer) o id (`--ids`); `--detok`, `--trace`, `--gpu`, `--gpu-full`, `--mtp` | coherent sentence sul GGUF reale |
| `tools/q4_serve.cpp` | daemon JSON-lines: sampling, cancel, streaming, MTP, expert promotion runtime (`Q4_PROMOTE_EVERY`), adaptive runtime (memory plan, PCIe scheduler, checkpoint persistence) | |
| `tools/q4_experts.cpp` | calibrazione: produce `used.q4exp` (esperti usati per layer) dai prompt di `calib.txt` | |
| `tests/gen_mini_model.py` + `tests/test_forward.cpp` | mini-modello GGUF casuale + riferimento numpy indipendente | |
| `ref/FORMULE.md` | formule del forward lette da `qwen4exp.cpp` di llama.cpp | da confermare numericamente |
| `tests/make_fake_gguf.py` | genera due shard finti sparsi (nessuno spazio reale) | |
| `bench.sh` / `bench_flags.sh` | benchmark throughput + profili ncu dei kernel matvec/MoE | |
| `make_89.sh` + `serve_89.conf` | build sm_89 ottimizzata (`-O3 --ptxas-options=-O3`) + avvio server con env da conf | |
| `serve_experts.sh` | "does everything": build CPU+GPU, calibra experts list, serve `--gpu-full --expert-list` | |

## Sorgami safetensors (HF)

The engine reads ONLY GGUF (mmap + quant layout). The HF repo https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main
publishes **safetensors BF16** (sharded). Path: convert ONCE with `tools/safetensors_to_gguf.py` -> sidecar `.gguf`.
Auto-detect: `run_cpu`, `q4_serve`, `q4_experts`, `gguf_check` accept a `.safetensors` file or a directory;
they run the converter and cache the sidecar `<base>-q4.gguf` (reused if newer than the source).

```bash
# 1) download the HF repo (huggingface-cli) then convert once
huggingface-cli download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B
python3 tools/safetensors_to_gguf.py models/Qwen4-35B-A3B models/Qwen4-35B-A3B-q4.gguf \
    --config models/Qwen4-35B-A3B/config.json --tokenizer models/Qwen4-35B-A3B/tokenizer.json --qtype bf16
# 2) then use the GGUF as usual (or pass the safetensors dir: auto-detect does the same)
./build_cuda/q4_serve_cuda models/Qwen4-35B-A3B-q4.gguf --gpu-full
```

- `--qtype bf16` = native (no quantization error, ~70 GB file); `--qtype q8_0` = quantized (smaller,
  the engine dequantizes on-the-fly; Q4_K/Q5_K/Q6_K/IQ4_NL not emitted by the converter — for those use the
  Unsloth GGUF). Norms/bias/router stay F32 (the loader requires it).
- The converter maps HF names (`model.layers.N.*`) -> GGUF (`blk.N.*`) and reads hparams from `config.json`
  via an alias table; if the repo changes names, pass `--name-map map.json` (exact or `re:` regex keys).
- Test path: `tests/make_fake_safetensors.py <dir>` (mini safetensors + config + tokenizer) -> converter -> `gguf_check`.

## Quickstart (RTX 4090)

```bash
# build sm_89 + calibrazione experts + avvio server (env da serve_89.conf)
./make_89.sh                      # oppure: ./make_89.sh --no-build --port 4332
# "does everything" (build + calibrazione experts + serve --gpu-full):
./serve_experts.sh "The capital of France is" --ctx 2048 --n 16
# poi: xdg-open http://127.0.0.1:4332/   (chat UI in server/static/)
```

## Build (senza CUDA)
```bash
g++ -std=c++14 -O2 -Wall -Wextra -o gguf_check tools/gguf_check.cpp src/gguf.cpp src/model.cpp
./gguf_check /percorso/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 17
```
Oppure `cmake -S . -B build && cmake --build build -j`.
Il secondo argomento sono i GB di VRAM per gli esperti. Copia prima i due shard su ext4/xfs, non su NTFS.

## Test
```bash
python3 tests/gen_mini_model.py /tmp/mini
g++ -std=c++14 -O2 -fopenmp -o test_forward tests/test_forward.cpp src/forward_cpu.cpp src/ops.cpp src/dequant.cpp src/model.cpp src/gguf.cpp
./test_forward /tmp/mini
# kernel CUDA senza GPU (emulatore):
cmake --build build --target test_gpu_forward_emu && ./build/test_gpu_forward_emu /tmp/mini /tmp/dq
# (oppure sh tests/emu_build.sh /tmp/mini /tmp/dq)
ctest --test-dir build    # test_adaptive_runtime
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

## Build CUDA (kernel RTX 4090 / CC 8.9)
NOTE: `/usr/bin/nvcc` e' un wrapper che richiede `$CUDAVER` impostato (vuoto -> cerca `/usr/local/cuda-/bin/nvcc`).
Punta CMake al toolkit reale e cancella eventuali cache `build_cuda` stale di altri workspace:
```bash
rm -rf build_cuda
cmake -S . -B build_cuda -DQ4_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```
(oppure `export CUDAVER=13.1` cosi' il wrapper risolve; allora basta `-DQ4_CUDA=ON`.)
```bash
cmake --build build_cuda --target test_cuda_matvec -j
./build_cuda/test_cuda_matvec models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
# -> 8 dtype GPU matvec == CPU a 1e-7 (0 fails)

# full inference con matvec su GPU (--gpu): STESSO forward, pesi streammati da mmap
cmake --build build_cuda --target run_cpu_cuda -j
./build_cuda/run_cpu_cuda models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --prompt "The capital of France is" --n 8 --detok --gpu
# -> gen (text):  Paris. The capital of France is not   (== CPU, top-5 identici)
```

## MTP speculative decoding (`--mtp`)
Il modello ha un blocco MTP di draft (`nextn_predict_layers>=1`, blocco `il=n_layer`). `q4_serve --mtp`
esegue speculation MTP-1 (greedy): il tronco propone `t0`, il blocco di draft propone `t1` dal residuo
del tronco, il tronco verifica `t0`; se il top-1 di `t0` coincide con `t1` accettiamo entrambi. La KV
cache del draft resta allineata col prefisso accettato (riscaldata durante il prefill). Corretto by
construction: output identico al greedy decode, solo piu' veloce quando il draft coincide. Fallback al
decode normale se il GGUF non ha il blocco MTP o `temperature>0`.
```bash
./build_cuda/q4_serve_cuda models/.../...-00001-of-00002.gguf --gpu --mtp
```
Su GPU-full il draft gira sul device SOLO con `Q4_MTP_GPU=1` (`--mtp` lo imposta da solo); la KV del
draft vive sul device.

## GPU throughput (sync collapse + fuse + graph)
- `ops_cuda.cu` resident path: TUTTE le righe di un tensor in UN kernel (grid=nrows) + UN solo D2H,
  invece di un launch+sync per tile da 192MB. Il sync per-tile era il costo dominante del decode (~2560 sync/token).
- `Q4_FUSE=1`: matvec fuse — fino a 4 matvec indipendenti con lo stesso x e lo stesso K in un solo lancio.
- `Q4_GRAPH=1`: CUDA graph per bucket di pos — replay dell'intero body per-token come UN launch per bucket
  (richiede `Q4_GRAPH_MARGIN_MB` di headroom, default 1024).
- `Q4_PF_GEMM=1` (default): proiezioni batched del prefill via GEMM a tile; `Q4_PF_GEMM=0` = vecchio `k_matvec_batch`.
- `Q4_PREFILL_CHUNK=N`: token per lancio batched nel prefill (default 256).
- Benchmark: `sh bench.sh LABEL` (velocita' + profili ncu di `k_matvec`/`k_moe_*`); `sh bench_flags.sh` confronta `Q4_FUSE`/`Q4_GRAPH`.

## VRAM-max (resident weight cache, strategy A)
`ops_cuda.cu` pinna i pesi **compressi** sulla GPU (il kernel dequantizza on-the-fly) sotto un budget in byte,
cosi' la copia H2D dei pesi si salta su cache hit. Tier 0 (shared expert, norms, attention, output proj) = sempre
pin; Tier 1 (i 256 esperti MoE) = pin on demand, LRU-evicted.
```bash
Q4_VRAM_PIN_GB=20 ./build_cuda/q4_serve_cuda models/.../...-00001-of-00002.gguf --gpu   # cap pinned bytes
# unset Q4_VRAM_PIN_GB -> auto: cudaMemGetInfo free meno 1 MB di margine
```
Modello 36 GB > 23 GB VRAM: non tutti i pesi ci stanno; tier-0 + quanti piu' esperti caldi ci stanno restano
residenti, il resto streamma. Regola `Q4_VRAM_PIN_GB` per riempire la VRAM senza OOM (parti da ~20, osserva `nvidia-smi`).

## Forward GPU residente (`--gpu-full`)
Il percorso `--gpu` offloada solo le matvec (H2D + kernel + D2H + sync a ogni chiamata). `--gpu-full` tiene tutto sul device:
residua HC, DeltaNet (stato 128x128 per head), KV cache, PLE, router MoE (softmax + top-8 + pesi) e proiezione finale.
Unico sync per token = copia dei logits. Pesi non-esperti (~2.5 GB) in VRAM; esperti: i primi N layer in VRAM, gli altri
in memoria host **pinned e mappata**, letta dai kernel via PCIe (nessuna copia, nessun sync: gli indici degli esperti
non tornano mai all'host). N dipende dalla VRAM libera (override: `--expert-vram-pct P`; il margine lasciato libero e' 256 MB, regolabile con `Q4_VRAM_MARGIN_MB`).
```bash
cmake -S . -B build_cuda -DQ4_CUDA=ON && cmake --build build_cuda --target test_gpu_forward run_cpu_cuda q4_serve_cuda -j
# 1) test numerico sulla GPU vera (mini-modello + 8 dtype): atteso OK, errore ~1e-6
python3 tests/gen_mini_model.py /tmp/mini && python3 tools/gen_dequant_ref.py /tmp/dq
./build_cuda/test_gpu_forward /tmp/mini /tmp/dq
# 2) modello reale: stessi id => stessi top-5 del percorso CPU
./build_cuda/run_cpu_cuda models/.../Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --prompt "The capital of France is" --n 8 --detok --gpu-full
# 3) server
./build_cuda/q4_serve_cuda models/.../...-00001-of-00002.gguf --gpu-full --expert-vram-pct 70
```
Limiti: contexto <= 2048 is the CONSERVATIVE default, NOT the engine ceiling. The dense decode attention in
the split build uses FIXED smem (`k_attn_part`/`k_attn_comb`, `kAttnChunk=512`); the old `scap=pos+1` note referred
to `k_attn_decode`, which the split orchestration no longer launches. The QSA cross-over is `kSelMax`=2052, above
which the attention is sparse and CONSTANT-cost (needs `Q4_QSA=1` + `Q4_GRAPH=0`). The real ceiling is VRAM, printed
by the ctor preflight. MTP su GPU-full solo con `Q4_MTP_GPU=1`.

### Placement memoria (RTX 4090 24 GB, modello ~24.7 GB)
- `--expert-list used.q4exp`: promote in VRAM SOLO gli esperti calibrati (da `tools/q4_experts.cpp` su `calib.txt`); gli altri restano in host pinned zero-copy. Cap opzionale: `--expert-vram-pct P` / `Q4_EXPERT_VRAM_PCT`.
- `Q4_PROMOTE_EVERY=N`: promotion runtime — ogni N token serviti, ribilancia esperti VRAM <-> host pinned per conteggio d'uso; riscrive `used.q4exp` (`Q4_PROMOTE_PATH`).
- `Q4_DENSE_ON_RAM=1`: pesi densi del tronco in host pinned RAM (zero-copy PCIe) invece di VRAM; libera VRAM a costo di traffico PCIe. Incompatibile con `--mmap`.
- `Q4_KV_HOST=1`: KV cache in host pinned RAM invece di VRAM.
- `Q4_KV_Q8=1`: KV cache quantizzata Q8 per segment (head_dim): 1 float scale + int8 per elemento, ~3.7x meno memoria, errore trascurabile. Funziona su CPU e GPU.
- `Q4_MMAP=1` (`--mmap`): tutto il modello in VRAM con UN bulk `cudaMemcpyAsync` dopo `cudaHostRegister` del GGUF mappato: load piu' veloce, bypassa expert-list/budget; implica `--gpu-full`, MTP spento.

## Adaptive runtime (memory plan + PCIe scheduler + checkpoint persistence)

`src/adaptive_runtime/` (lib `q4adaptive`, C++17) è integrata nel daemon `q4_serve`/`q4_serve_cuda`.
Documentazione completa (architettura + diagramma Mermaid + use case): [`src/adaptive_runtime/README.md`](src/adaptive_runtime/README.md).

- **Config**: `AdaptiveConfig::load_ini` legge `src/adaptive_runtime/adaptive_runtime.conf` (o `--adaptive-conf FILE` / `Q4_ADAPTIVE_CONF`); override globale con `Q4_ADAPTIVE=0|1`.
- **Hardware profiler**: `HardwareProfiler::probe()` logga OS/arch/RAM/CPU + fingerprint all'avvio.
- **Memory planner**: a startup (solo `--gpu-full`) costruisce un `MemorySnapshot` da `gpu_stats()` + `Engine::stats()` e calcola il piano (`MemoryPlanner::make_plan`): budget expert VRAM, KV e checkpoint pinned; il budget checkpoint (`checkpoint_pinned_budget`) limita `Q4_CKPT_MB`.
- **PCIe scheduler**: admission control D2H sui checkpoint (`PcieScheduler::try_admit`, classe `Checkpoint`); in `observe_only=1` (default) logga le statistiche senza rifiutare. Log periodico ogni `sample_interval_ms`.
- **Checkpoint persistence**: con `persist=1` + `checkpoint_host=1` l'ultimo checkpoint ricorrente (`StateBlob`) è salvato su disco via `CheckpointManager` (scrittura atomica + CRC32, metadata: model_id + fingerprint hardware + token position). Percorso: `Q4_CKPT_FILE` (default `q4_checkpoint.ckpt`).
- **Config unificata `[runtime]`**: la sezione `[runtime]` del conf fornisce i default di TUTTI i knob `Q4_*` del motore. Priorita': **CLI flag > env esplicita > conf `[runtime]` > default** (il daemon applica il conf con `setenv(..., overwrite=0)` prima che il motore legga gli env).

  | Chiave `[runtime]` | Env equivalente | Default | Note |
  |---|---|---|---|
  | `expert_vram_pct` | `Q4_EXPERT_VRAM_PCT` | `-1` | % VRAM totale per esperti (`-1` = auto) |
  | `vram_margin_mb` | `Q4_VRAM_MARGIN_MB` | `256` | headroom VRAM dopo gli esperti |
  | `graph_margin_mb` | `Q4_GRAPH_MARGIN_MB` | `1024` | headroom VRAM per CUDA graph |
  | `vram_pin_gb` | `Q4_VRAM_PIN_GB` | `0` | cap cache pesi pinati in GB (`0` = auto) |
  | `promote_every` / `promote_path` | `Q4_PROMOTE_EVERY` / `Q4_PROMOTE_PATH` | `0` / `used.q4exp` | rebalance esperti ogni N token |
  | `kv_host` / `kv_q8` / `dense_on_ram` | `Q4_KV_HOST` / `Q4_KV_Q8` / `Q4_DENSE_ON_RAM` | `0` | placement KV/dense in host RAM |
  | `fuse` / `graph` / `qsa` / `mtp_gpu` | `Q4_FUSE` / `Q4_GRAPH` / `Q4_QSA` / `Q4_MTP_GPU` | `0` | kernel/forward tuning |
  | `pf_gemm` / `pf_gemm_diag` / `pf_hc` / `pf_dn` / `pf_att` / `pf_moe` / `pf_prof` | `Q4_PF_*` | `1`/`0`/`1`/`1`/`1`/`1`/`0` | prefill batched tuning |
  | `pf_ring` / `pf_ring_budget_mb` / `pf_stream_min` | `Q4_PF_RING` / `Q4_PF_RING_BUDGET` / `Q4_PF_STREAM_MIN` | `0` | expert streaming ring |
  | `prefill_chunk` / `prefill_block` / `batch_prefill` | `Q4_PREFILL_CHUNK` / `Q4_PREFILL_BLOCK` / `Q4_BATCH_PREFILL` | `0`/`0`/`auto` | prefill batching |
  | `ckpt_every` / `ckpt_mb` / `ckpt_file` | `Q4_CKPT_EVERY` / `Q4_CKPT_MB` / `Q4_CKPT_FILE` | `2048`/`2048`/- | checkpoint ricorrenti |
  | `nancheck` / `dbg_res` / `debug_layer32` / `nl_thresh` / `mv_minblk` | `Q4_NANCHECK` / `Q4_DBG_RES` / `Q4_DEBUG_LAYER32` / `Q4_NL_THRESH` / `Q4_MV_MINBLK` | `0`/`0`/`0`/`16`/`0` | debug/kernel tuning |

Genera il profilo per la MACCHINA CORRENTE (probe RAM/CPU/GPU/PCIe via `nvidia-smi` + `/proc/meminfo`):
```bash
./tools/make_adaptive_conf.sh              # scrive src/adaptive_runtime/adaptive_runtime.conf
./tools/make_adaptive_conf.sh --print      # stampa su stdout
./tools/make_adaptive_conf.sh --enforce    # observe_only=0 (il PCIe scheduler rifiuta davvero)
./tools/make_adaptive_conf.sh --no-gpu     # profilo solo-CPU
```
Deriva: `pcie.limit_mbps` da gen×width del link PCIe, `vram_headroom_mb` = 8% della VRAM (floor 256),
`pinned_budget_mb` = 50% della RAM disponibile (clamp 1024..8192), `ckpt_mb` = pinned/2, quote PCIe
esperti/checkpoint 50/50 se VRAM < 16 GB altrimenti 35/65.

```bash
# config custom
Q4_ADAPTIVE=1 Q4_ADAPTIVE_CONF=src/adaptive_runtime/adaptive_runtime.conf \
Q4_CKPT_FILE=/tmp/q4_ckpt.ckpt \
./build_cuda/q4_serve_cuda models/.../...-00001-of-00002.gguf --gpu-full
# log atteso su stderr:
#   [adaptive] loaded config from ... (enabled=1, observe_only=1)
#   [adaptive] hardware: Linux x86_64, RAM: ... GB, CPUs: ...
#   [adaptive] memory plan: VRAM free: ...; expert budget: ...; checkpoint budget: ...
#   [adaptive] PCIe stats: h2d=... MB, d2h=... MB, rejected_h2d=..., rejected_d2h=...
```

### Riferimento completo variabili `Q4_*` (engine) con valori ottimali RTX 4090

Priorita': **CLI flag > env esplicita > conf `[runtime]` > default**. Ogni env ha la sua chiave
nella sezione `[runtime]` di `src/adaptive_runtime/adaptive_runtime.conf` (il daemon la applica con
`setenv(..., overwrite=0)`, quindi l'env esplicita vince sempre). "Ottimale" = valori consigliati
per RTX 4090 24 GB con Qwen4-35B-A3B Q4_K_XL.

| Env | Chiave conf | Default | Ottimale 4090 | A cosa serve |
|---|---|---|---|---|
| `Q4_FUSE` | `fuse` | `0` | `1` | Fonde fino a 4 matvec in un lancio kernel (decode piu' veloce) |
| `Q4_GRAPH` | `graph` | `0` | `1` | CUDA graph per bucket di pos: un solo lancio per token di decode |
| `Q4_QSA` | `qsa` | `0` | `0` | Indexer QSA stage 1-5: side path + top-k selection + sparse attention (`pos+1 > kSelMax=2052`); lae sparse path e' DEAD siem `Q4_GRAPH=1` (gate `qsa_on && !graph_on`) |
| `Q4_MTP_GPU` | `mtp_gpu` | `0` | `1` se il GGUF ha il blocco MTP | MTP draft block su device (speculative decoding) |
| `Q4_VRAM_MARGIN_MB` | `vram_margin_mb` | `256` | `256` | Headroom VRAM lasciato libero dopo gli esperti (contesto/moduli/display) |
| `Q4_GRAPH_MARGIN_MB` | `graph_margin_mb` | `1024` | `1024` | Headroom VRAM per `cudaGraphInstantiate` (serve solo con `Q4_GRAPH=1`) |
| `Q4_VRAM_PIN_GB` | `vram_pin_gb` | `0` | `0` (auto) | Cap della cache pesi pinati in VRAM in GB (`0` = auto) |
| `Q4_EXPERT_VRAM_PCT` | `expert_vram_pct` | `-1` | `-1` (auto) o `70` | % della VRAM totale per gli esperti promote (`-1` = auto free-minus-margin) |
| `Q4_EXPERT_VRAM_GB` | `expert_vram_gb` | `-1` | `-1` (auto) | Cap assoluto in GB per gli esperti (vince su `expert_vram_pct`) |
| `Q4_PROMOTE_EVERY` | `promote_every` | `0` | `4096` | Ribilancia esperti VRAM <-> host pinned ogni N token serviti (`0` = off) |
| `Q4_PROMOTE_PATH` | `promote_path` | `used.q4exp` | `used.q4exp` | Dove riscrivere la lista esperti aggiornata |
| `Q4_KV_HOST` | `kv_host` | `0` | `0` (solo se VRAM stretta) | KV cache in host pinned RAM (zero-copy PCIe): libera VRAM, paga PCIe |
| `Q4_KV_Q8` | `kv_q8` | `0` | `1` | KV cache quantizzata Q8 per segment: ~3.7x meno memoria, errore trascurabile |
| `Q4_DENSE_ON_RAM` | `dense_on_ram` | `0` | `0` | Pesi densi del tronco in host pinned RAM (incompatibile con `--mmap`) |
| `Q4_PF_GEMM` | `pf_gemm` | `1` | `1` | GEMM a tile nel prefill batched (`0` = vecchio `k_matvec_batch`) |
| `Q4_PF_GEMM_DIAG` | `pf_gemm_diag` | `0` | `0` | (knob inerte: impostato ma non letto dal motore) stampa conteggi GEMM vs matvec |
| `Q4_PF_HC` | `pf_hc` | `1` | `1` | Prefill hyper-connections batched (un lancio per chunk) |
| `Q4_PF_DN` | `pf_dn` | `1` | `1` | Prefill deltanet/recurrent batched |
| `Q4_PF_ATT` | `pf_att` | `1` | `1` | Prefill attention batched (softmax online) |
| `Q4_PF_MOE` | `pf_moe` | `1` | `1` | Prefill MoE raggruppato per esperto (dequant una volta per tile) |
| `Q4_PF_PROF` | `pf_prof` | `0` | `0` | Profiling prefill: sync a ogni sezione (lento, solo per misurare) |
| `Q4_PF_RING` | `pf_ring` | `0` | `0` (o `384`) | Expert streaming ring: num esperti nel ring (`0` = off; budget/stream auto da quel numero) |
| `Q4_PF_RING_BUDGET` | `pf_ring_budget_mb` | `0` (auto) | `512` | Override budget MB VRAM del ring (solo abbassa il budget auto) |
| `Q4_PF_STREAM_MIN` | `pf_stream_min` | `0` (auto) | `1024` | Override soglia token: ring path solo per chunk < questo |
| `Q4_PREFILL_CHUNK` | `prefill_chunk` | `0` (=256) | `1024` | Token per lancio batched nel prefill |
| `Q4_PREFILL_BLOCK` | `prefill_block` | `0` (=4xchunk) | `0` | Token per lancio di prefill nel serve loop |
| `Q4_BATCH_PREFILL` | `batch_prefill` | `auto` | `auto` | Prefill batched nel serve; `auto` = on solo se i checkpoint sono spenti |
| `Q4_CKPT_EVERY` | `ckpt_every` | `2048` | `2048` | Checkpoint dello stato ricorrente (DeltaNet) ogni N token (`0` = off) |
| `Q4_CKPT_MB` | `ckpt_mb` | `2048` | `4096` | Budget RAM (MB) per i checkpoint (capped dal memory planner se adaptive attivo) |
| `Q4_CKPT_FILE` | `ckpt_file` | — | `q4_checkpoint.ckpt` | Dove persistere l'ultimo checkpoint su disco (adaptive `persist=1`) |
| `Q4_NANCHECK` | `nancheck` | `0` | `0` | Check CUDA error/NaN/Inf dopo ogni blocco (lento, solo debug) |
| `Q4_DBG_RES` | `dbg_res` | `0` | `0` | Log per-layer della norma del residuo (debug collasso/overflow) |
| `Q4_DEBUG_LAYER32` | `debug_layer32` | `0` | `0` | Dump verbose del layer 32 (debug) |
| `Q4_DECODE_LOG` | — | `1` | `1` | Log `[decode] ... tok/s` su stderr: token in output per second (same format as `[prefill]`); `0` = off |
| `Q4_LOOP_DETECT` | — | `1` | `1` | Rilevatore loop di ripetizione nel decode: se lo stesso n-gram di token ripete >= `Q4_LOOP_THRESHOLD` volte, ferma la generazione (`finish_reason:"loop"`); `0` = off |
| `Q4_LOOP_NGRAM` | — | `8` | `8` | Lunghezza n-gram (token) del rilevatore loop (piu' alto = meno falsi positivi) |
| `Q4_LOOP_THRESHOLD` | — | `3` | `3` | Quante volte lo stesso n-gram deve comparire per dichiarare un loop |
| `Q4_NL_THRESH` | `nl_thresh` | `16` | `16` | Sotto questa soglia di unit si usa un partial warp nel matvec (`1<<30` = sempre full warp) |
| `Q4_MV_MINBLK` | `mv_minblk` | `0` | `0` | Numero minimo di blocchi per un matvec (shrink del block finche' la grid >= questo) |
| `Q4_ADAPTIVE` | — | `1` (server) | `1` | Override on/off dell'adaptive runtime (legge `Q4_ADAPTIVE_CONF`) |
| `Q4_ADAPTIVE_CONF` | — | `src/adaptive_runtime/adaptive_runtime.conf` | — | Path del config INI; `[runtime]` = default di tutti i knob qui sopra |

Note:
- `Q4_PF_GEMM_DIAG` e' l'unica env con chiave in conf ma **nessun `getenv` nel motore**: knob morto,
  impostarlo non ha effetto (vedi `tools/q4_serve.cpp` che lo setta ma `forward_cuda_prefill.cu` non lo legge).

### Env server-only (`server/app.py`) — perche' NON stanno nel conf adaptive

Il sistema ha **due processi**: il server FastAPI (`server/app.py`, Python) e il daemon del motore
(`q4_serve_cuda`, C++). Le env si dividono in due famiglie:

1. **Env engine** (tabella qui sopra): le legge il daemon C++ con `getenv` (o il daemon le applica dal
   conf `[runtime]` con `setenv(..., overwrite=0)`). Tuning del forward CUDA/motore.
2. **Env server-only**: le legge `server/app.py` con `os.environ.get` **prima** di lanciare il daemon.
   Non passano dal conf `[runtime]` perche' il conf viene letto dal daemon, che e' un processo FIGLIO
   gia' avviato: il server deve decidere prima (quale binario, quale modello, quale ctx, ...) e le
   traduce in **CLI flag** del daemon (`--gpu-full`, `--kv-host`, `--expert-vram-pct`, ...) o in env
   propagate (`Q4_PROMOTE_EVERY`, `Q4_PREFILL_CHUNK`, `Q4_ADAPTIVE`, `Q4_ADAPTIVE_CONF`, ...).

Catena del flusso: `uvicorn` legge le env server -> `app.py` costruisce argv del daemon -> il daemon
legge `Q4_ADAPTIVE_CONF` e applica il conf con `setenv(overwrite=0)` -> il motore legge le env `Q4_*`.
Regola: **CLI flag > env esplicita > conf `[runtime]` > default**.

| Env server-only | Default | A cosa serve |
|---|---|---|
| `Q4_MODEL` | — | Path del primo shard GGUF (obbligatoria) |
| `Q4_SERVE_BIN` | `./build_cuda/q4_serve_cuda` | Binario del daemon da lanciare |
| `Q4_GPU` | `0` | `1` = avvia il daemon con `--gpu-full` (forward residente in VRAM) |
| `Q4_CTX` | `2048` | Contesto massimo passado al daemon con `--ctx` (default conservativo; lae real lae e VRAM, misurate by the ctor preflight; QSA cross-over = `kSelMax`=2052) |
| `Q4_MODEL_ID` | `q4` | Id modello esposto via `/v1/models` |
| `Q4_LOG` | — | stderr del daemon -> file di log (es. `engine.log`) |
| `Q4_MTP` | `1` su CPU, `0` su GPU-full | MTP speculative decoding; su GPU-full va `1` esplicito (il daemon setta `Q4_MTP_GPU=1`) |
| `Q4_MMAP` | `0` | Bulk-load dell'intero modello in VRAM (implica `--gpu-full`, MTP spento) |
| `Q4_KEEP_THINK` | `1` | UI: tiene il `<think>...` nel contesto (il riuso del prefisso sopravvive ai turni); `0` = lo toglie |
| `Q4_EXPERT_LIST` | — | Lista esperti calibrati (`used.q4exp`) da promote in VRAM |
| `Q4_EXPERT_VRAM_PCT` | auto | Cap VRAM per gli esperti promote (% della VRAM totale) -> CLI `--expert-vram-pct` |
| `Q4_FORWARD_PARAMS` | `1` | Inoltra top_p/top_k/min_p/seed/penalties al daemon nel JSON request |
| `Q4_CORS` | `*` | Origin consentiti per il browser (lista separata da virgole) |
| `Q4_ADAPTIVE` | `1` | On/off adaptive runtime: propagata al daemon, che legge `Q4_ADAPTIVE_CONF` |
| `Q4_ADAPTIVE_CONF` | conf generato | Path del config INI adaptive: propagata al daemon |

Inoltre `app.py` traduce le sue env in **CLI flag** del daemon (che nel daemon fanno `setenv(..., 1)`
con overwrite, quindi VINCONO sul conf `[runtime]`): `Q4_GRAPH` -> `--graph`, `Q4_FUSE` -> `--fuse`,
`Q4_PF_GEMM=0` -> `--no-gemm`, `Q4_PF_GEMM_DIAG=1` -> `--gemm-diag`, `Q4_KV_HOST` -> `--kv-host`,
`Q4_KV_Q8` -> `--kv-q8`, `Q4_DENSE_ON_RAM` -> `--dense-on-ram`, `Q4_MMAP` -> `--mmap`, `Q4_MTP` ->
`--mtp`, `Q4_EXPERT_VRAM_PCT` -> `--expert-vram-pct`. Invece propaga come env (overwrite esplicito):
`Q4_PROMOTE_EVERY`, `Q4_PROMOTE_PATH`, `Q4_PREFILL_CHUNK`, `Q4_ADAPTIVE`, `Q4_ADAPTIVE_CONF`.
Conseguenza: se imposti `Q4_GRAPH`/`Q4_FUSE`/`Q4_KV_HOST`/... sia nell'env del server sia nel conf
`[runtime]`, vince il server (CLI flag). La tabella completa delle env engine e' qui sopra.

## QSA indexer (stage 1-5: raw key + pooled key + score + top-k selection + sparse attention)
The QSA indexer selects blocks of `compress_ratio`=`kpool`=4 tokens (max `top_k/kpool`=512 blocks + the
incomplete tail). **The "2048" is NOT a ceiling**: the selection ceiling is `n_sel = kpool*(top_k/kpool)+kpool-1`
= **2052** (`gk::kSelMax = 4*512+4` in [`forward_cuda_kernels.h`](src/qwen/4/CUDA/forward_cuda_kernels.h:180); the true
`n_sel = kpool*n_top_pool + kpool - 1 = 2051`, so 2052 is the safe bound used to size the scratch and the gate).
selection covers every cell, so the DENSE path is kept and is bit-identical to the CPU oracle; above it
[`forward_cuda_orchestration.cu`](src/qwen/4/CUDA/forward_cuda_orchestration.cu:204) switches to sparse attention,
whose work is CONSTANT in ctx (`n_sel <= 2052`). The only real ceiling is VRAM: KV Q8 (~10.4 KB/token) +
indexer cache fp32 (~6.4 KB/token: raw per token + pooled per block, `n_full*(1+1/kpool)*idx_dim*4` = 10*1.25*128*4) + one CUDA graph exec per 256-pos bucket, measured at startup by the
ctor preflight ([`forward_cuda.cu`](src/qwen/4/CUDA/forward_cuda.cu:175)).
Gate (host-side, deterministic, in [`forward_cuda_orchestration.cu`](src/qwen/4/CUDA/forward_cuda_orchestration.cu:204)):
`qsa_on && !graph_on && idx_kpool > 0 && idx_top_k > 0 && pos + 1 > kSelMax`. **With `Q4_GRAPH=1` the sparse
path NEVER runs** (the graph buckets do not capture the indexer). To exercise sparse attention: `Q4_QSA=1 Q4_GRAPH=0`.

Stage 1 (side path, attention unchanged):
- GPU: `k_idx_q` / `k_idx_pool` / `k_idx_score` in [`forward_cuda_kernels.cu`](src/qwen/4/CUDA/forward_cuda_kernels.cu:1772), gated by `Q4_QSA=1` (direct exec only).
- CPU oracle: `qsa_indexer` in [`forward_cpu.cpp`](src/qwen/4/forward_cpu.cpp:266) (always computed), getter `qsa_get_score`.
- Test: `tests/test_qsa_indexer.cpp` -> score CPU==GPU (3.1e-6) e lo side path non rompe mai il forward denso.
Semantica letta da `ref/qwen4exp.cpp` `build_qsa_sel`: pooling PRECEDE norm e rope; il pooled key e'
ruotato alla position del PRIMO member del block.

Stage 4/5 (top-k selection + sparse attention, DONE in code):
- `k_idx_topk` ([`forward_cuda_kernels.cu`](src/qwen/4/CUDA/forward_cuda_kernels.cu:2921)): 40-step binary search for the `n_top`-th score + atomic-free compaction (the emulator in [`emu_build.sh`](tests/emu_build.sh:1) provides only `__shfl_xor_sync` + block reductions).
- `k_sel_expand` ([`forward_cuda_kernels.cu`](src/qwen/4/CUDA/forward_cuda_kernels.cu:3077)): pools -> cells + the incomplete tail always kept (`indexer_kpool_select_tail = true`).
- `k_attn_sparse` / `k_attn_sparse_q8` ([`forward_cuda_kernels.cu`](src/qwen/4/CUDA/forward_cuda_kernels.cu:2982)): split-K over the selected cells, FIXED smem `(kAttnChunk=512 + Dh + 32)`, no `O(pos)` shared.
- Scratch `d_sel_pool`/`d_sel_cells` sized by the CONSTANT `kSelMax`, not `max_ctx` ([`forward_cuda.cu`](src/qwen/4/CUDA/forward_cuda.cu:322)).
NOT yet verified at runtime: sparse == dense parity + top-5 vs CPU oracle (GPU busy, binary stale).
Roadmap + numeri di memoria (KV Q8 ~10.4 KB/token, indexer cache ~1.6-10 GB a 1M): see [`qsa-indexer-plan.md`](plans/qsa-indexer-plan.md:1).
Senza GPU i kernel si provano con l'emulatore: `cmake --build build --target test_gpu_forward_emu && ./build/test_gpu_forward_emu /tmp/mini /tmp/dq`
(oppure `sh tests/emu_build.sh /tmp/mini /tmp/dq`). L'emulatore verifica indici, riduzioni e barriere, non le prestazioni.

## Server OpenAI-compatible (FastAPI)
`tools/q4_serve.cpp` = daemon del motore: loada il modello ONE time, loop su JSON-lines stdin/stdout.
`server/app.py` = FastAPI proxy OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`).

```bash
# 1) build engine daemon
cmake -S . -B build && cmake --build build --target q4_serve -j
# (variante GPU: cmake -S . -B build_cuda -DQ4_CUDA=ON && cmake --build build_cuda --target q4_serve_cuda -j)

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
# optional hard VRAM cap for the promoted experts: Q4_EXPERT_VRAM_PCT=40 (omit = auto free-minus-margin)

# 4) call like OpenAI
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"temperature":0}'
```
NOTE: chat template `` role\n...`` e' un fallback; se il GGUF porta `tokenizer.chat_template`, si usa quello.

### Variabili d'ambiente del server (`Q4_*`)
| Env | Default | Significato |
|---|---|---|
| `Q4_MODEL` | — | path del primo shard GGUF |
| `Q4_SERVE_BIN` | `./build_cuda/q4_serve_cuda` | binario del daemon |
| `Q4_GPU` | `0` | `1` = `--gpu-full` (forward residente) |
| `Q4_CTX` | `2048` | contexto massimo (default conservativo; lae real lae e VRAM, misurate by the ctor preflight; QSA cross-over = `kSelMax`=2052) |
| `Q4_MODEL_ID` | `q4` | id modello esposto via `/v1/models` |
| `Q4_LOG` | — | stderr del daemon -> file (es. `engine.log`) |
| `Q4_MTP` | `1` su CPU, `0` su GPU-full | MTP speculative decoding (`--mtp` imposta `Q4_MTP_GPU=1` su GPU) |
| `Q4_MMAP` | `0` | bulk-load dell'intero modello in VRAM (implica `--gpu-full`, MTP spento) |
| `Q4_EXPERT_LIST` | — | lista esperti calibrati da promote in VRAM (`used.q4exp`) |
| `Q4_EXPERT_VRAM_PCT` | auto | cap VRAM per gli esperti promote, percent of total VRAM |
| `Q4_PROMOTE_EVERY` | `0` (off) | ribilanciamento esperti ogni N token serviti |
| `Q4_PROMOTE_PATH` | `used.q4exp` | dove riscrivere la lista aggiornata |
| `Q4_KV_HOST` | `0` | KV cache in host pinned RAM (zero-copy PCIe) |
| `Q4_KV_Q8` | `0` | KV cache quantizzata Q8 (~3.7x meno memoria) |
| `Q4_DENSE_ON_RAM` | `0` | pesi densi del tronco in host pinned RAM (incompatibile con `--mmap`) |
| `Q4_GRAPH` | `1` | CUDA graph per bucket di pos (decode) |
| `Q4_FUSE` | `1` | matvec fuse (fino a 4 matvec in un lancio) |
| `Q4_PF_GEMM` | `1` | GEMM a tile nel prefill batched (`0` = vecchio `k_matvec_batch`) |
| `Q4_PF_GEMM_DIAG` | `0` | stampa i conteggi GEMM vs matvec per prefill su stderr |
| `Q4_PREFILL_CHUNK` | `0` (=256) | token per lancio batched nel prefill |
| `Q4_QSA` | `0` | abilita l'indexer QSA stage 1-5 (side path + top-k selection + sparse attention above `kSelMax`=2052; sparse OFF siem `Q4_GRAPH=1`) |
| `Q4_FORWARD_PARAMS` | `1` | inoltra top_p/top_k/min_p/seed/penalties al daemon |
| `Q4_CORS` | — | origin consentiti per il browser (`*` = any) |
| `Q4_VRAM_PIN_GB` | auto | cap della cache pesi pinati in VRAM (percorso `--gpu`) |
| `Q4_VRAM_MARGIN_MB` | `256` | margine VRAM lasciato libero dopo gli esperti |
| `Q4_GRAPH_MARGIN_MB` | `1024` | headroom VRAM per `cudaGraphInstantiate` con `Q4_GRAPH=1` |
| `Q4_PF_RING` | `0` (off) | expert streaming ring: num EXPERTI in the ring (unit = expert; 1 slot = 1 expert). Budget e stream_floor autocalibri from that count; cap 1024 |
| `Q4_PF_RING_BUDGET` | auto | override MB VRAM for the ring; only lowers the auto budget (`slots × expert_bytes`) |
| `Q4_PF_STREAM_MIN` | auto | override token threshold: ring path only for chunk < this; auto = `slots × K` (zero LRU eviction) |
| `Q4_PF_HC` | `1` | prefill hyper-connections batched (one launch per chunk); `0` = original per-token path |
| `Q4_PF_DN` | `1` | prefill deltanet/recurrent batched; `0` = original per-token path |
| `Q4_PF_ATT` | `1` | prefill attention batched (softmax online); `0` = original per-token path |
| `Q4_PF_MOE` | `1` | prefill MoE raggruppato per expert (dequant once per tile); `0` = per-token path |
| `Q4_PF_PROF` | `0` | profile the prefill: sync at every section (slow, measure only) |
| `Q4_PREFILL_BLOCK` | `4 × Q4_PREFILL_CHUNK` | block of token per prefill launch in the serve loop |
| `Q4_BATCH_PREFILL` | `!Q4_CKPT_EVERY` | batched prefill in serve; forced on only if checkpoints off |
| `Q4_CKPT_EVERY` | `2048` | checkpoint del state recurrent (DeltaNet) in host RAM every N token (`0` = off) |
| `Q4_CKPT_MB` | `2048` | budget RAM (MB) for the checkpoints (capped da `adaptive_runtime.conf` se adaptive attivo) |
| `Q4_ADAPTIVE` | — | `1`/`0`: override on/off dell'adaptive runtime (config da `Q4_ADAPTIVE_CONF` o default) |
| `Q4_ADAPTIVE_CONF` | `adaptive_runtime.conf` | path del config INI dell'adaptive runtime; la sezione `[runtime]` fornisce i default di tutti i knob `Q4_*` qui sopra (env/CLI vince) |
| `Q4_CKPT_FILE` | `q4_checkpoint.ckpt` | dove persistere l'ultimo checkpoint su disco (adaptive `persist=1`) |
| `Q4_NL_THRESH` | `16` | units per riga under which use a partial warp in matvec (`1<<30` = always full warp) |
| `Q4_MV_MINBLK` | `0` | minimum number of blocks for a matvec; shrink block until grid has >= this |
| `Q4_NANCHECK` | `0` | after every block check CUDA error, NaN/Inf and all-zero output (slow, debug only) |
| `Q4_DBG_RES` | `0` | log per-layer the norm of the residual (debug collapse to zero / overflow) |
| `Q4_DEBUG_LAYER32` | `0` | verbose dump of layer 32 (deltanet start + load) (debug) |
| `Q4_DECODE_LOG` | `1` | log `[decode] N/M tok/s` progress + `[decode] done ... tok/s` on stderr (token in output per second); `0` = off |
| `Q4_LOOP_DETECT` | `1` | repetition-loop detector in decode: if the same token n-gram repeats >= `Q4_LOOP_THRESHOLD` times, stop generation (`finish_reason:"loop"`); `0` = off |
| `Q4_LOOP_NGRAM` | `8` | n-gram length (tokens) for the loop detector (higher = fewer false positives) |
| `Q4_LOOP_THRESHOLD` | `3` | how many times the same n-gram must appear to declare a loop |
| `Q4_MTP_GPU` | `0` | MTP draft block on device (needs a model with the nextn block) |
| `Q4_KEEP_THINK` | `1` | UI: keep `<think>...</think>` in the context (prefix reuse survives); `0` = strip it |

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

### Avvio rapido con config (`make_89.sh` + `serve_89.conf`)
`make_89.sh` builda sm_89 (`-O3 --ptxas-options=-O3`), esporta le `Q4_*` da `serve_89.conf` e lancia uvicorn:
```bash
./make_89.sh [--conf serve_89.conf] [--host 127.0.0.1] [--port 4332] [--no-build]
```
`serve_89.conf` e' la config di riferimento per RTX 4090: `Q4_GPU=1`, `Q4_DENSE_ON_RAM=1`, `Q4_KV_HOST=1`,
`Q4_KV_Q8=1`, `Q4_EXPERT_VRAM_PCT=87`, `Q4_EXPERT_LIST=used.q4exp`, `Q4_PROMOTE_EVERY=4096`,
`Q4_GRAPH=1`, `Q4_FUSE=1`, `Q4_PF_GEMM=1`, `Q4_QSA=1`, `Q4_PREFILL_CHUNK=4096`.
**NOTE**: with `Q4_GRAPH=1` the QSA sparse path is OFF (gate `qsa_on && !graph_on`), so that config keeps
the dense scan and the ctx limit is pure VRAM. For ctx > 2052 with constant-cost attention set `Q4_QSA=1
Q4_GRAPH=0` (slower decode: no graph replay, one launch per kernel).

## Prossimo passo
Low throughput / low inferenza on both archs: diagnosed and staged in `plans/low-tok-s-plan.md` (root causes:
all-zero expert list, `on_route` hook missing in the batched prefill, dead prefix reuse because `q36gpu_state_*`
are stubs, `Q4_PF_FLASH=2` never set, degenerate promote policy, q4 OOM before the first token).

QSA indexer stages 4/5 (`k_idx_topk` -> `k_sel_expand` -> `k_attn_sparse(_q8)`) are DONE in code; the
"2048 ceiling" is gone: the dense/sparse cross-over is `kSelMax`=2052 and above it the attention cost is
constant. Still open (see [`qsa-indexer-plan.md`](plans/qsa-indexer-plan.md:1)):
- Runtime parity NOT verified: sparse == dense at ctx <= 2052 + top-5 ids vs the CPU oracle (GPU busy, binary stale).
- Sparse variant of the batched prefill ([`forward_cuda_prefill.cu`](src/qwen/4/CUDA/forward_cuda_prefill.cu:453) fills the indexer caches but the prefill attention is still dense/flash).
- Capture the indexer inside the CUDA graph buckets so `Q4_QSA=1` works with `Q4_GRAPH=1`.
- Read GGUF `attention.indexer.types` (full vs "shared" indexer, reuse `last_top_k`): today the indexer runs per full-attention layer.
- `gk::kSelMax` is a compile-time constant for `top_k`=2048/`kpool`=4; a GGUF with a bigger budget overflows `d_sel_pool`/`d_sel_cells`.
Memory for 1M: KV Q8 ~10.4 GB + indexer cache ~1.6-10 GB -> competes with the experts; use `--kv-q8` +
`--kv-host`/`--expert-list` rebalancing.
