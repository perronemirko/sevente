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
| `tools/run_cpu.cpp` | inferenza su id di token (senza tokenizer), `--trace` registra il routing per `expert_policy_sim.py` | non ancora provato sul modello reale |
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

## Prossimo passo
Confronto con llama.cpp sul modello reale (stessi id, stessi top-5), poi Fase 4: kernel CUDA.
