# qwen4-engine

Engine C++17/CUDA da zero per Qwen4-35B-A3B (GGUF Unsloth UD-Q4_K_XL). Stato: **Fasi 1-2 in corso**.

| File | Cosa fa | Stato |
|---|---|---|
| `src/gguf.*` | parser GGUF v3, multi-shard, mmap | provato su GGUF finto con le shape reali |
| `src/model.*` | iperparametri + mappa di tutti i 912 tensori con controllo di nome, shape, tipo | idem |
| `tools/gguf_check.cpp` | valida il file e stampa il piano memoria con le dimensioni REALI degli esperti | |
| `ref/FORMULE.md` | formule del forward lette da `qwen4exp.cpp` di llama.cpp | da confermare numericamente |
| `tests/make_fake_gguf.py` | genera due shard finti sparsi (nessuno spazio reale) | |

## Build (senza CUDA, per ora)
```bash
g++ -std=c++17 -O2 -Wall -Wextra -o gguf_check tools/gguf_check.cpp src/gguf.cpp src/model.cpp
./gguf_check /percorso/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 17
```
Oppure `cmake -S . -B build && cmake --build build -j`.
Il secondo argomento sono i GB di VRAM per gli esperti. Copia prima i due shard su ext4/xfs, non su NTFS.

## Prossimo passo
Fase 3: percorso CPU FP32 di riferimento, componente per componente, con confronto contro llama.cpp.
