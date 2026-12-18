# Modalità SPEC — Speculative Multi-Token Decode (MTP su GPU)

AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1 — vedi `LICENSE`.

La modalità **spec** è il decode speculativo multi-token per Qwen4-35B-A3B (arch `qwen4exp`) con
blocco MTP (`nextn`) su GPU. Invece di 1 token per passata del tronco (35B), ogni iterazione
drafta **N token** col blocco MTP (1 solo layer) e li **verifica in un solo passaggio batchato**
del tronco. Con acceptance rate alta il throughput sale verso ~2x.

File chiave:

| File | Ruolo |
|------|-------|
| [`src/qwen/4/forward_cuda_spec.h`](src/qwen/4/forward_cuda_spec.h) | API pubblica `GpuForwardSpec` (wrappa `GpuForward`, tronco invariato) |
| [`src/qwen/4/CUDA/forward_cuda_spec.cu`](src/qwen/4/CUDA/forward_cuda_spec.cu) | `spec_draft_chain` (sequenziale), `prefill_logits_all` (verify batchato), `spec_warm_chunk`, checkpoint |
| [`src/qwen/4/CUDA/forward_cuda_spec_impl.cu`](src/qwen/4/CUDA/forward_cuda_spec_impl.cu) | `GpuForwardSpec`: **N lane draft paralleli** (stream + scratch + KV per lane) |
| [`tools/q4_serve_spec_daemon.cpp`](tools/q4_serve_spec_daemon.cpp) | Daemon JSON-lines (protocollo identico a `q4_serve.cpp`) |

---

## 1. Il modello MTP

Il modello ha un **blocco di draft** aggiuntivo (layer `n_layer`, "nextn"): 1 layer completo
(full-attention + MoE) che, dato l'embedding del token corrente + il residuo HC del tronco,
predice il token successivo. Costa ~1 layer di compute invece di 35B: un draft è ~20x più
economico di uno step del tronco.

Requisiti: `Q4_MTP_GPU=1` e modello col blocco `nextn` (es. `mtp-Qwen4-35B-A3B-Q8_0.gguf`).

## 2. Loop spec (per iterazione)

```
t0 = argmax(logits tronco)            -- sempre accettato
draft = spec_draft_parallel(t0, N)    -- N token draft (lane paralleli, vedi §3)
ckpt  = spec_ckpt_get()               -- stato ricorrente + residuo + mtp_pos
L     = spec_verify([t0, d1..dN])     -- prefill batchato: logits DOPO ogni posizione, UN passaggio
k     = prefisso accettato (greedy): finché argmax(L[i]) == d[i]
  - k == N: tutti accettati -> lg = L[N], mtp_warm(dN)
  - k <  N: rollback (spec_ckpt_put) + refeed batchato [t0..dk] + spec_warm_chunk
```

Punti chiave:

- **Verify batchato** ([`prefill_logits_all`](src/qwen/4/CUDA/forward_cuda_spec.cu:62)): la testa LM
  gira su TUTTE le posizioni del feed in un solo prefill. N draft verificati in 1 passaggio invece
  di N `step()`.
- **Rollback** ([`spec_ckpt_get/put`](src/qwen/4/CUDA/forward_cuda_spec.cu:107)): stato ricorrente
  (conv/ssm/PLE), residuo `d_tres` e `mtp_pos` vengono salvati prima del draft e ripristinati se
  la verifica rifiuta. Le KV non si checkpointano: vale l'invariante *"posizioni > mtp_pos non si
  leggono e vengono riscritte"* — lo stantio non interferisce.
- **Greedy only**: il draft è una catena greedy; il verify la confronta con l'argmax del tronco.

## 3. Draft parallelo: N lane, N stream, N KV

[`spec_draft_parallel`](src/qwen/4/CUDA/forward_cuda_spec_impl.cu:186) è il cuore della modalità.
Ogni **lane** `j` è una corsa di draft indipendente del blocco MTP con risorse proprie:

- **Stream CUDA proprio** (`S.streams[j]`): tutti i lanci del lane vanno sullo stream del lane.
- **Scratch MTP proprio** (`LaneScratch`): `d_emb, d_men, d_mhn, d_meh, d_mlogits, d_cur, d_res,
  d_xn, d_li, d_lo, d_gate, d_inj, d_blk, d_rl, d_hgu, d_oexp, d_gs, d_us, d_osh, d_sg, d_qf, d_q,
  d_gattn, d_kraw, d_vraw, d_att, d_pm, d_pl, d_pacc, d_ids, d_wts`. Le versioni lane di
  [`hc_mix_lane`/`hc_combine_lane`](src/qwen/4/CUDA/forward_cuda_spec_impl.cu:203) sono
  bit-identiche alle controparti del tronco ma puntano allo scratch del lane (niente race).
  L'unico stato condiviso tra lane sono i **pesi read-only**.
- **KV di draft propria** (`draft_k/v` o `draft_kq8/vq8`, layer MTP): `n_lanes × (KV del layer MTP)`.
- **Residuo proprio**: `d_tres_all[j*HC..]` = copia del residuo del tronco `d_tres0` (approssimazione
  documentata: il lane drafta dal token `d[j-1]` ma parte dal residuo del TRONCO, non dal residuo
  del draft — sarebbe più preciso ma richiederebbe una sync tra lane).

### 3.1 La catena del draft e la KV

La catena è: il lane `j` drafta dal token `d[j-1]` del lane `j-1`. Quindi l'attention del lane `j`
alla posizione `pos0+j` deve vedere:

1. **Prefisso** `[0..pos0)` — prompt + token accettati. Vive nella KV di draft del **tronco**
   (scaldata da `spec_warm_chunk`/`mtp_warm`). [`copy_prefix`](src/qwen/4/CUDA/forward_cuda_spec_impl.cu:220)
   lo copia (async, `cudaMemcpyAsync`) nella KV del lane prima della corsa.
2. **Catena** `[pos0..pos0+j-1)` — K/V dei token draftati dai lane precedenti. Ogni lane `i`, dopo
   aver scritto la sua K/V alla posizione `pos0+i`, la **propaga** ai lane `dst>i` con
   [`copy_kv_pos`](src/qwen/4/CUDA/forward_cuda_spec_impl.cu:249) (D2D async sullo stream del lane
   `i`, prima dell'evento del lane). L'evento del lane `i` è registrato DOPO le copie, quindi il
   lane `j` (che aspetta l'evento `j-1`, transitivamente dopo tutti i `i<j`) le vede tutte.
3. **Copy-back** ([riga 418](src/qwen/4/CUDA/forward_cuda_spec_impl.cu:418)): a fine corsa la catena
   completa (che vive nel lane `n-1`) viene copiata nella KV di draft del **tronco**. Serve perché
   nel percorso "tutti accettati" il tronco fa `mtp_warm` su UN solo token: senza copy-back,
   `[pos0..pos0+n-1]` resterebbe stantio e il `copy_prefix` della corsa successiva lo rileggerebbe.
   Nel percorso rifiuto la refeed (`spec_warm_chunk`) riscrive quelle posizioni e l'invariante
   "posizioni > mtp_pos non si leggono" copre il resto.

### 3.2 Pipeline asincrona (stream paralleli)

```
lane 0: dequant emb(t0) -> copy_prefix -> h2d async -> kernel -> d2h logits async -> KV prop -> evento[0]
lane j: wait evento[j-1] -> argmax host -> dequant emb(d[j-1]) -> copy_prefix -> h2d async
        -> kernel -> d2h async -> KV prop -> evento[j]
fine:   wait evento[n-1] -> argmax -> dsync
```

- Il d2h dei logits è **asincrono** su memoria host pinned (`h_logits_all`, `cudaHostAllocMapped`);
  l'host fa solo `cudaEventSynchronize` sull'evento del lane precedente — mai un device-sync per lane.
- Un solo `dsync()` finale (il verify riusa lo stato del device).
- Ramo `Q4_CUDA_EMU`: stesso codice sequenziale con copie sincrone (nessuno stream).

### 3.3 Limite onesto: la catena non è parallelizzabile in GPU

Il lane `j` ha bisogno del token del lane `j-1` (argmax dei suoi logits, serve sull'host per
dequantizzare l'embedding). Quindi le N corse MTP restano **in ordine**: gli N stream + le copie
async + la pipeline a eventi eliminano gli overhead host (d2h sincrono, stream-wait, sync del tronco)
ma il compute del blocco MTP non va in parallelismo reale. La struttura (scratch/KV/stream per lane)
è invece pronta per un futuro draft ad **albero** con lane davvero indipendenti (richiederebbe
embedding + argmax su device).

## 4. Costi VRAM

Per lane (config `Q4_KV_Q8=1`, `kv_seg = head_dim + 4` byte per segmento per kv-head):

- KV draft: `2 × max_ctx × n_head_kv × kv_seg` byte (k + v).
- Scratch MTP: ~30 buffer piccoli (embedding, residui, attention, MoE, logits `n_vocab` float).

Logits host pinned: `n_lanes × n_vocab × 4` byte. `GpuForwardSpec::stats()` riporta i byte esatti.
Con `Q4_SPEC_N=8` e ctx lungo la KV di draft è la voce dominante: N=8 moltiplica la KV del layer
MTP per 8.

## 5. Uso

### Build

```sh
./make_89.sh --spec            # build sm_89 + avvia il server col daemon spec
# oppure solo build:
cmake -S . -B build_cuda -DQ4_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build_cuda --target q4_serve_spec_cuda -j
```

`--spec` imposta `Q4_SERVE_BIN=./build_cuda/q4_serve_spec_cuda` e `Q4_MTP_GPU=1`.

### Esecuzione diretta

```sh
Q4_MTP_GPU=1 Q4_SPEC_N=8 Q4_KV_Q8=1 Q4_EXPERT_LIST=hot.q4exp Q4_EXPERT_VRAM_PCT=92 \
./build_cuda/q4_serve_spec_cuda models/.../Qwen4-35B-A3B-....gguf --ctx 256000 --spec-n 8
```

Flag CLI: `--ctx N`, `--spec-n N` (1..64), `--expert-list FILE`, `--expert-vram-pct P`,
`--kv-host`, `--kv-q8`.

### Env rilevanti (in più rispetto al daemon standard)

| Var | Default | Significato |
|-----|---------|-------------|
| `Q4_SPEC_N` | 4 | token draft per iterazione (lane), 1..64 |
| `Q4_MTP_GPU` | 0 | **obbligatoria =1**: attiva il blocco MTP su GPU |
| `Q4_KV_Q8` | 0 | KV Q8 (anche la draft: `draft_kq8/vq8`) |
| `Q4_KV_HOST` | 0 | KV in host pinned (zero-copy); il `copy_prefix` usa `cudaMemcpyDefault` |

Tutte le altre `Q4_*` del tronco (expert list/VRAM, prefill chunk, QSA, staging, ecc.) invariate:
la modalità spec è **additiva**, non tocca `q4_serve.cpp` né i metodi esistenti di `GpuForward`.

### Protocollo

Identico a `q4_serve.cpp`: JSON-lines su stdin/stdout, handshake `READY`, cancel. Il server
(`server/app.py` via `make_89.sh --spec`) non cambia.

## 6. Invarianti e correttezza

- **`pos == mtp_pos`** prima del draft (invariante; `spec_reset()` riallinea).
- La KV di draft **non si azzera** mai: le posizioni `> mtp_pos` non si leggono e vengono riscritte.
- Il draft usa il residuo del tronco per tutti i lane (approssimazione): la qualità del draft
  incide solo sull'**acceptance rate**, mai sulla correttezza dell'output — il verify greedy del
  tronco garantisce output identici al decode senza spec.
- Copy-back della catena nella KV del tronco a fine corsa (§3.1) per mantenere il prefisso
  canonico tra le iterazioni.