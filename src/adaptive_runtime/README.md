# Adaptive Runtime (`src/adaptive_runtime/`)

Lib C++17 (`q4adaptive`) integrata nel daemon `q4_serve`/`q4_serve_cuda`. Adatta il motore
all'hardware della macchina corrente: profila RAM/CPU/GPU/PCIe, calcola un piano di memoria,
limita i trasferimenti PCIe, persiste i checkpoint ricorrenti e fornisce i default di tuning
di TUTTI i knob `Q4_*` del motore tramite la sezione `[runtime]` del conf.

## Architettura

Diagramma Mermaid (sorgente: [`adaptive_engine.mmd`](adaptive_engine.mmd)):

```mermaid
flowchart TB
    subgraph CFG["Configurazione"]
        CONF["adaptive_runtime.conf<br/>INI: [pcie] [adaptive] [memory] [runtime]"]
        GEN["tools/make_adaptive_conf.sh<br/>probe hardware: /proc/meminfo, nproc, nvidia-smi<br/>deriva: pcie.limit_mbps, vram_headroom_mb,<br/>pinned_budget_mb, ckpt_mb, quote PCIe"]
        ENV["env Q4_*<br/>(override esplicito)"]
        GEN -->|genera| CONF
    end

    subgraph DAEMON["q4_serve / q4_serve_cuda (tools/q4_serve.cpp)"]
        LOAD["AdaptiveConfig::load_ini()<br/>legge conf + applica [runtime] via<br/>setenv(overwrite=0) prima che il motore legga gli env"]
        RT["AdaptiveRuntime<br/>(adaptive_runtime.cpp)"]
        HP["HardwareProfiler::probe()<br/>OS/arch/RAM/CPU/GPU/PCIe + fingerprint"]
        MP["MemoryPlanner::make_plan()<br/>snapshot VRAM/RAM -> MemoryPlan<br/>(expert_vram_budget, kv_vram_budget,<br/>checkpoint_pinned_budget, fits_vram)"]
        PS["PcieScheduler<br/>admission control D2H/H2D<br/>quote: expert_pct / checkpoint_pct<br/>observe_only=1: logga senza rifiutare"]
        CM["CheckpointManager<br/>save/load atomico + CRC32<br/>metadata: model_id + hardware fingerprint<br/>+ token_position (format v2)"]
        ENGINE["Engine (motore C++)<br/>getenv Q4_* -> knob forward CUDA"]
    end

    subgraph SERVER["server/app.py (FastAPI)"]
        APP["legge env server-only<br/>(Q4_MODEL, Q4_GPU, Q4_CTX, ...)<br/>-> argv daemon + env propagate<br/>(Q4_ADAPTIVE, Q4_ADAPTIVE_CONF)"]
    end

    subgraph GPU["RTX 4090"]
        VRAM["VRAM 24 GB<br/>pesi densi + esperti promote + KV + graph"]
    end
    subgraph HOST["Host RAM"]
        PINNED["RAM pinned<br/>esperti spill + KV host + checkpoint"]
        DISK["disco<br/>q4_checkpoint.ckpt"]
    end

    APP -->|"lancia daemon"| LOAD
    CONF --> LOAD
    ENV -->|"vince su conf"| ENGINE
    LOAD --> RT
    RT --> HP
    RT --> MP
    RT --> PS
    MP -->|"budget"| ENGINE
    PS -->|"ammette/rifiuta"| ENGINE
    ENGINE <-->|"pesi esperti via PCIe"| VRAM
    ENGINE <-->|"spill/pinned"| PINNED
    ENGINE -->|"stato ricorrente ogni ckpt_every token"| CM
    CM -->|"scrittura atomica"| DISK
    CM -.->|"restore a riavvio<br/>(fingerprint hardware match)"| ENGINE

    style CFG fill:#1e3a5f,stroke:#4a90d9,color:#fff
    style DAEMON fill:#2d1e3f,stroke:#9b59b6,color:#fff
    style SERVER fill:#1e3f2f,stroke:#27ae60,color:#fff
    style GPU fill:#3f1e1e,stroke:#e74c3c,color:#fff
    style HOST fill:#3f3a1e,stroke:#f39c12,color:#fff
```

## Componenti

| File | Ruolo |
|---|---|
| [`adaptive_config.h`](adaptive_config.h) / [`.cpp`](adaptive_config.cpp) | `AdaptiveConfig`: struct con tutti i knob + `load_ini()` che parse il conf INI (sezioni `[pcie]`, `[adaptive]`, `[memory]`, `[runtime]`) |
| [`hardware_profiler.h`](hardware_profiler.h) / [`.cpp`](hardware_profiler.cpp) | `HardwareProfiler::probe()`: OS/kernel/arch, RAM totale/disponibile (`/proc/meminfo`), CPU logiche (`nproc`), GPU (nome, VRAM, driver via `nvidia-smi`), link PCIe (gen×width) + `fingerprint` hardware |
| [`memory_planner.h`](memory_planner.h) / [`.cpp`](memory_planner.cpp) | `MemoryPlanner::make_plan()`: da `MemorySnapshot` (VRAM libera/usata dal processo, pesi densi, esperti resident, KV, workspace, graph, staging, RAM pinned) calcola `MemoryPlan`: budget expert VRAM, budget KV, budget checkpoint pinned, `fits_vram`/`fits_pinned` + explanation testuale |
| [`pcie_scheduler.h`](pcie_scheduler.h) / [`.cpp`](pcie_scheduler.cpp) | `PcieScheduler`: admission control sliding-window sui trasferimenti H2D/D2H con quote per classe (`Expert` / `Checkpoint` / `Other`, default 35%/65%). `observe_only=1` (default) logga le statistiche senza rifiutare; `observe_only=0` rifiuta davvero |
| [`checkpoint_manager.h`](checkpoint_manager.h) / [`.cpp`](checkpoint_manager.cpp) | `CheckpointManager`: save/load atomico (write-temp + rename) con CRC32; metadata: `model_id`, `hardware_fingerprint`, `state_schema`, `token_position`, flag componenti (KV/QSA/model state/MTP). Formato v2, cap payload 8 GiB |
| [`adaptive_runtime.h`](adaptive_runtime.h) / [`.cpp`](adaptive_runtime.cpp) | `AdaptiveRuntime`: facade che compone config + profiler + planner + scheduler; converte i limiti PCIe da MB/s (convenzione `12000 = 12 GB/s`) a byte/s |
| [`adaptive_runtime.conf`](adaptive_runtime.conf) | Profilo generato per la macchina corrente da `tools/make_adaptive_conf.sh` |

## Flusso di avvio del daemon

1. `server/app.py` (o CLI diretta) lancia `q4_serve_cuda` con `Q4_ADAPTIVE_CONF` / `Q4_ADAPTIVE`.
2. Il daemon carica il conf: `AdaptiveConfig::load_ini(path)` (path da `--adaptive-conf FILE` o
   `Q4_ADAPTIVE_CONF`, default `src/adaptive_runtime/adaptive_runtime.conf`). Override globale: `Q4_ADAPTIVE=0|1`.
3. La sezione `[runtime]` viene applicata come **default** delle env `Q4_*` con `setenv(..., overwrite=0)`:
   **CLI flag > env esplicita > conf `[runtime]` > default**.
4. `HardwareProfiler::probe()` logga OS/arch/RAM/CPU/GPU + fingerprint all'avvio.
5. Solo con `--gpu-full`: `MemoryPlanner::make_plan()` costruisce il piano da `gpu_stats()` + `Engine::stats()`
   e logga `[adaptive] memory plan: ...` (budget expert/KV/checkpoint).
6. Il `PcieScheduler` campiona il traffico D2H/H2D ogni `sample_interval_ms` e logga le statistiche
   (`observe_only=1`) o ammette/rifiuta i trasferimenti (`observe_only=0`).
7. Con `persist=1` + `checkpoint_host=1` l'ultimo checkpoint ricorrente (`StateBlob`) è salvato su disco
   via `CheckpointManager` (scrittura atomica + CRC32) nel percorso `Q4_CKPT_FILE`.

## Sezioni del conf (`adaptive_runtime.conf`)

| Sezione | Chiavi | Significato |
|---|---|---|
| `[pcie]` | `limit_mbps`, `limit_h2d_mbps`, `limit_d2h_mbps`, `expert_pct`, `checkpoint_pct`, `adaptive` | Limiti banda PCIe (convenzione `12000 = 12 GB/s`) e quote per classe di trasferimento |
| `[adaptive]` | `enabled`, `observe_only`, `learning`, `persist`, `sample_interval_ms` | Master switch, modalità osservazione (log senza enforcement), persistenza checkpoint, intervallo campionamento |
| `[memory]` | `auto_expert_residency`, `auto_kv_placement`, `checkpoint_host`, `vram_headroom_mb`, `pinned_budget_mb` | Piano memoria: headroom VRAM e budget RAM pinned |
| `[runtime]` | tutti i knob `Q4_*` del motore (vedi tabella completa nel [README principale](../../README.md)) | Default dei knob engine: `expert_vram_pct`, `vram_margin_mb`, `graph_margin_mb`, `fuse`, `graph`, `pf_*`, `prefill_*`, `ckpt_*`, `nancheck`, ... |

Deriva automatica di `tools/make_adaptive_conf.sh`:
- `pcie.limit_mbps` = gen × width × GB/s-per-lane × 1000 (Gen3 ~0.985, Gen4 ~1.969, Gen5 ~3.939)
- `memory.vram_headroom_mb` = max(256, 8% della VRAM totale)
- `memory.pinned_budget_mb` = clamp(50% RAM disponibile, 1024..8192)
- `runtime.ckpt_mb` = `pinned_budget_mb / 2`
- quote PCIe esperti/checkpoint: 50/50 se VRAM < 16 GB, altrimenti 35/65

## Use case

### 1. Profilo automatico per la macchina corrente
```bash
./tools/make_adaptive_conf.sh              # scrive src/adaptive_runtime/adaptive_runtime.conf
./tools/make_adaptive_conf.sh --print      # stampa su stdout
./tools/make_adaptive_conf.sh --enforce    # observe_only=0 (il PCIe scheduler rifiuta davvero)
./tools/make_adaptive_conf.sh --no-gpu     # profilo solo-CPU
./tools/make_adaptive_conf.sh --serve      # genera il conf e lancia uvicorn con Q4_ADAPTIVE=1
```

### 2. Tuning dei knob engine senza ricompilare
Ogni knob `Q4_*` del motore ha la sua chiave in `[runtime]`. Il daemon le applica come default
(`setenv` overwrite=0), quindi un'env esplicita o un CLI flag vincono sempre:
```bash
# forza fuse+graph senza toccare il conf
Q4_FUSE=1 Q4_GRAPH=1 ./build_cuda/q4_serve_cuda model.gguf --gpu-full
```

### 3. Checkpoint persistence (riavvio rapido)
Con `persist=1` + `checkpoint_host=1` + `ckpt_file` impostato, lo stato ricorrente (DeltaNet) viene
salvato ogni `ckpt_every` token. Al riavvio il `CheckpointManager` verifica `model_id` +
`hardware_fingerprint` + `token_position` prima del restore: un checkpoint di un altro modello o di
un'altra macchina viene rifiutato (o accettato con warning se `require_hardware_match=false`).

### 4. PCIe scheduler (osservazione vs enforcement)
- `observe_only=1` (default): logga byte H2D/D2H per classe (expert/checkpoint/other) e i
  potenziali rifiuti, ma non blocca nulla. Utile per misurare il traffico PCIe reale.
- `observe_only=0`: il scheduler applica le quote (`expert_pct`/`checkpoint_pct`) e rifiuta i
  trasferimenti che superano il limite di banda della finestra corrente.

### 5. Memory plan a startup
Solo con `--gpu-full`: il planner legge `gpu_stats()` + `Engine::stats()` e stampa il piano
(`[adaptive] memory plan: ...`) con budget expert VRAM, KV e checkpoint pinned. Il budget
`checkpoint_pinned_budget` limita `Q4_CKPT_MB`.

## Note

- `Q4_PF_GEMM_DIAG` ha la chiave in `[runtime]` ma nessun `getenv` nel motore: knob inerte.
- Le env server-only (`Q4_MODEL`, `Q4_GPU`, `Q4_CTX`, ...) non stanno nel conf: le consuma
  `server/app.py` prima di lanciare il daemon (vedi tabella nel [README principale](../../README.md)).
- Convenzione banda PCIe: `12000` = 12000 MB/s = 12 GB/s (vedi `mbps_to_bytes_per_second` in
  [`adaptive_runtime.cpp`](adaptive_runtime.cpp)).