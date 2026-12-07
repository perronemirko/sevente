# Plan: QSA indexer su GPU + sparse attention (contexto >> 2048)

Status: plan only, nothing implemented. Source of truth: `ref/qwen4exp.cpp` (`build_qsa_sel`, `build_attn_qsa`), `ref/llama-memory-hybrid-idx.h`, `ref/FORMULE.md` §4.

## 1. Porque serve now (diagnosis confirmed in the code)

| Ostaculo | Where | Che limit |
|---|---|---|
| Indexer QSA absent | `full_attn` in `src/forward_cpu.cpp:244` and `k_attn_decode` in `src/forward_cuda.cu:615` | both are dense; valid only while `top_k/kpool = 512` blocks x 4 = 2048 token cover all the context |
| Shared memory of the scores | `k_attn_decode` / `k_attn_decode_q8`: `smem = (scap + Dh + 32) * 4` byte, `scap = pos+1` | at pos=1M ~4.0 MB vs ~99 KB max per block (sm_89): the launch fails around 12-60k positions |
| KV cache | `n_layer_full x 2 x n_head_kv x (head_dim+4)` byte with `--kv-q8` | see §2 |
| Prefill token per token | `GpuForward::step()` | ~50-90 tok/s -> 3-6 h for 1M token |

## 2. Numbers for the real model (from `src/model.h:24` + `ref/FORMULE.md` §4)

`n_head_kv = 2`, `head_dim = 256`, `n_layer_full = 10` (il = 3, 7, ..., 39).

- KV Q8: `10 x 2 x 2 x (256+4)` = **10.4 KB/token** -> 10.4 GB at 1M, 1.3 GB at 128k.
- KV fp32: `10 x 2 x 2 x 256 x 4` = **40 KB/token** -> 40 GB at 1M.
- Indexer cache (new cost, must be budgeted): the reference stores per cell `raw key | pooled key` = `2*idx_dim` slots.
  - naive fp32: `10 x 2 x 128 x 4` = 10.24 KB/token -> 10 GB at 1M (doubles the KV).
  - lean layout (raw Q8 = 132 B + pooled only every 4 cells = 128 B/4): ~1.6 KB/token -> **1.6 GB at 1M**.
  - the pooled keys alone are `n_pool = n/4` rows: 128 B x 4 heads... no, one pooled key per block per layer = `10 x 128 x 4 / 4` = 1.28 KB/token.
- Conclusion: with Q8 everywhere, 1M context costs ~12 GB (KV + indexer), which competes directly with the experts in VRAM. The `kv_host` / `--expert-list` spill logic already in `forward_cuda.h:27` is the right lever.

## 3. Semantics of the indexer (from `build_qsa_sel`, must be reproduced exactly)

1. `k_raw = index_k_proj . cur` -> `idx_dim = 128` float per token; the cache row is `raw | pooled` (pooling precedes norm and rotation, so the raw key gets neither).
2. Pool: mean of the `kpool = 4` raw keys of a block, in **sequence order** (`indexer_kpool_by_order = true`), then RMS-norm with `index_k_norm`, then RoPE at the position of the **first member** of the block.
3. `q = index_q_proj . cur` -> `[idx_dim, n_idx_h=4]`, RMS-norm with `index_q_norm`, RoPE at the token position.
4. `score[p, t] = sum_h relu(q_h . pooled_p) * 1/sqrt(idx_dim)`, masked causal (`pool_mask`).
5. `n_top_pool = min(n_pool, top_k/kpool = 512)`; `top_k` = the n_top_pool best pools per token, **unordered**.
6. Selection = the cells of the picked pools + the **incomplete tail always kept** (`indexer_kpool_select_tail = true`); `n_sel = kpool*n_top_pool + kpool - 1`.
7. Attention = dense GQA over the selected cells only (`build_attn_qsa`), same `kq_scale`, same `sigmoid(gate)` post-scale.
8. "full" vs "shared" indexer: `is_indexer_full_layer` - shared layers reuse the `last_top_k` of the preceding full layer. Must read the GGUF `attention.indexer.types` to know which of the 10 full layers compute their own selection.

## 4. Design of the GPU path

```mermaid
flowchart TD
  A[cur 2048 float] --> B[k_idx_proj: matvec idx_k_proj -> k_raw 128]
  A --> C[k_idx_q: matvec idx_q_proj -> q 4x128 + rmsnorm + rope]
  B --> D[k_idx_cache: write raw row in cell pos]
  D --> E[k_pool_build: mean of 4 raw -> rmsnorm -> rope at first member]
  C --> F[k_idx_score: relu dot product q_h . pooled_p -> score n_pool]
  E --> F
  F --> G[k_idx_topk: top 512 per token -> sel_idx n_sel]
  G --> H[k_attn_sparse: two-pass attention over sel_idx]
  H --> I[attn_output proj]
```

Two-pass / split-K attention replaces the shared `sc[]` array: pass 1 computes running max+sum online over the selected cells (no `O(pos)` shared), pass 2 accumulates `sum p*V` with a split-K over the `n_sel` axis. `n_sel <= 2052` is constant in size, so the old dense kernel becomes unnecessary beyond 2048.

## 5. Stages (each one compilable and testable before the next)

1. **CPU oracle** in `forward_cpu.cpp`: implement `indexer_sel` + sparse `full_attn` unoptimized, raise `max_ctx`. Gives a numeric reference for the GPU kernels.
2. **Indexer data**: add `idx_k_raw` cache + pooled-key buffers to `GpuForward` (host or device, Q8 optional), plus the GGUF keys `attention.indexer.types` in `model.h`.
3. **Indexer kernels**: `k_idx_q`, `k_idx_pool`, `k_idx_score` (small: `n_pool` scores, `idx_dim=128`, 4 heads). Validate vs the CPU oracle at ctx 4096 and 8192.
4. **Top-k + selection list**: `k_idx_topk` producing `sel_idx[n_sel]` per token; reuse the pattern of `k_router_topk` in `forward_cuda.cu:415` (bitonic / threshold selection), and the tail rule.
5. **Sparse attention kernel**: `k_attn_sparse` over `sel_idx`, two-pass, no `O(pos)` shared memory. Validate vs dense at ctx <= 2048 (must be bit-identical there, since the selection covers everything).
6. **Batched prefill**: process the prompt in chunks of N tokens (the model is already token-parallel in the reference graph); this is the 3-6 h -> minutes win.
7. **Memory policy**: indexer cache Q8 + `kv_host`/expert-list rebalancing for the 1M target.

## 6. Risks

- The top-k of the reference is unordered and the mask path uses a scatter with a "dump row" trick (`qwen4exp.cpp:945-983`) to avoid overlapping writes. A GPU kernel must not copy that trick literally; produce the sorted-or-unordered list directly.
- `is_indexer_full` / `last_top_k` sharing: if the real GGUF has shared indexers, computing one per full layer is wrong (and expensive). Read the metadata first.
- RoPE of the pooled key uses the position of the first member, not the mean position - easy to get wrong.
- The `pool_mask` causal rule for partial blocks at the tail is subtle.
