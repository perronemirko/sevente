# Plan: ripensare la arkhitektura di `src/forward_cuda.cu` (split multi-TU)

## Problem

`src/forward_cuda.cu` e' 3998 riga e' mixing di **two concerns** in one translation unit:

| Range | Concern | Righe |
|-------|---------|-------|
| 23–2069 | `namespace gk`: ALL `__global__`/`__device__` kernels (matvec, GEMM, MoE, attention, DeltaNet, QSA, PLE, HC, MTP) | ~2050 |
| 2071–2123 | `namespace gdet`: host launch helpers (`Dev`, `cdiv`, `pick_nl`, `mv_block`) | ~50 |
| 2124–2927 | `struct GpuForward::Impl` (pimpl) with ALL methods inline: allocation, orchestration, graph, state | ~800 |
| 2928–3497 | `GpuForward` ctor + `rebalance_experts` | ~570 |
| 3498–3949 | **`prefill()` batched path** (parallel `pb_*` scratch + `k_*_b` kernels) | ~450 |
| 3949–3998 | MTP + `test_matvec` | ~50 |

## Constraints (verified)

1. **Emulator build**: `tests/emu_build.sh` + `tests/emu_forward_cuda.cpp` compile the SAME source as C++ with `-DQ4_CUDA_EMU` (single TU today). The split must keep the emulator working: in emu mode `__global__` expands to nothing, so kernels become ordinary linkable functions — cross-TU calls work via declarations.
2. **`Q4_LAUNCH`**: in real CUDA expands to `kernel<<<...>>>` → any TU that launches kernels must be compiled by **nvcc**. So orchestration/prefill TUs stay `.cu` (nvcc), not `.cpp`.
3. **CUDA separate compilation**: launching a kernel declared in a header but defined in another `.cu` is standard and supported.
4. **pimpl**: `struct GpuForward::Impl` is defined inside the `.cu`. For multi-TU it must move to a real header `forward_cuda_impl.h` (data members + method prototypes), definitions out-of-line.
5. Shared symbols that must go in headers: `gk::` kernel declarations, `kRed`, `kGemmBR/BT/LD`, `MvSeg/MvMulti`, `gdet::` helpers, `kBucket`.

## Target architecture

```
src/forward_cuda.h                  UNCHANGED (public interface)
src/forward_cuda_impl.h             NEW  struct GpuForward::Impl: data members + method prototypes
src/forward_cuda_kernels.h          NEW  extern "C++"-safe: declarations of gk:: kernels + shared constants + MvMulti
src/forward_cuda_kernels.cu         NEW  namespace gk: ALL kernel definitions (~2050 riga)
src/forward_cuda_launch.h           NEW  namespace gdet (Dev, pick_nl, mv_block...) header-only inline
src/forward_cuda_orchestration.cu   NEW  Impl methods out-of-line: alloc/upload, mv, hc_mix, deltanet,
                                          full_attn, moe, ple_block, body, run_graph, state_*
src/forward_cuda_prefill.cu         NEW  pb_* scratch + prefill() batched path (~450 riga)
src/forward_cuda.cu                 THIN ctor + dtor + step() + rebalance_experts + MTP + test_matvec (~650 riga)
```

Every `.cu` includes `forward_cuda.h` + `forward_cuda_impl.h` + `forward_cuda_kernels.h` + `forward_cuda_launch.h`.

## Mermaid

```mermaid
graph TD
    H[forward_cuda.h public API] --> IMPL[forward_cuda_impl.h struct Impl decl]
    H --> IMPL
    K[forward_cuda_kernels.cu namespace gk] --> KH[forward_cuda_kernels.h kernel decls]
    KH --> ORCH[forward_cuda_orchestration.cu Impl methods]
    KH --> PF[forward_cuda_prefill.cu batched prefill]
    KH --> CORE[forward_cuda.cu ctor + step + MTP]
    LH[forward_cuda_launch.h gdet helpers] --> ORCH
    LH --> PF
    LH --> CORE
    IMPL --> ORCH
    IMPL --> PF
    IMPL --> CORE
    ORCH --> LINK[q4gpu static lib]
    PF --> LINK
    CORE --> LINK
    K --> LINK
```

## Build changes

- **CMakeLists.txt**: `add_library(q4gpu STATIC src/forward_cuda.cu src/forward_cuda_kernels.cu src/forward_cuda_orchestration.cu src/forward_cuda_prefill.cu)` (all CUDA, arch 89).
- **tests/emu_build.sh**: compile the 4 `.cu` as C++ `-DQ4_CUDA_EMU` with g++ and link them together (replace the single generated TU).
- `tests/emu_forward_cuda.cpp` becomes unnecessary or turns into a tiny `#define Q4_CUDA_EMU` shim; keep it compiling nothing but the license.

## Ordering / safety notes

- `Impl` data members stay in the header (they are the shared state); only method *definitions* move.
- Anonymous-namespace helpers inside `gk` (e.g. `row_dot`, `block_sum`, `quant_seg`, `dq8`, `xload`) stay in `kernels.cu` — not needed elsewhere.
- `k_attn_pf` / `k_attn_pf_q8` (fused prefill attention) are launched only from the prefill TU but defined in kernels.cu — fine via header declarations.
- Verify no ODR clash: `kGemm*` constants used by host grid math must be `constexpr` in the header.

## Todo (execution order)

1. Create `src/forward_cuda_kernels.h` (kernel declarations + shared constants + `MvMulti`).
2. Create `src/forward_cuda_kernels.cu` (move `namespace gk` verbatim, include the new header).
3. Create `src/forward_cuda_launch.h` (move `namespace gdet` header-only).
4. Create `src/forward_cuda_impl.h` (Impl data members + method prototypes; remove inline bodies).
5. Create `src/forward_cuda_orchestration.cu` (out-of-line Impl method definitions).
6. Create `src/forward_cuda_prefill.cu` (pb scratch + `prefill()`).
7. Rewrite `src/forward_cuda.cu` thin (ctor, step, rebalance, MTP, test_matvec).
8. Update `CMakeLists.txt` (`q4gpu` multi-source).
9. Update `tests/emu_build.sh` (multi-TU emu link).
10. Verify: `sh tests/emu_build.sh /tmp/mini /tmp/dq` passes (golden reference unchanged) and `make_89.sh --no-build`-style CUDA build compiles.
