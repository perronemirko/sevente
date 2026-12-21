// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_kernels.h - declarations dei kernel di namespace gk + shared constants,
// so i host TU (orchestration/prefill/thin) can launch them (CUDA separate compilation).
#pragma once
#include <cstdint>
#include <cstddef>
namespace q4 {
namespace gk {
constexpr size_t kRed = 32 * sizeof(float);   // scratch per le riduzioni di blocco
struct MvSeg {
    const uint8_t* w;
    float* y;
    int64_t rb;
    int type, rows, nl, b0;
};
struct MvMulti {
    MvSeg s[4];
    int n;
};
constexpr int kGemmBR = 64, kGemmBT = 64, kGemmKS = 32, kGemmThreads = 256;
constexpr int kGemmLD = kGemmKS + 4;   // pitch shared (float): 36 => LDS.128 senza conflitti di banco
constexpr size_t kGemmSmem = (size_t)(kGemmBR + kGemmBT) * kGemmLD * sizeof(float);
constexpr int kAttnChunk = 512;   // token per blocco nello split-K
constexpr int kMaxG = 8;

__global__ void k_matvec(int type, const uint8_t* w, int64_t row_bytes, int K, int rows, const float* x, float* y, int nl);
// k_matvec con offset di riga da device (graph mode): y[*dpos * row_stride + r]
__global__ void k_matvec_pos(int type, const uint8_t* w, int64_t row_bytes, int K, int rows,
                             const float* x, float* y, int nl, const int* dpos, int64_t row_stride);
__global__ void k_matvec_multi(MvMulti m, int K, const float* x);
__global__ void k_matvec_batch(int type, const uint8_t* w, int64_t row_bytes, int K, int rows,
                               const float* x, float* y, int batch, int nl);
__global__ void k_gemm_batch(int type, const uint8_t* w, int64_t row_bytes, int K, int rows,
                             const float* x, float* y, int T);
__global__ void k_moe_bucket(const int* ids, int ids_stride, int T, int K, int NE, int btm,
                             int* eoff, int* list, int* tiles, int* ntiles);
__global__ void k_moe_gate_up_grp(int tg, int tu, const uint8_t* const* gtab, const uint8_t* const* utab,
                                  const int* eoff, const int* list, const int* tiles, const int* ntiles,
                                  int K, int E, int FF, int64_t rbg, int64_t rbu, int btm,
                                  const float* x, float* h);
__global__ void k_moe_down_grp(int td, const uint8_t* const* dtab, const int* eoff, const int* list, const int* tiles,
                               const int* ntiles, int FF, int E, int64_t rbd, int btm, const float* h, float* o);
__global__ void k_moe_gate_up(int tg, int tu, const uint8_t* const* gtab, const uint8_t* const* utab, const int* ids,
                              int K, int FF, int64_t rbg, int64_t rbu, const float* x, float* h, int nl);
__global__ void k_moe_down(int td, const uint8_t* const* dtab, const int* ids, int FF, int E, int64_t rbd, const float* h,
                           float* o, int nl);
__global__ void k_moe_combine(const float* o, const float* wts, const float* osh, const float* sg, float* out, int E, int K);
__global__ void k_silu_mul(float* g, const float* u, int n);
__global__ void k_moe_gate_up_batch(
    int tg, int tu,
    const uint8_t* const* gtab,
    const uint8_t* const* utab,
    const int* ids, int ids_stride,
    int E, int FF,
    int64_t rbg, int64_t rbu,
    const float* x, float* h, int nl)
;
__global__ void k_moe_down_batch(
    int td,
    const uint8_t* const* dtab,
    const int* ids, int ids_stride,
    int FF, int E, int64_t rbd,
    const float* h, float* o, int nl)
;
__global__ void k_moe_down_combine_batch(
    int td,
    const uint8_t* const* dtab,
    const int* ids, int ids_stride,
    const float* wts, int wts_stride,
    int FF, int E, int K, int64_t rbd,
    const float* h, const float* osh, const float* sg,
    float* out, int nl)
;
__global__ void k_silu_mul_batch(float* g, const float* u, int n)
;
__global__ void k_shared_gate_up_batch(
    int tg, int tu,
    const uint8_t* wg, const uint8_t* wu,
    int E, int FS, int64_t rbg, int64_t rbu,
    const float* x, float* g, float* u, int nl)
;
__global__ void k_moe_combine_batch(
    const float* o,
    const float* wts, int wts_stride,
    const float* osh, const float* sg,
    float* out, int E, int K)
;
__global__ void k_router_topk(const float* logits, int NE, int K, int* ids, float* wts);
__global__ void k_router_topk_batch(
    const float* logits, int NE, int K,
    int* ids, float* wts, int stride, int batch
);
__global__ void k_rmsnorm_g(const float* x, const float* w, float* y, int n, int w_stride, float eps);
__global__ void k_l2norm_g(const float* x, float* y, int n, float eps);
// MTP fusion: rmsnorm(enorm) + rmsnorm(hnorm) + concat in un solo kernel
// en: [E] embedding normalizzato, hn: [HC] trunk residual normalizzato
// out: [hc * 2E] concatenazione [en ; hn_s] per ogni stream s
__global__ void k_mtp_norm_cat(const float* emb, const float* enorm, const float* tres, const float* hnorm,
                                float* en_out, float* hn_out, float* cat_out, int E, int HC, int hc, float eps);
__global__ void k_bcast(const float* emb, float* res, int E, int hc);
__global__ void k_hc_lo(const float* li, float* lo, float* inj, int n_lo, int n_inj, float inv_hc);
__global__ void k_hc_mix(const float* xn, const float* gate, float* cur, int E, int hc);
__global__ void k_hc_combine(float* res, const float* blk, const float* inj, int E, int hc);
__global__ void k_dn_gates(const float* ba, const float* dt_bias, const float* ssm_a, float* beta, float* g, int nv);
__global__ void k_dn_conv(const float* qkv, const float* cw, float* st, float* out, int conv_dim, int kc);
__global__ void k_dn_recur(float* S_state, const float* conv, const float* g, const float* beta, float* o, int nk, int S,
                           int key_dim);
__global__ void k_dn_norm(const float* o, const float* z, const float* w, float* fin, int S, float eps);
// Variante silu (qwen35moe: build_norm_gated = ggml_silu; qwen4exp usa sigmoid in k_dn_norm).
__global__ void k_dn_norm_silu(const float* o, const float* z, const float* w, float* fin, int S, float eps);
__global__ void k_attn_prep(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                            float* q_out, float* gate_out, float* kcache, float* vcache, int nh, int Dh, int kvd, int rd,
                            int pos_arg, const int* dpos, float base, float eps);
__global__ void k_attn_part(const float* q, const float* kcache, const float* vcache, float* pm, float* pl, float* pacc,
                            int nh, int nkv, int Dh, int kvd, int pos_arg, const int* dpos, int ns, float scale);
__global__ void k_attn_part_q8(const float* q, const uint8_t* kq, const uint8_t* vq, float* pm, float* pl, float* pacc,
                               int nh, int nkv, int Dh, int pos_arg, const int* dpos, int ns, float scale, int seg);
__global__ void k_attn_comb(const float* pm, const float* pl, const float* pacc, const float* gate, float* out, int Dh, int ns);
// Batched variant: grid = (nh, 1, T), blockIdx.z = token. pm/pl/pacc: [T][nh][ns], gate/out: [T][nh][Dh].
__global__ void k_attn_comb_batch(const float* pm, const float* pl, const float* pacc, const float* gate, float* out, int Dh, int ns);
__global__ void k_attn_decode(const float* q, const float* kcache, const float* vcache, const float* gate, float* out,
                              int nh, int nkv, int Dh, int kvd, int pos_arg, const int* dpos, int tile, float scale);
__global__ void k_attn_prep_q8(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                               float* q_out, float* gate_out, uint8_t* kq, uint8_t* vq, int nh, int Dh, int kvd, int rd,
                               int pos_arg, const int* dpos, float base, float eps, int nkv, int seg);
__global__ void k_attn_decode_q8(const float* q, const uint8_t* kq, const uint8_t* vq, const float* gate, float* out,
                                 int nh, int nkv, int Dh, int kvd, int pos_arg, const int* dpos, int tile, float scale,
                                 int seg);
__global__ void k_idx_q(const float* qraw, const float* qn, float* q, int pos_arg, const int* dpos,
                        float base, float eps, int D, int rd);
// Batched variant (QSA per-token prefill): grid = (n_idx_h, T), token t = blockIdx.y a pos0+t.
// qraw/q: [T][n_idx_h*D].
__global__ void k_idx_q_b(const float* qraw, const float* qn, float* q, int pos0,
                          float base, float eps, int D, int rd);
__global__ void k_idx_pool(const float* raw_cache, const float* kn, float* pooled, int p0,
                           float base, float eps, int D, int rd, int kpool, const int* dpos);
__global__ void k_idx_topk(const float* score, int n_pool, int n_top, int* sel, int* sel_n,
                           const int* dpos, int kpool, int n_pool_cap);
// Batched top-k (QSA per-token prefill): grid = (1, B), un blocco per token.
// score: [B][n_pool], sel: [B][n_top], sel_n: [B].
__global__ void k_idx_topk_b(const float* score, int n_pool, int n_top, int* sel, int* sel_n, int kpool);
__global__ void k_attn_sparse(const float* q, const float* kcache, const float* vcache,
                              const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                              int nh, int nkv, int Dh, int kvd, int ns, float scale);
__global__ void k_attn_sparse_q8(const float* q, const uint8_t* kq, const uint8_t* vq,
                                 const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                                 int nh, int nkv, int Dh, int seg, int ns, float scale);

// Batched sparse attention: T query per head (prefill sparse path).
// q: [T][nh][Dh], kcache/vcache: [max_ctx][kvd], sel_cell: [T][kSelMax] (stride kSelMax), sel_n: [T]
// — selection PER-TOKEN (top-k proprio + coda propria, come la reference pool_mask[n_pool, n_tokens]).
// pm/pl/pacc: [T][nh][ns] — one softmax state per token per head
// pos0: posizione del PRIMO token del chunk; il token t (blockIdx.z) sta in pos0+t e vede solo
// celle c <= pos0+t (mask causale per-token: rete di sicurezza, la selection gia' esclude il futuro).
// Same split-K, fixed smem as k_attn_sparse (kAttnChunk + Dh + 32 float).
__global__ void k_attn_sparse_batch(const float* q, const float* kcache, const float* vcache,
                                    const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                                    int nh, int nkv, int Dh, int kvd, int T, int ns, int pos0, float scale);
__global__ void k_attn_sparse_batch_q8(const float* q, const uint8_t* kq, const uint8_t* vq,
                                       const int* sel_cell, const int* sel_n, float* pm, float* pl, float* pacc,
                                       int nh, int nkv, int Dh, int seg, int T, int ns, int pos0, float scale);

__global__ void k_sel_expand(const int* sel_pool, const int* n_top_i, int kpool, int pos_arg,
                             const int* dpos, int* cells, int* n_cells);
// Batched expand (QSA per-token prefill): grid = (1, B), un blocco per token.
// sel_pool: [B][n_top], cells: [B][kSelMax], n_cells: [B].
__global__ void k_sel_expand_b(const int* sel_pool, const int* n_top_i, int kpool, int pos0,
                               int* cells, int* n_cells, int stride);
__global__ void k_idx_score(const float* q, const float* pooled, float* score, int pos_arg, const int* dpos,
                            int n_idx_h, int D, int kpool, float scale);
// Batched score (QSA per-token prefill): grid = (n_pool, B), causal mask per-token.
// q: [B][n_idx_h*D], pooled: [n_pool][D], score: [B][n_pool].
__global__ void k_idx_score_b(const float* q, const float* pooled, float* score, int pos0,
                              int n_idx_h, int D, int kpool, float scale);
__global__ void k_ple_gate(const float* key, const float* value, const float* res, const float* nk, const float* nq,
                           float* gated, int E, float eps);
__global__ void k_ple_conv(const float* norm, const float* cw, float* ring, float* out, int HC, int kern, int dil, int L, int t_arg,
                           const int* dpos);
__global__ void k_add2(float* r, const float* a, const float* b, int n);
__global__ void k_res_add(float* res, const float* blk, int n);   // res += blk (sicura con aliasing)
__global__ void k_mtp_cat(const float* en, const float* hn, float* out, int E, int hc);
// batched residual add (qwen3.6 prefill): res/blk [T][n], grid = (cdiv(n, blockDim), T)
__global__ void k_res_add_b(float* res, const float* blk, int n);
// batched norm silu (qwen3.5moe: build_norm_gated = ggml_silu): o/fin [T][o_stride], z [T][z_stride], grid = (nv, T)
__global__ void k_dn_norm_b_silu(const float* o, const float* z, const float* w, float* fin, int S, float eps, int o_stride, int z_stride);
__global__ void k_rmsnorm_gb(const float* x, const float* w, float* y, int n, int w_stride, float eps);
__global__ void k_hc_lo_b(const float* li, float* lo, float* inj, int n_lo, int n_inj, float inv_hc);
__global__ void k_hc_mix_b(const float* xn, const float* gate, float* cur, int E, int hc);
__global__ void k_hc_combine_b(float* res, const float* blk, const float* inj, int E, int hc);
__global__ void k_bcast_b(const float* emb, float* res, int E, int hc);
__global__ void k_dn_gates_b(const float* ba, const float* dt_bias, const float* ssm_a, float* beta, float* g, int nv);
__global__ void k_dn_conv_b(const float* qkv, const float* cw, float* st, float* out, int conv_dim, int kc, int T, int qkv_stride);
__global__ void k_l2norm_gb(const float* x, float* y, int n, float eps, int stride);
__global__ void k_dn_recur_seq(float* S_state, const float* conv, const float* g, const float* beta, float* o, int nk, int S,
                               int key_dim, int T, int conv_stride, int nv, int o_stride);
__global__ void k_dn_norm_b(const float* o, const float* z, const float* w, float* fin, int S, float eps, int o_stride, int z_stride);
__global__ void k_attn_prep_b(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                              float* q_out, float* gate_out, float* kcache, float* vcache, int nh, int Dh, int kvd, int rd,
                              int pos0, float base, float eps);
__global__ void k_attn_prep_q8_b(const float* qf, const float* kraw, const float* vraw, const float* qnw, const float* knw,
                                 float* q_out, float* gate_out, uint8_t* kq, uint8_t* vq, int nh, int Dh, int kvd, int rd,
                                 int pos0, float base, float eps, int nkv, int seg);
__global__ void k_attn_pf(const float* q, const float* kcache, const float* vcache, const float* gate, float* out,
                          int nh, int nkv, int Dh, int kvd, int pos0, int tile, float scale);
__global__ void k_attn_pf_q8(const float* q, const uint8_t* kq, const uint8_t* vq, const float* gate, float* out,
                             int nh, int nkv, int Dh, int pos0, int tile, float scale, int seg);

// attention di prefill a tile (flash, esatta FP32): vedi forward_cuda_kernels.cu. block = 256 thread.
constexpr int kFlBR = 64, kFlBK = 64, kFlKS = 32, kFlLD = kFlKS + 4, kFlPS = 65, kFlVK = 16;
constexpr size_t kFlSmem = (size_t)(kFlBR * kFlLD + kFlBK * kFlLD + kFlBR * kFlPS + 2 * kFlBR) * sizeof(float);
// QSA stage 4/5: selection (top-k pools) + sparse attention over the selected cells.
// k_idx_topk smem: red[32] float (block reductions) + bcast[1] + pad + cnts[bd] int (per-thread
// scan counters). No histogram, no atomics: the emulator provides only block reductions.
// bd = kSmBlock (128 real / 32 emu): size for the worst case, 64 float + 128 int.
constexpr size_t kIdxTopkSmem = (size_t)(64 + 128) * sizeof(float);
constexpr int kIdxIters = 40;   // binary-search iterations in k_idx_topk
constexpr int kSelMax = 4 * 512 + 4;   // n_sel ceiling: kpool*n_top_pool + kpool - 1 (top_k=2048, kpool=4)
#define Q4_FLASH_DECL(NAME)                                                                                            \
    __global__ void NAME(const float* q, const uint8_t* kq, const uint8_t* vq, const float* kf, const float* vf,      \
                         const float* gate, float* out, int nh, int nkv, int T, int kvd, int pos0, float scale,       \
                         int seg);
Q4_FLASH_DECL(k_attn_flash_q8_256)
Q4_FLASH_DECL(k_attn_flash_q8_128)
Q4_FLASH_DECL(k_attn_flash_f32_256)
Q4_FLASH_DECL(k_attn_flash_f32_128)
#undef Q4_FLASH_DECL

#ifndef Q4_CUDA_EMU
// attention di prefill con tensor core (mma.sync m16n8k16 fp16, accumulo FP32; Q4_PF_FLASH=2). block = 256 thread, stessa griglia del flash FP32.
constexpr size_t tc_smem(int dh) { return (size_t)32 * (dh + 8) * 2 + 64 * 36 * 4 + 64 * 40 * 2 + 2 * 64 * 4; }
#define Q4_FLASH_TC_DECL(NAME)                                                                                         \
    __global__ void NAME(const float* q, const uint8_t* kq, const uint8_t* vq, const float* kf, const float* vf,      \
                         const float* gate, float* out, int nh, int nkv, int T, int kvd, int pos0, float scale,       \
                         int seg);
Q4_FLASH_TC_DECL(k_attn_flash_tc_q8_256)
Q4_FLASH_TC_DECL(k_attn_flash_tc_q8_128)
Q4_FLASH_TC_DECL(k_attn_flash_tc_f32_256)
Q4_FLASH_TC_DECL(k_attn_flash_tc_f32_128)
#undef Q4_FLASH_TC_DECL
#endif
}  // namespace gk
}  // namespace q4
