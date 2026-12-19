// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cpu.cpp - forward FP32 di REFERENCE per qwen35moe (Qwen3.6-35B-A3B). Single-stream pre-norm
// GDN hybrid: linear (DeltaNet) attention on il % full_attention_interval != 0, full attention on the
// multiples; MoE every layer; MTP draft block. NO hyper-connections, NO PLE, NO QSA indexer.
// GDN math mirrors ref/delta-net-base.cpp (gated_delta_net_ext) and the qwen4exp deltanet (same delta rule).
#include "forward_cpu.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "dequant.h"
#include "ops.h"

namespace q4 {

Q36Forward::Q36Forward(const Model& m, int max_ctx, bool kv_q8, bool kv_q4) : m_(m), h_(m.hp), max_ctx_(max_ctx),
    kv_q8_(kv_q8 || kv_q4), kv_q4_(kv_q4) {
    E_ = h_.n_embd;
    kc_ = h_.ssm_conv;
    key_dim_ = h_.ssm_state * h_.ssm_n_group;
    val_dim_ = h_.ssm_state * h_.ssm_dt_rank;
    conv_dim_ = 2 * key_dim_ + val_dim_;
    qh_ = h_.head_dim * h_.n_head;
    kvd_ = h_.head_dim * h_.n_head_kv;
    // Q4_KV_Q4 ha la precedence su Q4_KV_Q8: lae lae e' Q4 si both are requested.
    kv_seg_ = kv_q4_ ? h_.head_dim / 2 + 4 : h_.head_dim + 4;   // byte di un segment: Q4/Q8
    if (h_.ssm_dt_rank % h_.ssm_n_group != 0) throw std::runtime_error("v heads non multiple of k heads");
    if (h_.hc != 0) throw std::runtime_error("qwen35moe forward: hyper_connection.count must be 0");

    conv_st_.resize(h_.n_layer);
    ssm_st_.resize(h_.n_layer);
    kc_cache_.resize(h_.n_layer);
    vc_cache_.resize(h_.n_layer);
    kq8_.resize(h_.n_layer);
    vq8_.resize(h_.n_layer);
    full_idx_.assign(h_.n_layer, -1);
    for (int il = 0; il < h_.n_layer; ++il) {
        if (h_.recr(il)) {
            conv_st_[il].assign((size_t)(kc_ - 1) * conv_dim_, 0.0f);
            ssm_st_[il].assign((size_t)h_.ssm_dt_rank * h_.ssm_state * h_.ssm_state, 0.0f);
        } else if (kv_q8_) {
            const size_t nseg = (size_t)max_ctx_ * h_.n_head_kv;
            kq8_[il].assign(nseg * (size_t)kv_seg_, 0);
            vq8_[il].assign(nseg * (size_t)kv_seg_, 0);
        } else {
            kc_cache_[il].assign((size_t)max_ctx_ * kvd_, 0.0f);
            vc_cache_[il].assign((size_t)max_ctx_ * kvd_, 0.0f);
        }
    }
    if (kv_q8_) {
        ktmp_.assign(kvd_, 0.0f); vtmp_.assign(kvd_, 0.0f);
        kdec_.assign(kvd_, 0.0f); vdec_.assign(kvd_, 0.0f);
    }
    // QSA indexer oracle: raw key per token + pooled key per block (full-attention layers only).
    idx_dim_ = h_.idx_head_size;
    idx_n_head_ = h_.idx_n_head;
    idx_kpool_ = h_.idx_kpool;
    if (idx_dim_ > 0 && idx_kpool_ > 0) {
        const int n_pool_cap = (max_ctx_ + idx_kpool_ - 1) / idx_kpool_;
        idx_raw_.resize(h_.n_layer);
        idx_pool_.resize(h_.n_layer);
        for (int il = 0; il < h_.n_layer; ++il) {
            if (h_.recr(il)) continue;
            idx_raw_[il].assign((size_t)max_ctx_ * idx_dim_, 0.0f);
            idx_pool_[il].assign((size_t)n_pool_cap * idx_dim_, 0.0f);
        }
        iqraw_.assign((size_t)idx_n_head_ * idx_dim_, 0.0f);
        iq_.assign((size_t)idx_n_head_ * idx_dim_, 0.0f);
        iscore_.assign((size_t)n_pool_cap, 0.0f);
        tmp_.assign((size_t)idx_dim_, 0.0f);   // scratch for the pooled-key mean
    }
    res_.assign(E_, 0.0f);

    // MTP draft block: il = n_layer (present only if the model ships nextn_predict_layers >= 1).
    if (h_.n_nextn > 0 && h_.n_layer_all > h_.n_layer &&
        m_.layers[h_.n_layer].nextn_eh_proj && m_.layers[h_.n_layer].nextn_enorm &&
        m_.layers[h_.n_layer].nextn_hnorm && m_.layers[h_.n_layer].nextn_shared_head_norm) {
        mtp_il_ = h_.n_layer;
        m_kc_.assign((size_t)max_ctx_ * kvd_, 0.0f);
        m_vc_.assign((size_t)max_ctx_ * kvd_, 0.0f);
        m_res_.assign(E_, 0.0f);
        m_cur_.assign(E_, 0.0f);
        m_blk_.assign(E_, 0.0f);
        m_en_.assign(E_, 0.0f);
        m_hn_.assign(E_, 0.0f);
        m_eh_.assign(2 * E_, 0.0f);
        m_qf_.assign(2 * qh_, 0.0f);
        m_q_.assign(qh_, 0.0f);
        m_gate_.assign(qh_, 0.0f);
        m_kraw_.assign(kvd_, 0.0f);
        m_vraw_.assign(kvd_, 0.0f);
        m_att_.assign(qh_, 0.0f);
        m_sc_.assign((size_t)max_ctx_ + 1, 0.0f);
        m_probs_.assign(h_.n_expert, 0.0f);
        m_g_.assign(h_.n_ff_exp, 0.0f);
        m_u_.assign(h_.n_ff_exp, 0.0f);
        m_o_.assign(E_, 0.0f);
        m_gs_.assign(h_.n_ff_shexp, 0.0f);
        m_us_.assign(h_.n_ff_shexp, 0.0f);
    }
}

void Q36Forward::reset() {
    pos_ = 0;
    for (auto& v : conv_st_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : ssm_st_) std::fill(v.begin(), v.end(), 0.0f);
    mtp_reset();
}

// ------------------------------------------------------------------ DeltaNet / GDN (linear attention)
void Q36Forward::deltanet(int il, const float* cur, float* out) {
    const Layer& L = m_.layers[il];
    const int S = h_.ssm_state, nk = h_.ssm_n_group, nv = h_.ssm_dt_rank;

    // q|k|v from attn_qkv, z (output gate) from attn_gate (split tensors, unlike qwen4exp's packed attn_qkv_gate).
    std::vector<float> qkv((size_t)conv_dim_);
    matvec(*L.attn_qkv, 0, conv_dim_, cur, qkv.data());
    std::vector<float> z((size_t)val_dim_);
    matvec(*L.attn_gate, 0, val_dim_, cur, z.data());
    // q at [0, key_dim), k at [key_dim, 2*key_dim), v at [2*key_dim, conv_dim) inside qkv.

    // beta from ssm_beta, alpha (decay pre-activation) from ssm_alpha (split, unlike qwen4exp's ssm_beta_alpha).
    std::vector<float> ba_beta(nv), ba_alpha(nv);
    matvec(*L.ssm_beta, 0, nv, cur, ba_beta.data());
    matvec(*L.ssm_alpha, 0, nv, cur, ba_alpha.data());
    const float* dt_bias = f32_data(L.ssm_dt_bias);
    const float* ssm_a = f32_data(L.ssm_a);
    std::vector<float> beta(nv), g(nv);
    for (int hh = 0; hh < nv; ++hh) {
        beta[hh] = sigmoidf_(ba_beta[hh]);
        g[hh] = softplusf_(ba_alpha[hh] + dt_bias[hh]) * ssm_a[hh];
    }

    // conv causale depthwise: column = [state (kc-1), current]; state = last kc-1 columns (pre-conv)
    const float* cw = f32_data(L.ssm_conv1d);   // [kc, conv_dim]: cw[ch * kc + i]
    std::vector<float>& cs = conv_st_[il];
    std::vector<float> conv(conv_dim_);
    for (int ch = 0; ch < conv_dim_; ++ch) {
        float a = 0;
        for (int i = 0; i < kc_ - 1; ++i) a += cw[(size_t)ch * kc_ + i] * cs[(size_t)i * conv_dim_ + ch];
        a += cw[(size_t)ch * kc_ + (kc_ - 1)] * qkv[ch];
        conv[ch] = siluf_(a);
    }
    for (int i = 0; i + 1 < kc_ - 1; ++i)
        std::memcpy(cs.data() + (size_t)i * conv_dim_, cs.data() + (size_t)(i + 1) * conv_dim_, sizeof(float) * conv_dim_);
    std::memcpy(cs.data() + (size_t)(kc_ - 2) * conv_dim_, qkv.data(), sizeof(float) * conv_dim_);

    // q, k: l2norm per head
    std::vector<float> q((size_t)key_dim_), k((size_t)key_dim_);
    for (int hh = 0; hh < nk; ++hh) {
        l2norm(conv.data() + (size_t)hh * S, q.data() + (size_t)hh * S, S, h_.rms_eps);
        l2norm(conv.data() + key_dim_ + (size_t)hh * S, k.data() + (size_t)hh * S, S, h_.rms_eps);
    }
    const float* v = conv.data() + 2 * key_dim_;

    // gated delta net recurrent rule: head v hv uses q/k of head (hv % nk)
    const float qscale = 1.0f / std::sqrt((float)S);
    std::vector<float> o((size_t)val_dim_);
    for (int hv = 0; hv < nv; ++hv) {
        float* St = ssm_st_[il].data() + (size_t)hv * S * S;     // St[j * S + i], j = dim v, i = dim k
        const float* qh = q.data() + (size_t)(hv % nk) * S;
        const float* kh = k.data() + (size_t)(hv % nk) * S;
        const float* vh = v + (size_t)hv * S;
        float* oh = o.data() + (size_t)hv * S;
        const float decay = std::exp(g[hv]);
        for (int j = 0; j < S; ++j) {
            float* row = St + (size_t)j * S;
            float kv = 0;
            for (int i = 0; i < S; ++i) { row[i] *= decay; kv += row[i] * kh[i]; }
            const float d = (vh[j] - kv) * beta[hv];
            float a = 0;
            for (int i = 0; i < S; ++i) { row[i] += d * kh[i]; a += row[i] * qh[i]; }
            oh[j] = a * qscale;
        }
    }

    // norm with gate: rmsnorm per head * ssm_norm * silu(z) (ref build_norm_gated: ggml_silu, not sigmoid)
    const float* sn = f32_data(L.ssm_norm);
    std::vector<float> fin((size_t)val_dim_);
    for (int hv = 0; hv < nv; ++hv) {
        float* f = fin.data() + (size_t)hv * S;
        rmsnorm(o.data() + (size_t)hv * S, sn, f, S, h_.rms_eps);
        for (int j = 0; j < S; ++j) f[j] *= siluf_(z[(size_t)hv * S + j]);
    }
    matvec(*L.ssm_out, 0, E_, fin.data(), out);
}

// ------------------------------------------------------------------ KV quantizzato per segment (Q8 o Q4)
// Nibble d-sima de la payload pb (= segment + 4): byte d/2, meta la d%2.
static inline int q4_nib_host(const uint8_t* pb, int d) { return (pb[d >> 1] >> ((d & 1) << 2)) & 15; }
void Q36Forward::quant_seg(const float* src, uint8_t* dst, int SEG) {
    float amax = 0.0f;
    for (int i = 0; i < SEG; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
    std::memcpy(dst, &scale, sizeof(float));
    int8_t* qs = (int8_t*)(dst + 4);
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
        for (int i = 0; i < SEG; ++i) {
            float val = src[i] * inv;
            int q = (int)std::nearbyintf(val);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            qs[i] = (int8_t)q;
        }
    } else {
        for (int i = 0; i < SEG; ++i) qs[i] = 0;
    }
}
// Q4 dst layout: [float scale][nibble (SEG+1)/2 byte] = SEG/2+4 byte. scale = amax/7, value = (n-8)*scale.
void Q36Forward::quant_seg_q4(const float* src, uint8_t* dst, int SEG) {
    float amax = 0.0f;
    for (int i = 0; i < SEG; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float scale = amax > 0.0f ? amax / 7.0f : 0.0f;
    std::memcpy(dst, &scale, sizeof(float));
    uint8_t* qs = dst + 4;
    const int nb = (SEG + 1) / 2;
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
        for (int i = 0; i < nb; ++i) {
            uint8_t byte = 0x88u;   // nibble 8 => value 0
            for (int k = 0; k < 2; ++k) {
                const int d = 2 * i + k;
                if (d < SEG) {
                    float v = src[d] * inv;
                    int q = (int)std::nearbyintf(v) + 8;
                    if (q > 15) q = 15; else if (q < 0) q = 0;
                    // CLEAR the nibble before writing: OR-ing into the 0x8 default would map
                    // q<8 (negative values) to q|8 = q+8, flipping negatives to positives.
                    byte = (uint8_t)((byte & ~(0x0F << (k * 4))) | (q << (k * 4)));
                }
            }
            qs[i] = byte;
        }
    } else {
        for (int i = 0; i < nb; ++i) qs[i] = 0x88u;
    }
}
void Q36Forward::dequant_seg(const uint8_t* src, float* dst, int SEG) {
    float scale;
    std::memcpy(&scale, src, sizeof(float));
    if (kv_q4_) {
        const uint8_t* pb = src + 4;
        for (int i = 0; i < SEG; ++i) dst[i] = (float)(q4_nib_host(pb, i) - 8) * scale;
    } else {
        const int8_t* qs = (const int8_t*)(src + 4);
        for (int i = 0; i < SEG; ++i) dst[i] = (float)qs[i] * scale;
    }
}

// ------------------------------------------------------------------ QSA indexer ORACLE (stage 1)
// Mirrors the GPU kernels k_idx_q/k_idx_pool/k_idx_score. Side path: computes raw key + pooled key +
// score; the attention stays dense (selection not wired yet). Always computed when the model has an indexer.
void Q36Forward::qsa_indexer(int il, const float* cur) {
    if (idx_dim_ <= 0 || idx_kpool_ <= 0) return;
    const Layer& L = m_.layers[il];
    const int D = idx_dim_, nh_i = idx_n_head_, kp = idx_kpool_;
    // raw key: project cur and write DIRECTLY into the cache cell (no norm, no rope).
    matvec(*L.idx_k_proj, 0, D, cur, idx_raw_[il].data() + (size_t)pos_ * D);
    // build the pooled key only when a block of kp cells just completed (pos+1 == multiple of kp).
    if ((pos_ + 1) % kp == 0) {
        const int p = pos_ / kp;
        float* acc = tmp_.data();
        std::fill(acc, acc + D, 0.0f);
        for (int m = 0; m < kp; ++m) {
            const float* src = idx_raw_[il].data() + (size_t)(p * kp + m) * D;
            for (int d = 0; d < D; ++d) acc[d] += src[d];
        }
        for (int d = 0; d < D; ++d) acc[d] /= (float)kp;
        rmsnorm(acc, f32_data(L.idx_k_norm), idx_pool_[il].data() + (size_t)p * D, D, h_.rms_eps);
        rope_neox(idx_pool_[il].data() + (size_t)p * D, h_.rope_dim, p * kp, h_.rope_base);
    }
    // query: project cur into scratch, then per-head RMS-norm + rope at pos.
    matvec(*L.idx_q_proj, 0, (int64_t)nh_i * D, cur, iqraw_.data());
    for (int hh = 0; hh < nh_i; ++hh) {
        rmsnorm(iqraw_.data() + (size_t)hh * D, f32_data(L.idx_q_norm), iq_.data() + (size_t)hh * D, D, h_.rms_eps);
        rope_neox(iq_.data() + (size_t)hh * D, h_.rope_dim, pos_, h_.rope_base);
    }
    // score of every live pool against the query (causal self-mask).
    const int n_pool = (pos_ + kp) / kp;   // ceil((pos+1)/kp)
    const float scale = 1.0f / std::sqrt((float)D);
    for (int p = 0; p < n_pool; ++p) {
        if (p * kp > pos_) { iscore_[p] = -INFINITY; continue; }
        const float* pp = idx_pool_[il].data() + (size_t)p * D;
        float acc = 0.0f;
        for (int hh = 0; hh < nh_i; ++hh) {
            const float* qh = iq_.data() + (size_t)hh * D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += qh[d] * pp[d];
            acc += std::max(dot, 0.0f);
        }
        iscore_[p] = acc * scale;
    }
}

// ------------------------------------------------------------------ full attention
void Q36Forward::full_attn(int il, const float* cur, float* out) {
    const Layer& L = m_.layers[il];
    const int D = h_.head_dim, nh = h_.n_head, nkv = h_.n_head_kv;
    if (pos_ >= max_ctx_) throw std::runtime_error("context over max_ctx");
    qsa_indexer(il, cur);

    // attn_q packs query|gate interleaved per head (same layout as qwen4exp).
    std::vector<float> qf((size_t)2 * qh_);
    matvec(*L.attn_q, 0, 2 * qh_, cur, qf.data());
    std::vector<float> q((size_t)qh_), gate((size_t)qh_);
    const float* qn = f32_data(L.attn_q_norm);
    for (int hh = 0; hh < nh; ++hh) {
        rmsnorm(qf.data() + (size_t)hh * 2 * D, qn, q.data() + (size_t)hh * D, D, h_.rms_eps);
        std::copy(qf.begin() + (size_t)hh * 2 * D + D, qf.begin() + (size_t)hh * 2 * D + 2 * D, gate.begin() + (size_t)hh * D);
        rope_neox(q.data() + (size_t)hh * D, h_.rope_dim, pos_, h_.rope_base);
    }
    std::vector<float> kraw(kvd_), vraw(kvd_);
    matvec(*L.attn_k, 0, kvd_, cur, kraw.data());
    matvec(*L.attn_v, 0, kvd_, cur, vraw.data());
    const float* kn = f32_data(L.attn_k_norm);
    if (kv_q8_) {
        for (int hh = 0; hh < nkv; ++hh) {
            rmsnorm(kraw.data() + (size_t)hh * D, kn, ktmp_.data() + (size_t)hh * D, D, h_.rms_eps);
            rope_neox(ktmp_.data() + (size_t)hh * D, h_.rope_dim, pos_, h_.rope_base);
        }
        std::copy(vraw.begin(), vraw.end(), vtmp_.begin());
        for (int hh = 0; hh < nkv; ++hh) {
            if (kv_q4_) {
                quant_seg_q4(ktmp_.data() + (size_t)hh * D, kq8_[il].data() + (size_t)(pos_ * nkv + hh) * kv_seg_, D);
                quant_seg_q4(vtmp_.data() + (size_t)hh * D, vq8_[il].data() + (size_t)(pos_ * nkv + hh) * kv_seg_, D);
            } else {
                quant_seg(ktmp_.data() + (size_t)hh * D, kq8_[il].data() + (size_t)(pos_ * nkv + hh) * kv_seg_, D);
                quant_seg(vtmp_.data() + (size_t)hh * D, vq8_[il].data() + (size_t)(pos_ * nkv + hh) * kv_seg_, D);
            }
        }
    } else {
        float* kcache = kc_cache_[il].data() + (size_t)pos_ * kvd_;
        float* vcache = vc_cache_[il].data() + (size_t)pos_ * kvd_;
        for (int hh = 0; hh < nkv; ++hh) {
            rmsnorm(kraw.data() + (size_t)hh * D, kn, kcache + (size_t)hh * D, D, h_.rms_eps);
            rope_neox(kcache + (size_t)hh * D, h_.rope_dim, pos_, h_.rope_base);
        }
        std::copy(vraw.begin(), vraw.end(), vcache);
    }

    const float scale = 1.0f / std::sqrt((float)D);
    const int group = nh / nkv;
    std::vector<float> att((size_t)qh_), sc((size_t)pos_ + 1);
    for (int hh = 0; hh < nh; ++hh) {
        const int kh = hh / group;
        const float* qv = q.data() + (size_t)hh * D;
        for (int t = 0; t <= pos_; ++t) {
            float a = 0;
            if (kv_q8_) {
                const uint8_t* kseg = kq8_[il].data() + (size_t)(t * nkv + kh) * kv_seg_;
                const float ks = *(const float*)kseg;
                if (kv_q4_) {
                    const uint8_t* pb = kseg + 4;
                    for (int d = 0; d < D; ++d) a += qv[d] * ((float)(q4_nib_host(pb, d) - 8) * ks);
                } else {
                    const int8_t* kq8 = (const int8_t*)(kseg + 4);
                    for (int d = 0; d < D; ++d) a += qv[d] * ((float)kq8[d] * ks);
                }
            } else {
                const float* kt = kc_cache_[il].data() + (size_t)t * kvd_ + (size_t)kh * D;
                for (int d = 0; d < D; ++d) a += qv[d] * kt[d];
            }
            sc[t] = a * scale;
        }
        softmax_inplace(sc.data(), pos_ + 1);
        float* o = att.data() + (size_t)hh * D;
        std::fill(o, o + D, 0.0f);
        for (int t = 0; t <= pos_; ++t) {
            if (kv_q8_) {
                const uint8_t* vseg = vq8_[il].data() + (size_t)(t * nkv + kh) * kv_seg_;
                const float vs = *(const float*)vseg;
                if (kv_q4_) {
                    const uint8_t* pb = vseg + 4;
                    for (int d = 0; d < D; ++d) o[d] += sc[t] * ((float)(q4_nib_host(pb, d) - 8) * vs);
                } else {
                    const int8_t* vq8 = (const int8_t*)(vseg + 4);
                    for (int d = 0; d < D; ++d) o[d] += sc[t] * ((float)vq8[d] * vs);
                }
            } else {
                const float* vt = vc_cache_[il].data() + (size_t)t * kvd_ + (size_t)kh * D;
                for (int d = 0; d < D; ++d) o[d] += sc[t] * vt[d];
            }
        }
        for (int d = 0; d < D; ++d) o[d] *= sigmoidf_(gate[(size_t)hh * D + d]);
    }
    matvec(*L.attn_output, 0, E_, att.data(), out);
}

// ------------------------------------------------------------------ MoE
void Q36Forward::moe(int il, const float* cur, float* out) {
    const Layer& L = m_.layers[il];
    const int NE = h_.n_expert, K = h_.n_expert_used, FF = h_.n_ff_exp;

    std::vector<float> probs(NE);
    matvec(*L.ffn_gate_inp, 0, NE, cur, probs.data());
    softmax_inplace(probs.data(), NE);
    std::vector<int> order(NE);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
        return probs[a] > probs[b] || (probs[a] == probs[b] && a < b);
    });
    std::vector<int32_t> ids(K);
    std::vector<float> w(K);
    float sum = 0;
    for (int i = 0; i < K; ++i) { ids[i] = order[i]; w[i] = probs[order[i]]; sum += w[i]; }
    sum = std::max(sum, 6.103515625e-5f);
    for (auto& x : w) x /= sum;
    if (on_route) on_route(il, ids.data(), w.data(), K);

    std::fill(out, out + E_, 0.0f);
    std::vector<float> g(FF), u(FF), o(E_);
    for (int i = 0; i < K; ++i) {
        const int64_t e = ids[i];
        matvec(*L.ffn_gate_exps, e * FF, FF, cur, g.data());
        matvec(*L.ffn_up_exps, e * FF, FF, cur, u.data());
        for (int j = 0; j < FF; ++j) g[j] = siluf_(g[j]) * u[j];
        matvec(*L.ffn_down_exps, e * E_, E_, g.data(), o.data());
        for (int d = 0; d < E_; ++d) out[d] += w[i] * o[d];
    }

    const int FS = h_.n_ff_shexp;
    std::vector<float> gs(FS), us(FS);
    matvec(*L.ffn_gate_shexp, 0, FS, cur, gs.data());
    matvec(*L.ffn_up_shexp, 0, FS, cur, us.data());
    for (int j = 0; j < FS; ++j) gs[j] = siluf_(gs[j]) * us[j];
    matvec(*L.ffn_down_shexp, 0, E_, gs.data(), o.data());
    float sg = 0;
    matvec(*L.ffn_gate_inp_shexp, 0, 1, cur, &sg);
    sg = sigmoidf_(sg);
    for (int d = 0; d < E_; ++d) out[d] += o[d] * sg;
}

// ------------------------------------------------------------------ token step
const float* Q36Forward::step(int token) {
    if (token < 0 || token >= h_.n_vocab) throw std::runtime_error("token out of vocabulary");
    if (pos_ >= max_ctx_) throw std::runtime_error("context full (max_ctx)");

    std::vector<float> emb(E_);
    dequant_tensor_row(*m_.tok_embd, token, emb.data());
    std::copy(emb.begin(), emb.end(), res_.begin());   // single stream

    std::vector<float> cur(E_), blk(E_);
    for (int il = 0; il < h_.n_layer; ++il) {
        const Layer& L = m_.layers[il];

        // pre-norm attention: rmsnorm(res, attn_norm) -> cur; attention output added directly (no norm).
        rmsnorm(res_.data(), f32_data(L.attn_norm), cur.data(), E_, h_.rms_eps);
        if (h_.recr(il)) deltanet(il, cur.data(), blk.data());
        else full_attn(il, cur.data(), blk.data());
        for (int d = 0; d < E_; ++d) res_[d] += blk[d];

        // pre-norm FFN: rmsnorm(res, post_attention_norm) -> cur; MoE output added directly.
        rmsnorm(res_.data(), f32_data(L.post_attention_norm), cur.data(), E_, h_.rms_eps);
        moe(il, cur.data(), blk.data());
        for (int d = 0; d < E_; ++d) res_[d] += blk[d];

        if (on_layer) on_layer(il, res_.data());
    }

    // final mixer (output_norm), then projection on the vocabulary
    rmsnorm(res_.data(), f32_data(m_.output_norm), cur.data(), E_, h_.rms_eps);
    static thread_local std::vector<float> logits;
    logits.assign((size_t)h_.n_vocab, 0.0f);
    matvec(m_.output ? *m_.output : *m_.tok_embd, 0, h_.n_vocab, cur.data(), logits.data());

    ++pos_;
    return logits.data();
}

// ------------------------------------------------------------------ MTP draft block (speculative)
void Q36Forward::mtp_reset() {
    mtp_pos_ = 0;
    std::fill(m_kc_.begin(), m_kc_.end(), 0.0f);
    std::fill(m_vc_.begin(), m_vc_.end(), 0.0f);
}

// Draft forward = ONE block il = n_layer (full attention + MoE), fed by [enorm(tok_embd) ; hnorm(res)]
// -> eh_proj. Single stream (no HC). Mirrors ref/qwen35moe.cpp graph_mtp. Uses the DRAFT KV cache (m_kc_/m_vc_)
// at mtp_pos_, independent of the trunk. Returns draft logits [n_vocab]. Does NOT touch trunk state.
const float* Q36Forward::mtp_step(int token, const float* trunk_res) {
    if (mtp_il_ < 0) throw std::runtime_error("MTP block absent (model without nextn_predict_layers)");
    if (token < 0 || token >= h_.n_vocab) throw std::runtime_error("mtp token out of vocabulary");
    if (mtp_pos_ >= max_ctx_) throw std::runtime_error("mtp context full");
    const Layer& L = m_.layers[mtp_il_];
    const int E = E_;

    // e_norm = rmsnorm(tok_embd[token], enorm)
    std::vector<float> emb(E);
    dequant_tensor_row(*m_.tok_embd, token, emb.data());
    rmsnorm(emb.data(), f32_data(L.nextn_enorm), m_en_.data(), E, h_.rms_eps);

    // h_norm = rmsnorm(trunk_res, hnorm) (single stream)
    rmsnorm(trunk_res, f32_data(L.nextn_hnorm), m_hn_.data(), E, h_.rms_eps);

    // res = eh_proj @ [e_norm ; h_norm]
    std::copy(m_en_.begin(), m_en_.end(), m_eh_.begin());
    std::copy(m_hn_.begin(), m_hn_.end(), m_eh_.begin() + E);
    matvec(*L.nextn_eh_proj, 0, E, m_eh_.data(), m_res_.data());

    // attention mix + full attention (draft cache) + residual
    rmsnorm(m_res_.data(), f32_data(L.attn_norm), m_cur_.data(), E, h_.rms_eps);
    {
        const int D = h_.head_dim, nh = h_.n_head, nkv = h_.n_head_kv;
        const int pos = mtp_pos_;
        matvec(*L.attn_q, 0, 2 * qh_, m_cur_.data(), m_qf_.data());
        const float* qn = f32_data(L.attn_q_norm);
        for (int hh = 0; hh < nh; ++hh) {
            rmsnorm(m_qf_.data() + (size_t)hh * 2 * D, qn, m_q_.data() + (size_t)hh * D, D, h_.rms_eps);
            std::copy(m_qf_.begin() + (size_t)hh * 2 * D + D, m_qf_.begin() + (size_t)hh * 2 * D + 2 * D, m_gate_.begin() + (size_t)hh * D);
            rope_neox(m_q_.data() + (size_t)hh * D, h_.rope_dim, pos, h_.rope_base);
        }
        matvec(*L.attn_k, 0, kvd_, m_cur_.data(), m_kraw_.data());
        matvec(*L.attn_v, 0, kvd_, m_cur_.data(), m_vraw_.data());
        float* kcache = m_kc_.data() + (size_t)pos * kvd_;
        float* vcache = m_vc_.data() + (size_t)pos * kvd_;
        const float* kn = f32_data(L.attn_k_norm);
        for (int hh = 0; hh < nkv; ++hh) {
            rmsnorm(m_kraw_.data() + (size_t)hh * D, kn, kcache + (size_t)hh * D, D, h_.rms_eps);
            rope_neox(kcache + (size_t)hh * D, h_.rope_dim, pos, h_.rope_base);
        }
        std::copy(m_vraw_.begin(), m_vraw_.end(), vcache);
        const float scale = 1.0f / std::sqrt((float)D);
        const int group = nh / nkv;
        for (int hh = 0; hh < nh; ++hh) {
            const int kh = hh / group;
            const float* qv = m_q_.data() + (size_t)hh * D;
            for (int t = 0; t <= pos; ++t) {
                const float* kt = m_kc_.data() + (size_t)t * kvd_ + (size_t)kh * D;
                float a = 0;
                for (int d = 0; d < D; ++d) a += qv[d] * kt[d];
                m_sc_[t] = a * scale;
            }
            softmax_inplace(m_sc_.data(), pos + 1);
            float* o = m_att_.data() + (size_t)hh * D;
            std::fill(o, o + D, 0.0f);
            for (int t = 0; t <= pos; ++t) {
                const float* vt = m_vc_.data() + (size_t)t * kvd_ + (size_t)kh * D;
                for (int d = 0; d < D; ++d) o[d] += m_sc_[t] * vt[d];
            }
            for (int d = 0; d < D; ++d) o[d] *= sigmoidf_(m_gate_[(size_t)hh * D + d]);
        }
        matvec(*L.attn_output, 0, E, m_att_.data(), m_blk_.data());
    }
    for (int d = 0; d < E; ++d) m_res_[d] += m_blk_[d];

    // ffn mix + MoE (draft) + residual
    rmsnorm(m_res_.data(), f32_data(L.post_attention_norm), m_cur_.data(), E, h_.rms_eps);
    {
        const int NE = h_.n_expert, K = h_.n_expert_used, FF = h_.n_ff_exp;
        matvec(*L.ffn_gate_inp, 0, NE, m_cur_.data(), m_probs_.data());
        softmax_inplace(m_probs_.data(), NE);
        std::vector<int> order(NE);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
            return m_probs_[a] > m_probs_[b] || (m_probs_[a] == m_probs_[b] && a < b);
        });
        std::fill(m_blk_.begin(), m_blk_.end(), 0.0f);
        float sum = 0;
        for (int i = 0; i < K; ++i) sum += m_probs_[order[i]];
        sum = std::max(sum, 6.103515625e-5f);
        for (int i = 0; i < K; ++i) {
            const int64_t e = order[i];
            const float w = m_probs_[order[i]] / sum;
            matvec(*L.ffn_gate_exps, e * FF, FF, m_cur_.data(), m_g_.data());
            matvec(*L.ffn_up_exps, e * FF, FF, m_cur_.data(), m_u_.data());
            for (int j = 0; j < FF; ++j) m_g_[j] = siluf_(m_g_[j]) * m_u_[j];
            matvec(*L.ffn_down_exps, e * E, E, m_g_.data(), m_o_.data());
            for (int d = 0; d < E; ++d) m_blk_[d] += w * m_o_[d];
        }
        const int FS = h_.n_ff_shexp;
        matvec(*L.ffn_gate_shexp, 0, FS, m_cur_.data(), m_gs_.data());
        matvec(*L.ffn_up_shexp, 0, FS, m_cur_.data(), m_us_.data());
        for (int j = 0; j < FS; ++j) m_gs_[j] = siluf_(m_gs_[j]) * m_us_[j];
        matvec(*L.ffn_down_shexp, 0, E, m_gs_.data(), m_o_.data());
        float sg = 0;
        matvec(*L.ffn_gate_inp_shexp, 0, 1, m_cur_.data(), &sg);
        sg = sigmoidf_(sg);
        for (int d = 0; d < E; ++d) m_blk_[d] += m_o_[d] * sg;
    }
    for (int d = 0; d < E; ++d) m_res_[d] += m_blk_[d];

    // head mix (shared_head_norm) -> cur -> logits
    rmsnorm(m_res_.data(), f32_data(L.nextn_shared_head_norm), m_cur_.data(), E, h_.rms_eps);
    static thread_local std::vector<float> mlg;
    mlg.assign((size_t)h_.n_vocab, 0.0f);
    matvec(m_.output ? *m_.output : *m_.tok_embd, 0, h_.n_vocab, m_cur_.data(), mlg.data());

    ++mtp_pos_;
    return mlg.data();
}

}  // namespace q4
