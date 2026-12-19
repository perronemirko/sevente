// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
#include "forward_cpu.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "dequant.h"
#include "ops.h"

namespace q4 {

CpuForward::CpuForward(const Model& m, int max_ctx, bool kv_q8, bool kv_q4) : m_(m), h_(m.hp), max_ctx_(max_ctx),
    kv_q8_(kv_q8 || kv_q4), kv_q4_(kv_q4) {
    E_ = h_.n_embd;
    HC_ = h_.hc_dim();
    kc_ = h_.ssm_conv;
    key_dim_ = h_.ssm_state * h_.ssm_n_group;
    val_dim_ = h_.ssm_state * h_.ssm_dt_rank;
    conv_dim_ = 2 * key_dim_ + val_dim_;
    qh_ = h_.head_dim * h_.n_head;
    kvd_ = h_.head_dim * h_.n_head_kv;
    // Q4_KV_Q4 ha la precedence su Q4_KV_Q8: lae lae e' Q4 si both are requested.
    kv_seg_ = kv_q4_ ? h_.head_dim / 2 + 4 : h_.head_dim + 4;   // byte di un segment: Q4/Q8
    if (h_.ssm_dt_rank % h_.ssm_n_group != 0) throw std::runtime_error("v heads non multiplo delle k heads");
    if (h_.ple_layer >= 0 && h_.ple_ngram > 3) throw std::runtime_error("PLE con ngram > 3 non supportato (si tengono 2 token precedenti)");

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
            // KV cache quantizzato per segment (head_dim): Q8 = [float scale][int8] = head_dim+4 byte;
            // Q4 = [float scale][nibble] = head_dim/2+4 byte.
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
    if (h_.ple_layer >= 0) {
        ple_hist_len_ = (h_.ple_conv_kernel - 1) * h_.ple_ngram;
        ple_hist_.assign((size_t)ple_hist_len_ * HC_, 0.0f);
        ple_conv_w_ = load_f32(*m_.layers[h_.ple_layer].ple_conv1d);   // [kern, HC]: w[ch * kern + k]
        ple_emb_.assign((size_t)h_.ple_head_dim * h_.ple_n_heads, 0.0f);
    }
    res_.assign(HC_, 0.0f);

    // MTP draft block: il = n_layer (present only if the model ships nextn_predict_layers >= 1).
    if (h_.n_nextn > 0 && h_.n_layer_all > h_.n_layer &&
        m_.layers[h_.n_layer].nextn_eh_proj && m_.layers[h_.n_layer].nextn_enorm &&
        m_.layers[h_.n_layer].nextn_hnorm && m_.layers[h_.n_layer].nextn_hc_head_norm) {
        mtp_il_ = h_.n_layer;
        m_kc_.assign((size_t)max_ctx_ * kvd_, 0.0f);
        m_vc_.assign((size_t)max_ctx_ * kvd_, 0.0f);
        m_res_.assign(HC_, 0.0f);
        m_cur_.assign(E_, 0.0f);
        m_blk_.assign(E_, 0.0f);
        m_inj_.assign(h_.hc, 0.0f);
        m_eh_.assign(2 * E_, 0.0f);
        m_hn_.assign(HC_, 0.0f);
        m_en_.assign(E_, 0.0f);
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
        m_emb_.assign(E_, 0.0f);
        m_order_.resize(h_.n_expert);
    }
}

void CpuForward::reset() {
    pos_ = 0;
    prev1_ = prev2_ = -1;
    for (auto& v : conv_st_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : ssm_st_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : idx_raw_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : idx_pool_) std::fill(v.begin(), v.end(), 0.0f);
    std::fill(ple_hist_.begin(), ple_hist_.end(), 0.0f);
    mtp_reset();
}

// ------------------------------------------------------------------ hyper-connections
void CpuForward::hc_mix(const float* res, const TensorInfo* w_norm, const TensorInfo* w_down_inject,
                        const TensorInfo* w_down, const TensorInfo* w_up, float* cur, float* inject) {
    const int hc = h_.hc;
    const float* wn = f32_data(w_norm);
    std::vector<float> xn(HC_);
    for (int s = 0; s < hc; ++s) rmsnorm(res + (size_t)s * E_, wn + (size_t)s * E_, xn.data() + (size_t)s * E_, E_, h_.rms_eps);

    const int n_lo = h_.hc_low_rank;
    std::vector<float> lo(n_lo);
    if (w_down_inject) {
        std::vector<float> li(n_lo + hc);
        matvec(*w_down_inject, 0, n_lo + hc, xn.data(), li.data());
        for (auto& v : li) v *= 1.0f / hc;
        std::copy(li.begin(), li.begin() + n_lo, lo.begin());
        if (inject) std::copy(li.begin() + n_lo, li.end(), inject);
    } else {
        matvec(*w_down, 0, n_lo, xn.data(), lo.data());
        for (auto& v : lo) v *= 1.0f / hc;
    }
    for (auto& v : lo) v = siluf_(v);

    std::vector<float> gate(HC_);
    matvec(*w_up, 0, HC_, lo.data(), gate.data());
    for (int d = 0; d < E_; ++d) {
        float a = 0;
        for (int s = 0; s < hc; ++s) a += xn[(size_t)s * E_ + d] * sigmoidf_(gate[(size_t)s * E_ + d]);
        cur[d] = a * (1.0f / hc);
    }
}

void CpuForward::hc_combine(float* res, const float* block_out, const float* inject) {
    for (int s = 0; s < h_.hc; ++s) {
        const float w = 2.0f * sigmoidf_(inject[s]);
        float* r = res + (size_t)s * E_;
        for (int d = 0; d < E_; ++d) r[d] += w * block_out[d];
    }
}

// ------------------------------------------------------------------ DeltaNet
void CpuForward::deltanet(int il, const float* cur, float* out) {
    const Layer& L = m_.layers[il];
    const int S = h_.ssm_state, nk = h_.ssm_n_group, nv = h_.ssm_dt_rank;

    std::vector<float> qkvz((size_t)conv_dim_ + val_dim_);
    matvec(*L.attn_qkv_gate, 0, conv_dim_ + val_dim_, cur, qkvz.data());
    const float* qkv = qkvz.data();
    const float* z = qkvz.data() + conv_dim_;

    std::vector<float> ba(2 * nv);
    matvec(*L.ssm_beta_alpha, 0, 2 * nv, cur, ba.data());
    const float* dt_bias = f32_data(L.ssm_dt_bias);
    const float* ssm_a = f32_data(L.ssm_a);
    std::vector<float> beta(nv), g(nv);
    for (int hh = 0; hh < nv; ++hh) {
        beta[hh] = sigmoidf_(ba[hh]);
        g[hh] = softplusf_(ba[nv + hh] + dt_bias[hh]) * ssm_a[hh];
    }

    // conv causale depthwise: colonne = [stato (kc-1), corrente]; stato = ultime kc-1 colonne (pre-conv)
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
    std::memcpy(cs.data() + (size_t)(kc_ - 2) * conv_dim_, qkv, sizeof(float) * conv_dim_);

    // q, k: l2norm per head
    std::vector<float> q((size_t)key_dim_), k((size_t)key_dim_);
    for (int hh = 0; hh < nk; ++hh) {
        l2norm(conv.data() + (size_t)hh * S, q.data() + (size_t)hh * S, S, h_.rms_eps);
        l2norm(conv.data() + key_dim_ + (size_t)hh * S, k.data() + (size_t)hh * S, S, h_.rms_eps);
    }
    const float* v = conv.data() + 2 * key_dim_;

    // regola delta ricorrente (gated delta net): la head v hv usa q/k della head (hv % nk)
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

    // norm con gate: rmsnorm per head * ssm_norm * sigmoid(z)
    const float* sn = f32_data(L.ssm_norm);
    std::vector<float> fin((size_t)val_dim_);
    for (int hv = 0; hv < nv; ++hv) {
        float* f = fin.data() + (size_t)hv * S;
        rmsnorm(o.data() + (size_t)hv * S, sn, f, S, h_.rms_eps);
        for (int j = 0; j < S; ++j) f[j] *= sigmoidf_(z[(size_t)hv * S + j]);
    }
    matvec(*L.ssm_out, 0, E_, fin.data(), out);
}

// ------------------------------------------------------------------ KV quantizzato per segment (Q8 o Q4)
// Nibble d-sima de la payload pb (= segment + 4): byte d/2, meta la d%2.
static inline int q4_nib_host(const uint8_t* pb, int d) { return (pb[d >> 1] >> ((d & 1) << 2)) & 15; }
// Q8 dst layout: [float scale][int8 qs[SEG]] = SEG+4 byte. scale = amax/127 (symmetric).
void CpuForward::quant_seg(const float* src, uint8_t* dst, int SEG) {
    float amax = 0.0f;
    for (int i = 0; i < SEG; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
    std::memcpy(dst, &scale, sizeof(float));
    int8_t* qs = (int8_t*)(dst + 4);
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
        for (int i = 0; i < SEG; ++i) {
            float v = src[i] * inv;
            int q = (int)std::nearbyintf(v);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            qs[i] = (int8_t)q;
        }
    } else {
        for (int i = 0; i < SEG; ++i) qs[i] = 0;
    }
}
// Q4 dst layout: [float scale][nibble (SEG+1)/2 byte] = SEG/2+4 byte. scale = amax/7, value = (n-8)*scale.
void CpuForward::quant_seg_q4(const float* src, uint8_t* dst, int SEG) {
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
void CpuForward::dequant_seg(const uint8_t* src, float* dst, int SEG) {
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
void CpuForward::qsa_indexer(int il, const float* cur) {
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

void CpuForward::qsa_get_score(int /*il*/, float* out, int* n) const {
    if (idx_dim_ <= 0 || idx_kpool_ <= 0) { *n = 0; return; }
    const int kp = idx_kpool_;
    const int np = (pos_ + kp) / kp;   // ceil((pos+1)/kp)
    *n = np;
    std::copy(iscore_.begin(), iscore_.begin() + np, out);
}

// ------------------------------------------------------------------ full attention
void CpuForward::full_attn(int il, const float* cur, float* out) {
    const Layer& L = m_.layers[il];
    const int D = h_.head_dim, nh = h_.n_head, nkv = h_.n_head_kv;
    if (pos_ >= max_ctx_) throw std::runtime_error("contesto oltre max_ctx");
    qsa_indexer(il, cur);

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
        // K/V -> scratch fp32, poi quantize a Q8 per segment (head_dim).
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
void CpuForward::moe(int il, const float* cur, float* out) {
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

// ------------------------------------------------------------------ PLE (n-gram embedding + blocco)
void CpuForward::ple_embed(int token) {
    const int n_gram = h_.ple_ngram, per = h_.ple_heads_per_ngram;
    const long long eos = (long long)h_.ple_eos;
    std::vector<long long> ctx(n_gram);
    ctx[0] = token;
    const long long prev[2] = {prev1_, prev2_};   // s = 1 -> token precedente, s = 2 -> quello prima
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const long long t = (cut || s > 2) ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * h_.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * h_.ple_mult[j];
        for (int gi = 0; gi < per; ++gi) {
            const int hi = (n - 2) * per + gi;
            const uint64_t row = mixed % h_.ple_vocab[hi] + h_.ple_offsets[hi];
            dequant_tensor_row(*m_.ple_table, (int64_t)row, ple_emb_.data() + (size_t)hi * h_.ple_head_dim);
        }
    }
}

void CpuForward::ple_block(int il) {
    const Layer& L = m_.layers[il];
    const int hc = h_.hc;
    std::vector<float> key(HC_), value(E_);
    matvec(*L.ple_key, 0, HC_, ple_emb_.data(), key.data());
    matvec(*L.ple_value, 0, E_, ple_emb_.data(), value.data());

    const float *nk = f32_data(L.ple_norm_key), *nq = f32_data(L.ple_norm_query), *nc = f32_data(L.ple_norm_conv);
    std::vector<float> kn(HC_), qn(HC_), gated(HC_), norm(HC_);
    for (int s = 0; s < hc; ++s) {
        rmsnorm(key.data() + (size_t)s * E_, nk + (size_t)s * E_, kn.data() + (size_t)s * E_, E_, h_.rms_eps);
        rmsnorm(res_.data() + (size_t)s * E_, nq + (size_t)s * E_, qn.data() + (size_t)s * E_, E_, h_.rms_eps);
        double a = 0;
        for (int d = 0; d < E_; ++d) a += (double)kn[(size_t)s * E_ + d] * qn[(size_t)s * E_ + d];
        const float sc = (float)a / std::sqrt((float)E_);
        const float sgn = sc > 0 ? 1.0f : (sc < 0 ? -1.0f : 0.0f);
        const float gate = sigmoidf_(sgn * std::sqrt(std::max(std::fabs(sc), 1e-6f)));
        for (int d = 0; d < E_; ++d) gated[(size_t)s * E_ + d] = value[d] * gate;
    }
    for (int s = 0; s < hc; ++s)
        rmsnorm(gated.data() + (size_t)s * E_, nc + (size_t)s * E_, norm.data() + (size_t)s * E_, E_, h_.rms_eps);

    // conv depthwise causale, kernel kern, dilatazione = ngram; tap k -> tempo t - (kern-1-k)*dil
    const int kern = h_.ple_conv_kernel, dil = h_.ple_ngram;
    std::vector<float> conv(HC_);
    for (int ch = 0; ch < HC_; ++ch) {
        float a = 0;
        for (int k = 0; k < kern; ++k) {
            const float x = (k == kern - 1) ? norm[ch] : ple_hist_[(size_t)(ple_hist_len_ - (kern - 1 - k) * dil) * HC_ + ch];
            a += ple_conv_w_[(size_t)ch * kern + k] * x;
        }
        conv[ch] = siluf_(a);
    }
    if (ple_hist_len_ > 1)
        std::memmove(ple_hist_.data(), ple_hist_.data() + HC_, sizeof(float) * (size_t)(ple_hist_len_ - 1) * HC_);
    std::memcpy(ple_hist_.data() + (size_t)(ple_hist_len_ - 1) * HC_, norm.data(), sizeof(float) * HC_);

    for (int i = 0; i < HC_; ++i) res_[i] += gated[i] + conv[i];
}

// ------------------------------------------------------------------ token step
const float* CpuForward::step(int token) {
    if (token < 0 || token >= h_.n_vocab) throw std::runtime_error("token fuori vocabolario");
    if (pos_ >= max_ctx_) throw std::runtime_error("contesto pieno (max_ctx)");

    std::vector<float> emb(E_);
    dequant_tensor_row(*m_.tok_embd, token, emb.data());
    for (int s = 0; s < h_.hc; ++s) std::copy(emb.begin(), emb.end(), res_.begin() + (size_t)s * E_);
    if (h_.ple_layer >= 0) ple_embed(token);

    std::vector<float> cur(E_), inject(h_.hc), blk(E_);
    for (int il = 0; il < h_.n_layer; ++il) {
        const Layer& L = m_.layers[il];
        if (il == h_.ple_layer) ple_block(il);

        hc_mix(res_.data(), L.hc_attn_norm, L.hc_attn_down_inject, nullptr, L.hc_attn_up, cur.data(), inject.data());
        if (h_.recr(il)) deltanet(il, cur.data(), blk.data());
        else full_attn(il, cur.data(), blk.data());
        hc_combine(res_.data(), blk.data(), inject.data());

        hc_mix(res_.data(), L.hc_ffn_norm, L.hc_ffn_down_inject, nullptr, L.hc_ffn_up, cur.data(), inject.data());
        moe(il, cur.data(), blk.data());
        hc_combine(res_.data(), blk.data(), inject.data());

        if (on_layer) on_layer(il, res_.data());
    }

    // mixer finale (fa da output_norm), poi proiezione sul vocabolario
    hc_mix(res_.data(), m_.out_hc_norm, nullptr, m_.out_hc_down, m_.out_hc_up, cur.data(), nullptr);
    static thread_local std::vector<float> logits;
    logits.assign((size_t)h_.n_vocab, 0.0f);
    matvec(m_.output ? *m_.output : *m_.tok_embd, 0, h_.n_vocab, cur.data(), logits.data());

    prev2_ = prev1_;
    prev1_ = token;
    ++pos_;
    return logits.data();
}

// ------------------------------------------------------------------ MTP draft block (speculative)
void CpuForward::mtp_reset() {
    mtp_pos_ = 0;
    std::fill(m_kc_.begin(), m_kc_.end(), 0.0f);
    std::fill(m_vc_.begin(), m_vc_.end(), 0.0f);
}

// Draft forward = ONE block il = n_layer (full attention + MoE), fed by [enorm(tok_embd) ; hnorm(res_hc)]
// -> eh_proj. Mirrors ref/qwen4exp.cpp graph_mtp. Uses the DRAFT KV cache (m_kc_/m_vc_) at mtp_pos_,
// independent of the trunk. Returns draft logits [n_vocab]. Does NOT touch trunk state.
const float* CpuForward::mtp_step(int token, const float* trunk_res_hc) {
    if (mtp_il_ < 0) throw std::runtime_error("MTP block absent (model without nextn_predict_layers)");
    if (token < 0 || token >= h_.n_vocab) throw std::runtime_error("mtp token fuori vocabolario");
    if (mtp_pos_ >= max_ctx_) throw std::runtime_error("mtp context full");
    const Layer& L = m_.layers[mtp_il_];
    const int hc = h_.hc, E = E_, HC = HC_;

    // e_norm = rmsnorm(tok_embd[token], enorm), broadcast over hc streams
    // OTTIMIZZAZIONE: usa m_emb_ pre-allocato invece di allocazione temporanea
    dequant_tensor_row(*m_.tok_embd, token, m_emb_.data());
    rmsnorm(m_emb_.data(), f32_data(L.nextn_enorm), m_en_.data(), E, h_.rms_eps);

    // h_norm = single RMS over the whole hc*n_embd trunk residual (not per stream)
    rmsnorm(trunk_res_hc, f32_data(L.nextn_hnorm), m_hn_.data(), HC, h_.rms_eps);

    // res_hc[s] = eh_proj @ [e_norm ; h_norm_s]  (one matmul per stream)
    for (int s = 0; s < hc; ++s) {
        std::copy(m_en_.begin(), m_en_.end(), m_eh_.begin());
        std::copy(m_hn_.begin() + (size_t)s * E, m_hn_.begin() + (size_t)(s + 1) * E, m_eh_.begin() + E);
        matvec(*L.nextn_eh_proj, 0, E, m_eh_.data(), m_res_.data() + (size_t)s * E);
    }

    // attention mix + full attention (draft cache) + combine
    hc_mix(m_res_.data(), L.hc_attn_norm, L.hc_attn_down_inject, nullptr, L.hc_attn_up, m_cur_.data(), m_inj_.data());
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
    hc_combine(m_res_.data(), m_blk_.data(), m_inj_.data());   // nel residuo del DRAFT (prima andava per errore in res_ del tronco)

    // ffn mix + MoE (draft) + combine
    hc_mix(m_res_.data(), L.hc_ffn_norm, L.hc_ffn_down_inject, nullptr, L.hc_ffn_up, m_cur_.data(), m_inj_.data());
    {
        const int NE = h_.n_expert, K = h_.n_expert_used, FF = h_.n_ff_exp;
        matvec(*L.ffn_gate_inp, 0, NE, m_cur_.data(), m_probs_.data());
        softmax_inplace(m_probs_.data(), NE);
        // OTTIMIZZAZIONE: usa m_order_ pre-allocato invece di allocazione temporanea
        std::iota(m_order_.begin(), m_order_.end(), 0);
        std::partial_sort(m_order_.begin(), m_order_.begin() + K, m_order_.end(), [&](int a, int b) {
            return m_probs_[a] > m_probs_[b] || (m_probs_[a] == m_probs_[b] && a < b);
        });
        std::fill(m_blk_.begin(), m_blk_.end(), 0.0f);
        float sum = 0;
        for (int i = 0; i < K; ++i) sum += m_probs_[m_order_[i]];
        sum = std::max(sum, 6.103515625e-5f);
        for (int i = 0; i < K; ++i) {
            const int64_t e = m_order_[i];
            const float w = m_probs_[m_order_[i]] / sum;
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
    hc_combine(m_res_.data(), m_blk_.data(), m_inj_.data());

    // head mix (hc_head_norm/down/up) -> cur -> logits
    hc_mix(m_res_.data(), L.nextn_hc_head_norm, nullptr, L.nextn_hc_head_down, L.nextn_hc_head_up, m_cur_.data(), nullptr);
    static thread_local std::vector<float> mlg;
    mlg.assign((size_t)h_.n_vocab, 0.0f);
    matvec(m_.output ? *m_.output : *m_.tok_embd, 0, h_.n_vocab, m_cur_.data(), mlg.data());

    ++mtp_pos_;
    return mlg.data();
}

}  // namespace q4
