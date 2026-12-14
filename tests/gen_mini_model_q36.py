#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""Mini-modello qwen35moe (Qwen3.6, pesi F32 casuali, dimensions ridotte) + forward di REFERENCE in numpy.

Scrive <dir>/mini.gguf (GGUF v3, arch qwen35moe) + <dir>/ref.bin (token, logits, routing).
tests/test_forward_q36.cpp confronta Q36Forward (C++) con questo numpy reference (float64).
Formule riscritte INDEPENDENTLY from ref/qwen35moe.cpp (single-stream pre-norm GDN hybrid):
finds indexing/layout errors in the C++, NOT errors reading the formulas (for those see llama.cpp).
NO hyper-connections, NO PLE, NO QSA indexer. is_recr(il) = (il+1) % full_attention_interval != 0.
Uso: gen_mini_model_q36.py <cartella>
"""
import os
import struct
import sys

import numpy as np

M64 = (1 << 64) - 1
# ---- configuration ridotta
E, NH, NKV, D = 32, 4, 2, 16
RD, BASE, EPS = 8, 10000.0, 1e-6
NX, K, FF, FS = 8, 2, 16, 16
S, NK, NV, KC = 8, 2, 4, 4
INTERVAL = 4
NL = 4
V = 50
# is_recr: linear on (il+1)%INTERVAL != 0  -> il=0,1,2 linear; il=3 full
RECR = [((il + 1) % INTERVAL) != 0 for il in range(NL)]
TOKENS = [5, 17, 3, 22, 5, 17, 40, 3, 3, 9, 31, 5, 17, 22, 49, 0]
KD, VD = S * NK, S * NV
CD = 2 * KD + VD
QH, KVD = D * NH, D * NKV

rng = np.random.default_rng(11)


def lin(out, inn, *lead):
    return (rng.normal(0, 1, size=lead + (out, inn)) / np.sqrt(inn)).astype(np.float32)


def nrm(n):
    return (1 + 0.1 * rng.normal(size=n)).astype(np.float32)


W = {}  # nome gguf -> array numpy (shape numpy = ne invertito)
W["token_embd.weight"] = (0.5 * rng.normal(size=(V, E))).astype(np.float32)
W["output.weight"] = lin(V, E)
W["output_norm.weight"] = nrm(E)
for il in range(NL):
    p = f"blk.{il}."
    W[p + "attn_norm.weight"] = nrm(E)
    W[p + "post_attention_norm.weight"] = nrm(E)
    if RECR[il]:
        W[p + "attn_qkv.weight"] = lin(CD, E)
        W[p + "attn_gate.weight"] = lin(VD, E)
        W[p + "ssm_conv1d.weight"] = (rng.normal(size=(CD, KC)) * 0.5).astype(np.float32)
        W[p + "ssm_dt.bias"] = rng.normal(size=NV).astype(np.float32)
        W[p + "ssm_a"] = (-np.exp(rng.normal(size=NV) * 0.5)).astype(np.float32)
        W[p + "ssm_beta.weight"] = lin(NV, E)
        W[p + "ssm_alpha.weight"] = lin(NV, E)
        W[p + "ssm_norm.weight"] = nrm(S)
        W[p + "ssm_out.weight"] = lin(E, VD)
    else:
        W[p + "attn_q.weight"] = lin(2 * QH, E)
        W[p + "attn_k.weight"] = lin(KVD, E)
        W[p + "attn_v.weight"] = lin(KVD, E)
        W[p + "attn_output.weight"] = lin(E, QH)
        W[p + "attn_q_norm.weight"] = nrm(D)
        W[p + "attn_k_norm.weight"] = nrm(D)
    W[p + "ffn_gate_inp.weight"] = lin(NX, E)
    W[p + "ffn_gate_exps.weight"] = lin(FF, E, NX)
    W[p + "ffn_up_exps.weight"] = lin(FF, E, NX)
    W[p + "ffn_down_exps.weight"] = lin(E, FF, NX)
    W[p + "ffn_gate_inp_shexp.weight"] = lin(1, E)
    W[p + "ffn_gate_shexp.weight"] = lin(FS, E)
    W[p + "ffn_up_shexp.weight"] = lin(FS, E)
    W[p + "ffn_down_shexp.weight"] = lin(E, FS)


# ------------------------------------------------------------------ writer GGUF
def s_(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def kv_s(k, v):
    return s_(k) + struct.pack("<I", 8) + s_(v)


def kv_x(k, tid, fmt, v):
    return s_(k) + struct.pack("<I", tid) + struct.pack(fmt, v)


def kv_a(k, etid, fmt, vals):
    return s_(k) + struct.pack("<I", 9) + struct.pack("<IQ", etid, len(vals)) + b"".join(struct.pack(fmt, v) for v in vals)


def write_gguf(path):
    P = "qwen35moe."
    kvs = [
        kv_s("general.architecture", "qwen35moe"),
        kv_x(P + "block_count", 4, "<I", NL), kv_x(P + "embedding_length", 4, "<I", E),
        kv_x(P + "attention.head_count", 4, "<I", NH), kv_x(P + "attention.head_count_kv", 4, "<I", NKV),
        kv_x(P + "attention.key_length", 4, "<I", D), kv_x(P + "attention.value_length", 4, "<I", D),
        kv_x(P + "attention.layer_norm_rms_epsilon", 6, "<f", EPS),
        kv_x(P + "rope.dimension_count", 4, "<I", RD), kv_x(P + "rope.freq_base", 6, "<f", BASE),
        kv_a(P + "rope.dimension_sections", 5, "<i", [2, 1, 1, 0]),
        kv_x(P + "expert_count", 4, "<I", NX), kv_x(P + "expert_used_count", 4, "<I", K),
        kv_x(P + "expert_feed_forward_length", 4, "<I", FF), kv_x(P + "expert_shared_feed_forward_length", 4, "<I", FS),
        kv_x(P + "ssm.conv_kernel", 4, "<I", KC), kv_x(P + "ssm.state_size", 4, "<I", S),
        kv_x(P + "ssm.group_count", 4, "<I", NK), kv_x(P + "ssm.time_step_rank", 4, "<I", NV),
        kv_x(P + "ssm.inner_size", 4, "<I", VD),
        kv_x(P + "full_attention_interval", 4, "<I", INTERVAL),
        kv_x(P + "nextn_predict_layers", 4, "<I", 0),
    ]
    items = list(W.items())
    infos, off = b"", 0
    for name, a in items:
        ne = list(reversed(a.shape))
        if name.endswith("ffn_gate_inp_shexp.weight"):
            ne = [E, 1]
        infos += s_(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<IQ", 0, off)
        off += (a.nbytes + 31) // 32 * 32
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(items), len(kvs)) + b"".join(kvs) + infos
    start = (len(hdr) + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(hdr + b"\0" * (start - len(hdr)))
        for name, a in items:
            f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())
            f.write(b"\0" * ((-a.nbytes) % 32))


# ------------------------------------------------------------------ forward numpy (float64)
sig = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sig(x)
softplus = lambda x: np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def rms(x, w=None, eps=EPS):
    y = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)
    return y if w is None else y * w


def rope(x, pos):  # x [..., D]; NEOX sulle prime RD dim
    half = RD // 2
    ang = pos * BASE ** (-2.0 * np.arange(half) / RD)
    c, s = np.cos(ang), np.sin(ang)
    x = x.copy()
    x0, x1 = x[..., :half].copy(), x[..., half:RD].copy()
    x[..., :half] = x0 * c - x1 * s
    x[..., half:RD] = x0 * s + x1 * c
    return x


class Ref:
    def __init__(self):
        self.w = {k: v.astype(np.float64) for k, v in W.items()}
        self.conv = {i: np.zeros((KC - 1, CD)) for i in range(NL) if RECR[i]}
        self.ssm = {i: np.zeros((NV, S, S)) for i in range(NL) if RECR[i]}
        self.kc = {i: [] for i in range(NL) if not RECR[i]}
        self.vc = {i: [] for i in range(NL) if not RECR[i]}
        self.pos = 0
        self.route = []

    def deltanet(self, il, cur):
        w, p = self.w, f"blk.{il}."
        qkv = w[p + "attn_qkv.weight"] @ cur          # [CD] = q|k|v
        z = w[p + "attn_gate.weight"] @ cur           # [VD] output gate
        beta = sig(w[p + "ssm_beta.weight"] @ cur)
        g = softplus(w[p + "ssm_alpha.weight"] @ cur + w[p + "ssm_dt.bias"]) * w[p + "ssm_a"]
        cols = np.concatenate([self.conv[il], qkv[None]], 0)
        conv = silu((w[p + "ssm_conv1d.weight"] * cols.T).sum(1))
        self.conv[il] = cols[1:]
        q, k, v = conv[:KD].reshape(NK, S), conv[KD:2 * KD].reshape(NK, S), conv[2 * KD:].reshape(NV, S)
        q = q / np.sqrt((q ** 2).sum(-1, keepdims=True) + EPS)
        k = k / np.sqrt((k ** 2).sum(-1, keepdims=True) + EPS)
        o = np.zeros((NV, S))
        for hv in range(NV):
            St = self.ssm[il][hv] * np.exp(g[hv])
            d = (v[hv] - St @ k[hv % NK]) * beta[hv]
            St = St + np.outer(d, k[hv % NK])
            self.ssm[il][hv] = St
            o[hv] = St @ q[hv % NK] / np.sqrt(S)
        o = rms(o, w[p + "ssm_norm.weight"]) * silu(z.reshape(NV, S))  # ref build_norm_gated usa ggml_silu
        return w[p + "ssm_out.weight"] @ o.reshape(-1)

    def attn(self, il, cur):
        w, p = self.w, f"blk.{il}."
        qf = (w[p + "attn_q.weight"] @ cur).reshape(NH, 2 * D)
        q, gate = rms(qf[:, :D], w[p + "attn_q_norm.weight"]), qf[:, D:]
        k = rms((w[p + "attn_k.weight"] @ cur).reshape(NKV, D), w[p + "attn_k_norm.weight"])
        v = (w[p + "attn_v.weight"] @ cur).reshape(NKV, D)
        q, k = rope(q, self.pos), rope(k, self.pos)
        self.kc[il].append(k)
        self.vc[il].append(v)
        Kc, Vc = np.stack(self.kc[il]), np.stack(self.vc[il])  # [T, NKV, D]
        out = np.zeros((NH, D))
        for h in range(NH):
            sc = (Kc[:, h // (NH // NKV)] @ q[h]) / np.sqrt(D)
            pr = np.exp(sc - sc.max())
            pr /= pr.sum()
            out[h] = pr @ Vc[:, h // (NH // NKV)]
        return w[p + "attn_output.weight"] @ (out * sig(gate)).reshape(-1)

    def moe(self, il, cur):
        w, p = self.w, f"blk.{il}."
        lg = w[p + "ffn_gate_inp.weight"] @ cur
        pr = np.exp(lg - lg.max())
        pr /= pr.sum()
        idx = np.argsort(-pr, kind="stable")[:K]
        wt = pr[idx]
        wt = wt / max(wt.sum(), 6.103515625e-5)
        self.route.append(idx.copy())
        out = np.zeros(E)
        for e, we in zip(idx, wt):
            h = silu(w[p + "ffn_gate_exps.weight"][e] @ cur) * (w[p + "ffn_up_exps.weight"][e] @ cur)
            out += we * (w[p + "ffn_down_exps.weight"][e] @ h)
        sh = (w[p + "ffn_down_shexp.weight"] @ (silu(w[p + "ffn_gate_shexp.weight"] @ cur) * (w[p + "ffn_up_shexp.weight"] @ cur)))
        return out + sh * sig((w[p + "ffn_gate_inp_shexp.weight"] @ cur)[0])

    def step(self, tok):
        w = self.w
        res = w["token_embd.weight"][tok].copy()   # single stream
        for il in range(NL):
            p = f"blk.{il}."
            cur = rms(res, w[p + "attn_norm.weight"])
            blk = self.deltanet(il, cur) if RECR[il] else self.attn(il, cur)
            res = res + blk
            cur = rms(res, w[p + "post_attention_norm.weight"])
            res = res + self.moe(il, cur)
        cur = rms(res, w["output_norm.weight"])
        self.pos += 1
        return w["output.weight"] @ cur


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    write_gguf(os.path.join(out, "mini.gguf"))
    r = Ref()
    logits = np.stack([r.step(t) for t in TOKENS]).astype(np.float32)
    route = np.array(r.route, dtype=np.int32).reshape(len(TOKENS), NL, K)
    with open(os.path.join(out, "ref.bin"), "wb") as f:
        f.write(struct.pack("<iiii", len(TOKENS), V, NL, K))
        f.write(np.array(TOKENS, dtype=np.int32).tobytes())
        f.write(logits.tobytes())
        f.write(route.tobytes())
    print(f"mini.gguf + ref.bin in {out}: {len(TOKENS)} token, |logit| max {np.abs(logits).max():.3f}")


if __name__ == "__main__":
    main()
