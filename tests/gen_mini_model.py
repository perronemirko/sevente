#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""Mini-modello qwen4exp (pesi F32 casuali, dimensioni ridotte) + forward di riferimento in numpy.

Scrive <dir>/mini.gguf (un vero GGUF v3, letto dal loader e da Model::load) e <dir>/ref.bin con token, logits e
routing attesi. tests/test_forward confronta il forward C++ con questo riferimento.
Le formule sono quelle di ref/FORMULE.md, riscritte qui in modo indipendente (numpy vettoriale, float64): trova
errori di indicizzazione/layout nel C++, NON errori di lettura delle formule: per quelli serve llama.cpp.
Uso: gen_mini_model.py <cartella>
"""
import os
import struct
import sys

import numpy as np

M64 = (1 << 64) - 1
# ---- configurazione ridotta
E, NH, NKV, D = 32, 4, 2, 16
RD, BASE, EPS = 8, 10000.0, 1e-6
NX, K, FF, FS = 8, 2, 16, 16
S, NK, NV, KC = 8, 2, 4, 4
HC, LR = 4, 8
IDX_H, IDX_D = 2, 8
PLE_N, PLE_PER, PLE_HD, PLE_KERN, PLE_EOS = 3, 2, 8, 4, 3
PLE_MULT = [23703573157769, 20109073645365, 8052911324071]
PLE_VOC = [101, 103, 107, 109]
PLE_OFF = [0, 101, 204, 311]
PLE_ROWS = 420
NL = 4
RECR = [True, True, True, False]
PLE_LAYER = 1
V = 50
TOKENS = [5, 17, 3, 22, 5, 17, 40, 3, 3, 9, 31, 5, 17, 22, 49, 0]
HCD = HC * E
KD, VD = S * NK, S * NV
CD = 2 * KD + VD
QH, KVD = D * NH, D * NKV

rng = np.random.default_rng(7)


def lin(out, inn, *lead):
    return (rng.normal(0, 1, size=lead + (out, inn)) / np.sqrt(inn)).astype(np.float32)


def nrm(n):
    return (1 + 0.1 * rng.normal(size=n)).astype(np.float32)


W = {}  # nome gguf -> array numpy (shape numpy = ne invertito)
W["token_embd.weight"] = (0.5 * rng.normal(size=(V, E))).astype(np.float32)
W["output.weight"] = lin(V, E)
W["output_hc_norm.weight"] = nrm(HCD)
W["output_hc_down.weight"] = lin(LR, HCD)
W["output_hc_up.weight"] = lin(HCD, LR)
W["per_layer_token_embd.weight"] = (0.5 * rng.normal(size=(PLE_ROWS, PLE_HD))).astype(np.float32)
for il in range(NL):
    p = f"blk.{il}."
    W[p + "hc_attn_norm.weight"] = nrm(HCD)
    W[p + "hc_attn_up.weight"] = lin(HCD, LR)
    W[p + "hc_attn_down_inject.weight"] = lin(LR + HC, HCD)
    W[p + "hc_ffn_norm.weight"] = nrm(HCD)
    W[p + "hc_ffn_up.weight"] = lin(HCD, LR)
    W[p + "hc_ffn_down_inject.weight"] = lin(LR + HC, HCD)
    if RECR[il]:
        W[p + "attn_qkv_gate.weight"] = lin(CD + VD, E)
        W[p + "ssm_conv1d.weight"] = (rng.normal(size=(CD, KC)) * 0.5).astype(np.float32)
        W[p + "ssm_dt.bias"] = rng.normal(size=NV).astype(np.float32)
        W[p + "ssm_a"] = (-np.exp(rng.normal(size=NV) * 0.5)).astype(np.float32)
        W[p + "ssm_beta_alpha.weight"] = lin(2 * NV, E)
        W[p + "ssm_norm.weight"] = nrm(S)
        W[p + "ssm_out.weight"] = lin(E, VD)
    else:
        W[p + "attn_q.weight"] = lin(2 * QH, E)
        W[p + "attn_k.weight"] = lin(KVD, E)
        W[p + "attn_v.weight"] = lin(KVD, E)
        W[p + "attn_output.weight"] = lin(E, QH)
        W[p + "attn_q_norm.weight"] = nrm(D)
        W[p + "attn_k_norm.weight"] = nrm(D)
        W[p + "indexer.q_proj.weight"] = lin(IDX_H * IDX_D, E)
        W[p + "indexer.k_proj.weight"] = lin(IDX_D, E)
        W[p + "indexer.q_norm.weight"] = nrm(IDX_D)
        W[p + "indexer.k_norm.weight"] = nrm(IDX_D)
    if il == PLE_LAYER:
        W[p + "ple_key.weight"] = lin(HCD, E)
        W[p + "ple_value.weight"] = lin(E, E)
        W[p + "ple_conv1d.weight"] = (rng.normal(size=(HCD, PLE_KERN)) * 0.5).astype(np.float32)
        W[p + "ple_norm_key.weight"] = nrm(HCD)
        W[p + "ple_norm_query.weight"] = nrm(HCD)
        W[p + "ple_norm_conv.weight"] = nrm(HCD)
    W[p + "ffn_gate_inp.weight"] = lin(NX, E)
    W[p + "ffn_gate_exps.weight"] = lin(FF, E, NX)
    W[p + "ffn_up_exps.weight"] = lin(FF, E, NX)
    W[p + "ffn_down_exps.weight"] = lin(E, FF, NX)
    W[p + "ffn_gate_inp_shexp.weight"] = lin(1, E)
    W[p + "ffn_gate_shexp.weight"] = lin(FS, E)
    W[p + "ffn_up_shexp.weight"] = lin(FS, E)
    W[p + "ffn_down_shexp.weight"] = lin(E, FS)

# Blocco MTP (nextn) = layer NL: attention piena + MoE + tensori nextn. Messo in WM (generato DOPO W: i pesi del tronco e
# ref.bin restano identici) e scritto solo in mini_mtp.gguf. Non c'e' riferimento numpy: il test confronta GPU vs CpuForward.
WM = {}
p = f"blk.{NL}."
WM[p + "hc_attn_norm.weight"] = nrm(HCD)
WM[p + "hc_attn_up.weight"] = lin(HCD, LR)
WM[p + "hc_attn_down_inject.weight"] = lin(LR + HC, HCD)
WM[p + "hc_ffn_norm.weight"] = nrm(HCD)
WM[p + "hc_ffn_up.weight"] = lin(HCD, LR)
WM[p + "hc_ffn_down_inject.weight"] = lin(LR + HC, HCD)
WM[p + "attn_q.weight"] = lin(2 * QH, E)
WM[p + "attn_k.weight"] = lin(KVD, E)
WM[p + "attn_v.weight"] = lin(KVD, E)
WM[p + "attn_output.weight"] = lin(E, QH)
WM[p + "attn_q_norm.weight"] = nrm(D)
WM[p + "attn_k_norm.weight"] = nrm(D)
WM[p + "indexer.q_proj.weight"] = lin(IDX_H * IDX_D, E)
WM[p + "indexer.k_proj.weight"] = lin(IDX_D, E)
WM[p + "indexer.q_norm.weight"] = nrm(IDX_D)
WM[p + "indexer.k_norm.weight"] = nrm(IDX_D)
WM[p + "ffn_gate_inp.weight"] = lin(NX, E)
WM[p + "ffn_gate_exps.weight"] = lin(FF, E, NX)
WM[p + "ffn_up_exps.weight"] = lin(FF, E, NX)
WM[p + "ffn_down_exps.weight"] = lin(E, FF, NX)
WM[p + "ffn_gate_inp_shexp.weight"] = lin(1, E)
WM[p + "ffn_gate_shexp.weight"] = lin(FS, E)
WM[p + "ffn_up_shexp.weight"] = lin(FS, E)
WM[p + "ffn_down_shexp.weight"] = lin(E, FS)
WM[p + "nextn.eh_proj.weight"] = lin(E, 2 * E)
WM[p + "nextn.enorm.weight"] = nrm(E)
WM[p + "nextn.hnorm.weight"] = nrm(HCD)
WM[p + "nextn.hc_head_norm.weight"] = nrm(HCD)
WM[p + "nextn.hc_head_down.weight"] = lin(LR, HCD)
WM[p + "nextn.hc_head_up.weight"] = lin(HCD, LR)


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


def write_gguf(path, with_mtp=False):
    P = "qwen4exp."
    NA = NL + 1 if with_mtp else NL           # block_count (include il blocco MTP)
    RA = RECR + [False] if with_mtp else RECR
    kvs = [
        kv_s("general.architecture", "qwen4exp"),
        kv_x(P + "block_count", 4, "<I", NA), kv_x(P + "embedding_length", 4, "<I", E),
        kv_x(P + "attention.head_count", 4, "<I", NH), kv_x(P + "attention.head_count_kv", 4, "<I", NKV),
        kv_x(P + "attention.key_length", 4, "<I", D), kv_x(P + "attention.value_length", 4, "<I", D),
        kv_x(P + "attention.layer_norm_rms_epsilon", 6, "<f", EPS),
        kv_x(P + "rope.dimension_count", 4, "<I", RD), kv_x(P + "rope.freq_base", 6, "<f", BASE),
        kv_a(P + "rope.dimension_sections", 5, "<i", [2, 1, 1, 0]),
        kv_x(P + "expert_count", 4, "<I", NX), kv_x(P + "expert_used_count", 4, "<I", K),
        kv_x(P + "expert_feed_forward_length", 4, "<I", FF), kv_x(P + "expert_shared_feed_forward_length", 4, "<I", FS),
        kv_x(P + "nextn_predict_layers", 4, "<I", 1 if with_mtp else 0),
        kv_x(P + "ssm.conv_kernel", 4, "<I", KC), kv_x(P + "ssm.state_size", 4, "<I", S),
        kv_x(P + "ssm.group_count", 4, "<I", NK), kv_x(P + "ssm.time_step_rank", 4, "<I", NV),
        kv_x(P + "ssm.inner_size", 4, "<I", VD),
        kv_a(P + "attention.recurrent_layers", 7, "<B", [int(r) for r in RA]),
        kv_x(P + "hyper_connection.count", 4, "<I", HC), kv_x(P + "hyper_connection.low_rank", 4, "<I", LR),
        kv_x(P + "attention.indexer.head_count", 4, "<I", IDX_H), kv_x(P + "attention.indexer.key_length", 4, "<I", IDX_D),
        kv_x(P + "attention.indexer.top_k", 4, "<I", 2048),
        kv_a(P + "attention.compress_ratios", 5, "<i", [0 if r else 4 for r in RA]),
        kv_a(P + "ple.layers", 5, "<i", [PLE_LAYER]), kv_x(P + "ple.ngram_size", 4, "<I", PLE_N),
        kv_x(P + "ple.heads_per_ngram", 4, "<I", PLE_PER), kv_x(P + "ple.conv_kernel", 4, "<I", PLE_KERN),
        kv_x(P + "ple.eos_token_id", 4, "<I", PLE_EOS), kv_x(P + "ple.image_token_id", 4, "<I", 0),
        kv_x(P + "embedding_length_per_layer_input", 4, "<I", PLE_HD),
        kv_a(P + "ple.layer_multipliers", 10, "<Q", PLE_MULT), kv_a(P + "ple.head_offsets", 10, "<Q", PLE_OFF),
        kv_a(P + "ple.head_vocab_sizes", 10, "<Q", PLE_VOC),
    ]
    items = list(W.items()) + (list(WM.items()) if with_mtp else [])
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
        self.hist = np.zeros((PLE_KERN - 1) * PLE_N, HCD).reshape(-1, HCD) if False else np.zeros(((PLE_KERN - 1) * PLE_N, HCD))
        self.prev = []
        self.pos = 0
        self.route = []

    def hc_mix(self, res, p, kind):
        w = self.w
        xn = rms(res, w[p + f"hc_{kind}_norm.weight"].reshape(HC, E))
        li = (w[p + f"hc_{kind}_down_inject.weight"] @ xn.reshape(-1)) / HC
        lo, inj = silu(li[:LR]), li[LR:]
        gate = (w[p + f"hc_{kind}_up.weight"] @ lo).reshape(HC, E)
        return (xn * sig(gate)).sum(0) / HC, inj

    def ple(self, res, il, tok):
        w, p = self.w, f"blk.{il}."
        ctx, cut = [tok], False
        for s in range(1, PLE_N):
            t = -1 if (cut or s > len(self.prev)) else self.prev[-s]
            cut = cut or t < 0 or t == PLE_EOS
            ctx.append(PLE_EOS if cut else t)
        emb = np.zeros(PLE_PER * (PLE_N - 1) * PLE_HD)
        for n in range(2, PLE_N + 1):
            mixed = (ctx[0] * PLE_MULT[0]) & M64
            for j in range(1, n):
                mixed ^= (ctx[j] * PLE_MULT[j]) & M64
            for g in range(PLE_PER):
                h = (n - 2) * PLE_PER + g
                row = mixed % PLE_VOC[h] + PLE_OFF[h]
                emb[h * PLE_HD:(h + 1) * PLE_HD] = w["per_layer_token_embd.weight"][row]
        key = w[p + "ple_key.weight"] @ emb
        value = w[p + "ple_value.weight"] @ emb
        kn = rms(key.reshape(HC, E), w[p + "ple_norm_key.weight"].reshape(HC, E))
        qn = rms(res, w[p + "ple_norm_query.weight"].reshape(HC, E))
        s = (kn * qn).sum(-1) / np.sqrt(E)
        gate = sig(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = value[None, :] * gate[:, None]
        norm = rms(gated, w[p + "ple_norm_conv.weight"].reshape(HC, E)).reshape(-1)
        cw = w[p + "ple_conv1d.weight"]  # [HCD, KERN]
        hist_len = (PLE_KERN - 1) * PLE_N
        taps = [self.hist[hist_len - (PLE_KERN - 1 - k) * PLE_N] for k in range(PLE_KERN - 1)] + [norm]
        conv = silu(sum(cw[:, k] * taps[k] for k in range(PLE_KERN)))
        self.hist = np.concatenate([self.hist[1:], norm[None]], 0)
        return res + gated + conv.reshape(HC, E)

    def deltanet(self, il, cur):
        w, p = self.w, f"blk.{il}."
        qkvz = w[p + "attn_qkv_gate.weight"] @ cur
        qkv, z = qkvz[:CD], qkvz[CD:]
        ba = w[p + "ssm_beta_alpha.weight"] @ cur
        beta = sig(ba[:NV])
        g = softplus(ba[NV:] + w[p + "ssm_dt.bias"]) * w[p + "ssm_a"]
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
        o = rms(o, w[p + "ssm_norm.weight"]) * sig(z.reshape(NV, S))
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
        res = np.tile(w["token_embd.weight"][tok], (HC, 1))
        for il in range(NL):
            p = f"blk.{il}."
            if il == PLE_LAYER:
                res = self.ple(res, il, tok)
            cur, inj = self.hc_mix(res, p, "attn")
            blk = self.deltanet(il, cur) if RECR[il] else self.attn(il, cur)
            res = res + 2 * sig(inj)[:, None] * blk[None, :]
            cur, inj = self.hc_mix(res, p, "ffn")
            res = res + 2 * sig(inj)[:, None] * self.moe(il, cur)[None, :]
        xn = rms(res, w["output_hc_norm.weight"].reshape(HC, E))
        lo = silu((w["output_hc_down.weight"] @ xn.reshape(-1)) / HC)
        gate = (w["output_hc_up.weight"] @ lo).reshape(HC, E)
        cur = (xn * sig(gate)).sum(0) / HC
        self.prev.append(tok)
        self.pos += 1
        return w["output.weight"] @ cur


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    write_gguf(os.path.join(out, "mini.gguf"))
    write_gguf(os.path.join(out, "mini_mtp.gguf"), with_mtp=True)   # stesso tronco + blocco MTP (test_gpu_forward: parte MTP)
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
