#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""Genera due shard GGUF FINTI (file sparsi, dati a zero) con nomi, shape e tipi del Qwen4-35B-A3B UD-Q4_K_XL
come da dump (meta.txt, exps_types.txt, tensors*.txt). Serve solo a provare loader e validazione senza i 36 GB.
Non occupa spazio reale (sparse file). Uso: make_fake_gguf.py <cartella_output>
"""
import os
import struct
import sys

# id ggml -> (elementi per blocco, byte per blocco)
T = {"F32": (0, 1, 4), "F16": (1, 1, 2), "BF16": (30, 1, 2), "Q8_0": (8, 32, 34), "Q4_K": (12, 256, 144),
     "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210), "IQ4_NL": (20, 32, 18),
     "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110), "IQ4_XS": (23, 256, 136)}

E, HC, LR, NX, FF = 2048, 8192, 256, 256, 512
VOCAB = 248320
PLE_ROWS = 160003584


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def kv_scalar(key, tid, fmt, v):
    return s(key) + struct.pack("<I", tid) + struct.pack(fmt, v)


def kv_str(key, v):
    return s(key) + struct.pack("<I", 8) + s(v)


def kv_arr(key, etid, fmt, vals):
    return s(key) + struct.pack("<I", 9) + struct.pack("<IQ", etid, len(vals)) + b"".join(struct.pack(fmt, v) for v in vals)


def tensors():
    """(nome, [ne...], tipo)"""
    out = []
    add = lambda n, d, t: out.append((n, d, t))
    add("token_embd.weight", [E, VOCAB], "IQ4_NL")
    add("output.weight", [E, VOCAB], "Q6_K")
    add("output_hc_norm.weight", [HC], "F32")
    add("output_hc_down.weight", [HC, LR], "Q8_0")
    add("output_hc_up.weight", [LR, HC], "Q8_0")
    for il in range(41):
        mtp = il == 40
        q = "Q5_K" if mtp else "Q8_0"
        recr = (il % 4 != 3) and not mtp
        p = f"blk.{il}."
        add(p + "hc_attn_norm.weight", [HC], "F32")
        add(p + "hc_attn_up.weight", [LR, HC], q)
        add(p + "hc_attn_down_inject.weight", [HC, LR + 4], q)
        add(p + "hc_ffn_norm.weight", [HC], "F32")
        add(p + "hc_ffn_up.weight", [LR, HC], q)
        add(p + "hc_ffn_down_inject.weight", [HC, LR + 4], q)
        if recr:
            add(p + "attn_qkv_gate.weight", [E, 12288], q)
            add(p + "ssm_conv1d.weight", [4, 8192], "F32")
            add(p + "ssm_dt.bias", [32], "F32")
            add(p + "ssm_a", [32], "F32")
            add(p + "ssm_beta_alpha.weight", [E, 64], q)
            add(p + "ssm_norm.weight", [128], "F32")
            add(p + "ssm_out.weight", [4096, E], q)
        else:
            add(p + "attn_q.weight", [E, 8192], q)
            add(p + "attn_k.weight", [E, 512], q)
            add(p + "attn_v.weight", [E, 512], q)
            add(p + "attn_output.weight", [4096, E], q)
            add(p + "attn_q_norm.weight", [256], "F32")
            add(p + "attn_k_norm.weight", [256], "F32")
            add(p + "indexer.q_proj.weight", [E, 512], "BF16")
            add(p + "indexer.k_proj.weight", [E, 128], "BF16")
            add(p + "indexer.q_norm.weight", [128], "F32")
            add(p + "indexer.k_norm.weight", [128], "F32")
        if il == 1:
            add(p + "ple_key.weight", [E, HC], "BF16")
            add(p + "ple_value.weight", [E, E], "BF16")
            add(p + "ple_conv1d.weight", [4, HC], "F16")
            add(p + "ple_norm_key.weight", [HC], "F32")
            add(p + "ple_norm_query.weight", [HC], "F32")
            add(p + "ple_norm_conv.weight", [HC], "F32")
        add(p + "ffn_gate_inp.weight", [E, NX], "F32")
        add(p + "ffn_gate_inp_shexp.weight", [E, 1], "F32")
        gu = "Q5_K" if (il >= 24) else "Q4_K"
        dn = "Q5_K" if il < 16 else "Q6_K"
        if mtp:
            gu = dn = "Q5_K"
        # exercise the full Unsloth quant ladder on a few layers (loader + row_bytes must accept them)
        if il == 2:
            gu = "Q2_K"
        if il == 5:
            gu = "Q3_K"
        if il == 7:
            dn = "IQ4_XS"
        add(p + "ffn_gate_exps.weight", [E, FF, NX], gu)
        add(p + "ffn_up_exps.weight", [E, FF, NX], gu)
        add(p + "ffn_down_exps.weight", [FF, E, NX], dn)
        add(p + "ffn_gate_shexp.weight", [E, FF], q)
        add(p + "ffn_up_shexp.weight", [E, FF], q)
        add(p + "ffn_down_shexp.weight", [FF, E], q)
        if mtp:
            add(p + "nextn.eh_proj.weight", [2 * E, E], "Q5_K")
            add(p + "nextn.enorm.weight", [E], "F32")
            add(p + "nextn.hnorm.weight", [HC], "F32")
            add(p + "nextn.hc_head_norm.weight", [HC], "F32")
            add(p + "nextn.hc_head_down.weight", [HC, LR], "Q5_K")
            add(p + "nextn.hc_head_up.weight", [LR, HC], "Q5_K")
    return out


def nbytes(dims, t):
    n = 1
    for d in dims:
        n *= d
    _, be, bb = T[t]
    assert dims[0] % be == 0, (dims, t)
    return n // be * bb


def write_shard(path, kvs, tens, align=32):
    n_kv = len(kvs)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tens), n_kv) + b"".join(kvs)
    infos, off = b"", 0
    for name, dims, t in tens:
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", T[t][0], off)
        off += (nbytes(dims, t) + align - 1) // align * align
    hdr = head + infos
    start = (len(hdr) + align - 1) // align * align
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(b"\0" * (start - len(hdr)))
        f.seek(start + off - 1)
        f.write(b"\0")
    return start + off


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    P = "qwen4exp."
    inc = [0, 60, 84, 102, 120, 122, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220]
    vocab = [10000019 + i for i in inc]
    offs = [sum(vocab[:i]) for i in range(16)]
    assert sum(vocab) <= PLE_ROWS
    recr = [(i % 4 != 3) and i != 40 for i in range(41)]
    kvs = [
        kv_str("general.architecture", "qwen4exp"),
        kv_scalar(P + "block_count", 4, "<I", 41),
        kv_scalar(P + "embedding_length", 4, "<I", E),
        kv_scalar(P + "attention.head_count", 4, "<I", 16),
        kv_scalar(P + "attention.head_count_kv", 4, "<I", 2),
        kv_scalar(P + "attention.key_length", 4, "<I", 256),
        kv_scalar(P + "attention.value_length", 4, "<I", 256),
        kv_scalar(P + "attention.layer_norm_rms_epsilon", 6, "<f", 1e-6),
        kv_scalar(P + "rope.dimension_count", 4, "<I", 64),
        kv_scalar(P + "rope.freq_base", 6, "<f", 1e7),
        kv_arr(P + "rope.dimension_sections", 5, "<i", [11, 11, 10, 0]),
        kv_scalar(P + "expert_count", 4, "<I", 256),
        kv_scalar(P + "expert_used_count", 4, "<I", 8),
        kv_scalar(P + "expert_feed_forward_length", 4, "<I", 512),
        kv_scalar(P + "expert_shared_feed_forward_length", 4, "<I", 512),
        kv_scalar(P + "nextn_predict_layers", 4, "<I", 1),
        kv_scalar(P + "ssm.conv_kernel", 4, "<I", 4),
        kv_scalar(P + "ssm.state_size", 4, "<I", 128),
        kv_scalar(P + "ssm.group_count", 4, "<I", 16),
        kv_scalar(P + "ssm.time_step_rank", 4, "<I", 32),
        kv_scalar(P + "ssm.inner_size", 4, "<I", 4096),
        kv_arr(P + "attention.recurrent_layers", 7, "<B", [int(x) for x in recr]),
        kv_scalar(P + "hyper_connection.count", 4, "<I", 4),
        kv_scalar(P + "hyper_connection.low_rank", 4, "<I", 256),
        kv_scalar(P + "attention.indexer.head_count", 4, "<I", 4),
        kv_scalar(P + "attention.indexer.key_length", 4, "<I", 128),
        kv_scalar(P + "attention.indexer.top_k", 4, "<I", 2048),
        kv_arr(P + "attention.compress_ratios", 5, "<i", [0 if r else 4 for r in recr]),
        kv_arr(P + "ple.layers", 5, "<i", [1]),
        kv_scalar(P + "ple.ngram_size", 4, "<I", 3),
        kv_scalar(P + "ple.heads_per_ngram", 4, "<I", 8),
        kv_scalar(P + "ple.conv_kernel", 4, "<I", 4),
        kv_scalar(P + "ple.eos_token_id", 4, "<I", 248044),
        kv_scalar(P + "ple.image_token_id", 4, "<I", 248056),
        kv_scalar(P + "embedding_length_per_layer_input", 4, "<I", 128),
        kv_arr(P + "ple.layer_multipliers", 10, "<Q", [23703573157769, 20109073645365, 8052911324071]),
        kv_arr(P + "ple.head_offsets", 10, "<Q", offs),
        kv_arr(P + "ple.head_vocab_sizes", 10, "<Q", vocab),
        kv_scalar("tokenizer.ggml.eos_token_id", 4, "<I", 248046),
        kv_scalar("tokenizer.ggml.padding_token_id", 4, "<I", 248044),
        kv_scalar("split.no", 3, "<H", 0),
        kv_scalar("split.tensors.count", 5, "<i", 912),
        kv_scalar("split.count", 2, "<H", 2),
    ]
    t1 = tensors()
    assert len(t1) == 911, len(t1)
    f1 = os.path.join(out, "fake-00001-of-00002.gguf")
    f2 = os.path.join(out, "fake-00002-of-00002.gguf")
    sz1 = write_shard(f1, kvs, t1)
    kv2 = [kv_scalar("split.no", 3, "<H", 1), kv_scalar("split.count", 2, "<H", 2), kv_scalar("split.tensors.count", 5, "<i", 912)]
    sz2 = write_shard(f2, kv2, [("per_layer_token_embd.weight", [128, PLE_ROWS], "IQ4_NL")])
    print(f"scritti {f1} ({sz1 / 1e9:.2f} GB sparso, 911 tensori) e {f2} ({sz2 / 1e9:.2f} GB sparso)")


if __name__ == "__main__":
    main()
