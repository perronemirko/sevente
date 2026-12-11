#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""make_fake_safetensors.py - genera a mini qwen4exp model as HF safetensors + config.json,
to test tools/safetensors_to_gguf.py (the safetensors input path). Mirrors tests/gen_mini_model.py
dimensions but writes .safetensors (BF16) instead of GGUF.

Uso: make_fake_safetensors.py <cartella>
Then: safetensors_to_gguf.py <cartella> <out.gguf> --config <cartella>/config.json
"""
import json
import os
import struct
import sys

import numpy as np

# ---- mini dims (same as gen_mini_model.py)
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
HCD = HC * E
KD, VD = S * NK, S * NV
CD = 2 * KD + VD
QH, KVD = D * NH, D * NKV

rng = np.random.default_rng(7)


def lin(out, inn, *lead):
    return (rng.normal(0, 1, size=lead + (out, inn)) / np.sqrt(inn)).astype(np.float32)


def nrm(n):
    return (1 + 0.1 * rng.normal(size=n)).astype(np.float32)


# HF-style names (model.layers.N.*) to exercise the default_name_map heuristic
W = {}
W["model.embedding.weight"] = (0.5 * rng.normal(size=(V, E))).astype(np.float32)
W["lm_head.weight"] = lin(V, E)
W["output_hc_norm.weight"] = nrm(HCD)
W["output_hc_down.weight"] = lin(LR, HCD)
W["output_hc_up.weight"] = lin(HCD, LR)
W["per_layer_token_embd.weight"] = (0.5 * rng.normal(size=(PLE_ROWS, PLE_HD))).astype(np.float32)
for il in range(NL):
    p = f"model.layers.{il}."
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


def write_safetensors(path, tensors):
    """tensors: {name: np.ndarray} -> one .safetensors file (BF16)."""
    head = {}
    blobs = []
    off = 0
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name], dtype=np.float32)
        u = a.view(np.uint32)
        b = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        raw = b.tobytes()
        head[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(head, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for raw in blobs:
            f.write(raw)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    write_safetensors(os.path.join(out, "model-00001-of-00001.safetensors"), W)
    # config.json with HF-style aliases (exercises CFG_MAP/CFG_ARR)
    cfg = {
        "num_hidden_layers": NL,
        "hidden_size": E,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": D,
        "rms_norm_eps": EPS,
        "rope_theta": BASE,
        "rope_dim": RD,
        "rope_dimension_sections": [2, 1, 1, 0],
        "num_local_experts": NX,
        "num_experts_per_tok": K,
        "moe_intermediate_size": FF,
        "shared_expert_intermediate_size": FS,
        "ssm_conv_kernel": KC,
        "ssm_state_size": S,
        "ssm_group_count": NK,
        "ssm_time_step_rank": NV,
        "recurrent_layers": [int(r) for r in RECR],
        "hyper_connection_count": HC,
        "hyper_connection_low_rank": LR,
        "indexer_head_count": IDX_H,
        "indexer_head_dim": IDX_D,
        "indexer_top_k": 2048,
        "compress_ratios": [0 if r else 4 for r in RECR],
        "ple_layers": [PLE_LAYER],
        "ple_ngram_size": PLE_N,
        "ple_heads_per_ngram": PLE_PER,
        "ple_conv_kernel": PLE_KERN,
        "ple_eos_token_id": PLE_EOS,
        "ple_image_token_id": 0,
        "ple_head_dim": PLE_HD,
        "ple_layer_multipliers": PLE_MULT,
        "ple_head_offsets": PLE_OFF,
        "ple_head_vocab_sizes": PLE_VOC,
    }
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    # tokenizer.json (HF fast, BPE byte-level): vocab = printable ASCII single tokens + a few merges
    vocab = {chr(i): i for i in range(32, 127)}
    merges = [["a", "b"], ["ab", "c"]]
    tok = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "eos_token": "\n", "pad_token": " ",
    }
    with open(os.path.join(out, "tokenizer.json"), "w") as f:
        json.dump(tok, f)
    print(f"wrote {out}: safetensors ({len(W)} tensori) + config.json + tokenizer.json")


if __name__ == "__main__":
    main()
