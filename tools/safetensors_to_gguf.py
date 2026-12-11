#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""safetensors_to_gguf.py - converta HF safetensors (Qwen4-35B-A3B, https://huggingface.co/Qwen/Qwen4-35B-A3B)
a GGUF v3 qwen4exp, quantizato (q8_0 | bf16 | f32). The engine reads ONLY GGUF (mmap + quant layout);
safetensors e' BF16 native, so the path is: download safetensors -> convert ONCE -> sidecar .gguf.

Uso:
  safetensors_to_gguf.py <dir-modello | shard1.safetensors> <out.gguf> [--qtype q8_0|bf16|f32]
      [--config config.json] [--tokenizer tokenizer.json] [--name-map map.json]

Letture safetensors: pure-python header (8B LE + JSON) + numpy bytes. Sharded (model-00001-of-00008.safetensors
+ index.json) supported.

Names: default heuristic (HF -> qwen4exp GGUF):
  model.layers.N.<suffix>  ->  blk.N.<suffix>
  model.embedding / token_embeddings -> token_embd.weight ; lm_head -> output.weight
  per-expert experts.M.gate_proj -> fused ffn_gate_exps (needs all M present)
Override with --name-map JSON {hf_name: gguf_name} (exact, or regex if key starts with "re:").

Hparams: from config.json via alias table (CFG_MAP); any key already prefixed "qwen4exp." is passthrough.
Tokenizer: from tokenizer.json (HF fast, BPE/ByteLevel) -> tokenizer.ggml.{model,tokens,merges,eos,pad}.
NOTE: the alias table matches the HF repo layout at the time of writing; if the repo changes names,
pass --name-map and/or --config with explicit qwen4exp.* keys.
"""
import json
import os
import re
import struct
import sys

import numpy as np

# ggml dtype -> (id, elems_per_block, bytes_per_block)
T = {"F32": (0, 1, 4), "F16": (1, 1, 2), "BF16": (30, 1, 2), "Q8_0": (8, 32, 34)}

# config.json (HF) -> chiavi GGUF qwen4exp.*
CFG_MAP = {
    "qwen4exp.block_count": ["num_hidden_layers"],
    "qwen4exp.nextn_predict_layers": ["num_nextn_predict_layers", "nextn_predict_layers"],
    "qwen4exp.embedding_length": ["hidden_size"],
    "qwen4exp.attention.head_count": ["num_attention_heads"],
    "qwen4exp.attention.head_count_kv": ["num_key_value_heads"],
    "qwen4exp.attention.key_length": ["head_dim"],
    "qwen4exp.attention.value_length": ["head_dim"],
    "qwen4exp.attention.layer_norm_rms_epsilon": ["rms_norm_eps", "attention.rms_norm_eps"],
    "qwen4exp.rope.freq_base": ["rope_theta"],
    "qwen4exp.rope.dimension_count": ["rope_dim", "partial_rotary_factor"],
    "qwen4exp.expert_count": ["num_local_experts", "num_experts"],
    "qwen4exp.expert_used_count": ["num_experts_per_tok"],
    "qwen4exp.expert_feed_forward_length": ["moe_intermediate_size"],
    "qwen4exp.expert_shared_feed_forward_length": ["shared_expert_intermediate_size"],
    "qwen4exp.ssm.conv_kernel": ["ssm_conv_kernel", "dssm_conv_kernel"],
    "qwen4exp.ssm.state_size": ["ssm_state_size", "dssm_state_size"],
    "qwen4exp.ssm.group_count": ["ssm_group_count", "dssm_num_v_heads"],
    "qwen4exp.ssm.time_step_rank": ["ssm_time_step_rank", "dssm_rank"],
    "qwen4exp.ssm.inner_size": ["ssm_inner_size", "inner_size"],
    "qwen4exp.hyper_connection.count": ["hyper_connection_count", "num_hyper_connections"],
    "qwen4exp.hyper_connection.low_rank": ["hyper_connection_low_rank", "hc_low_rank"],
    "qwen4exp.attention.indexer.head_count": ["indexer_head_count", "qsa_head_count"],
    "qwen4exp.attention.indexer.key_length": ["indexer_head_dim", "qsa_head_dim"],
    "qwen4exp.attention.indexer.top_k": ["indexer_top_k", "qsa_top_k"],
    "qwen4exp.ple.ngram_size": ["ple_ngram_size", "ngram_size"],
    "qwen4exp.ple.heads_per_ngram": ["ple_heads_per_ngram"],
    "qwen4exp.ple.conv_kernel": ["ple_conv_kernel"],
    "qwen4exp.ple.eos_token_id": ["ple_eos_token_id"],
    "qwen4exp.ple.image_token_id": ["ple_image_token_id"],
    "qwen4exp.embedding_length_per_layer_input": ["ple_head_dim", "per_layer_input_dim"],
}
# arrays (config -> GGUF array): list of int
CFG_ARR = {
    "qwen4exp.rope.dimension_sections": ["rope_dimension_sections"],
    "qwen4exp.attention.recurrent_layers": ["recurrent_layers", "delta_net_layers"],
    "qwen4exp.attention.compress_ratios": ["compress_ratios", "attention_chunk_size"],
    "qwen4exp.ple.layers": ["ple_layers", "per_layer_input_layers"],
    "qwen4exp.ple.layer_multipliers": ["ple_layer_multipliers", "layer_multipliers"],
    "qwen4exp.ple.head_offsets": ["ple_head_offsets", "head_offsets"],
    "qwen4exp.ple.head_vocab_sizes": ["ple_head_vocab_sizes", "head_vocab_sizes"],
}
# arrays the loader reads as UNSIGNED (.au): must be emitted as u64, not i64
CFG_ARR_UNSIGNED = {
    "qwen4exp.attention.recurrent_layers",
    "qwen4exp.ple.layer_multipliers",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
}
# chiavi tokenizer special
CFG_EOS = ["eos_token_id", "eos_token"]
CFG_PAD = ["pad_token_id", "pad_token"]


def bytes_to_unicode():
    """GPT-2 byte-level map (same as engine tokenizer: C = space)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def to_bytelevel(s):
    m = bytes_to_unicode()
    return "".join(m[b] for b in s.encode("utf-8"))


def read_safetensors(path):
    """{name: np.float32 array} from one .safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in head.items():
            if name == "__metadata__":
                continue
            dt, shp = info["dtype"], info["shape"]
            lo, hi = info["data_offsets"]
            f.seek(base + lo)
            raw = np.frombuffer(f.read(hi - lo), dtype=np.uint8)
            if dt == "F32":
                a = raw.view(np.float32)
            elif dt == "BF16":
                a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                a = raw.view(np.float16).astype(np.float32)
            elif dt == "I64":
                a = raw.view(np.int64).astype(np.float32)
            else:
                raise ValueError("dtype safetensors non supportato: " + dt + " for " + name)
            out[name] = a.reshape(shp)
        return out


def find_shards(src):
    """dir | shard1.safetensors -> list of files (ordered)."""
    if os.path.isdir(src):
        idx = os.path.join(src, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                w = json.load(f)["weight_map"]
            return sorted(set(os.path.join(src, p) for p in w.values()))
        return sorted(os.path.join(src, p) for p in os.listdir(src) if p.endswith(".safetensors"))
    return [src]


def default_name_map(names):
    """HF -> GGUF heuristic; unknown names pass through (so a GGUF-style safetensors works)."""
    out = {}
    for n in names:
        m = re.match(r"^model\.layers\.(\d+)\.(.+)$", n)
        if m:
            out[n] = "blk." + m.group(1) + "." + m.group(2)
        elif n in ("model.embedding.weight", "token_embeddings", "embeddings"):
            out[n] = "token_embd.weight"
        elif n in ("lm_head.weight", "output"):
            out[n] = "output.weight"
        else:
            out[n] = n
    return out


def must_f32(name):
    """Names the loader (src/model.cpp) validates as F32 (vec=true)."""
    if name.endswith((".bias",)) or name.endswith("ssm_a"):
        return True
    if "norm" in name:
        return True
    if name.endswith("ssm_conv1d.weight") or name.endswith("ffn_gate_inp.weight") or name.endswith("ffn_gate_inp_shexp.weight"):
        return True
    return False


def quantize(x, qtype):
    """x: np.float32 contiguous -> (ggml_type, bytes)."""
    if qtype == "f32":
        return "F32", x.astype(np.float32).tobytes()
    if qtype == "bf16":
        u = x.astype(np.float32).view(np.uint32)
        b = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        return "BF16", b.tobytes()
    if qtype == "q8_0":
        if x.size % 32:
            raise ValueError("size not multiple of 32 for q8_0")
        xb = x.reshape(-1, 32)
        amax = np.abs(xb).max(axis=1)
        d = (amax / 127.0).astype(np.float32)
        q = np.rint(xb / np.where(d[:, None] == 0, 1.0, d[:, None]))
        q = np.clip(q, -127, 127).astype(np.int8)
        buf = np.zeros((xb.shape[0], 34), dtype=np.uint8)
        buf[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
        buf[:, 2:] = q.view(np.uint8)
        return "Q8_0", buf.tobytes()
    raise ValueError("qtype unknown: " + qtype)


def s(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_str(key, v):
    return s(key) + struct.pack("<I", 8) + s(v)


def kv_num(key, v):
    if isinstance(v, bool):
        return s(key) + struct.pack("<IB", 7, int(v))
    if isinstance(v, int):
        return s(key) + struct.pack("<Iq", 11, v)
    return s(key) + struct.pack("<Id", 12, float(v))


def kv_arr(key, vals):
    if not vals:
        return b""
    if isinstance(vals[0], str):
        return s(key) + struct.pack("<IIQ", 9, 8, len(vals)) + b"".join(s(v) for v in vals)
    if key in CFG_ARR_UNSIGNED:
        return s(key) + struct.pack("<IIQ", 9, 10, len(vals)) + b"".join(struct.pack("<Q", int(v)) for v in vals)
    return s(key) + struct.pack("<IIQ", 9, 11, len(vals)) + b"".join(struct.pack("<q", int(v)) for v in vals)


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        return 2
    src, dst = args[0], args[1]
    qtype, cfg_path, tok_path, nmap_path = "q8_0", None, None, None
    i = 2
    while i < len(args):
        a = args[i]
        if a == "--qtype":
            qtype = args[i + 1]; i += 2
        elif a == "--config":
            cfg_path = args[i + 1]; i += 2
        elif a == "--tokenizer":
            tok_path = args[i + 1]; i += 2
        elif a == "--name-map":
            nmap_path = args[i + 1]; i += 2
        else:
            print("arg unknown: " + a); return 2

    tensors = {}
    for sh in find_shards(src):
        tensors.update(read_safetensors(sh))
    print("safetensors tensori: %d" % len(tensors))
    if not tensors:
        print("no .safetensors found in " + src)
        return 2

    nmap = default_name_map(tensors.keys())
    if nmap_path:
        with open(nmap_path) as f:
            user = json.load(f)
        for hf, gg in user.items():
            if hf.startswith("re:"):
                pat = re.compile(hf[3:])
                for n in list(tensors):
                    if pat.search(n):
                        nmap[n] = pat.sub(gg, n)
            else:
                nmap[hf] = gg
    renamed = {}
    for n, a in tensors.items():
        g = nmap.get(n, n)
        if g in renamed:
            raise ValueError("collision GGUF name: " + g)
        renamed[g] = a
    tensors = renamed

    # hparams from config.json
    cfg = {}
    if cfg_path:
        with open(cfg_path) as f:
            cfg = json.load(f)
    kvs = [kv_str("general.architecture", "qwen4exp")]
    # resolve every config key (scalar + array) into vals first, then emit
    vals = {}
    for gg, aliases in CFG_MAP.items():
        for a in aliases:
            if a in cfg:
                vals[gg] = cfg[a]
                break
        if gg in cfg:
            vals[gg] = cfg[gg]
    for gg, aliases in CFG_ARR.items():
        for a in aliases:
            if a in cfg:
                vals[gg] = cfg[a]
                break
        if gg in cfg:
            vals[gg] = cfg[gg]
    # derive ssm.inner_size from the product (the loader validates the product)
    if "qwen4exp.ssm.state_size" in vals and "qwen4exp.ssm.time_step_rank" in vals:
        vals["qwen4exp.ssm.inner_size"] = vals["qwen4exp.ssm.state_size"] * vals["qwen4exp.ssm.time_step_rank"]
    # optional defaults
    vals.setdefault("qwen4exp.nextn_predict_layers", 0)
    vals.setdefault("qwen4exp.rope.dimension_sections", [0, 0, 0, 0])
    missing = []
    for gg in CFG_MAP:
        if gg not in vals:
            missing.append(gg)
        else:
            kvs.append(kv_num(gg, vals[gg]))
    for gg in CFG_ARR:
        if gg not in vals:
            missing.append(gg)
        else:
            kvs.append(kv_arr(gg, vals[gg]))
    if missing:
        print("hparams missing from config.json (pass --config with qwen4exp.* keys or --name-map):")
        for m_ in missing:
            print("  " + m_)
        return 3

    # tokenizer
    if tok_path:
        with open(tok_path) as f:
            tk = json.load(f)
        vocab = tk["model"]["vocab"]
        n = max(vocab.values()) + 1
        toks = [""] * n
        for t, tid in vocab.items():
            toks[tid] = to_bytelevel(t)
        merges = ["%s %s" % (to_bytelevel(a), to_bytelevel(b)) for a, b in tk["model"].get("merges", [])]
        kvs.append(kv_str("tokenizer.ggml.model", "gpt2"))
        kvs.append(kv_arr("tokenizer.ggml.tokens", toks))
        kvs.append(kv_arr("tokenizer.ggml.merges", merges))
        eos = tk.get("eos_token")
        if eos and eos in vocab:
            kvs.append(kv_num("tokenizer.ggml.eos_token_id", vocab[eos]))
        pad = tk.get("pad_token")
        if pad and pad in vocab:
            kvs.append(kv_num("tokenizer.ggml.padding_token_id", vocab[pad]))
        if "chat_template" in cfg:
            kvs.append(kv_str("tokenizer.chat_template", cfg["chat_template"]))

    # write single-shard GGUF
    align = 32
    infos, off = b"", 0
    data = []
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name], dtype=np.float32)
        # the loader (src/model.cpp) requires F32 for norms, biases, router, ssm_conv1d, ssm_a
        if must_f32(name):
            t, raw = quantize(a, "f32")
        else:
            t, raw = quantize(a, qtype)
        dims = list(reversed(a.shape))  # ggml = reversed torch shape, same byte order
        tid, be, bb = T[t]
        if dims[0] % be:
            raise ValueError("ne0 not multiple of block for " + name)
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", tid, off)
        data.append(raw)
        off += (len(raw) + align - 1) // align * align
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    pad = (len(head) + align - 1) // align * align - len(head)
    with open(dst, "wb") as f:
        f.write(head)
        f.write(b"\0" * pad)
        for raw in data:
            f.write(raw)
            f.write(b"\0" * ((len(raw) + align - 1) // align * align - len(raw)))
    print("wrote %s (%d tensori, %.2f GB)" % (dst, len(tensors), os.path.getsize(dst) / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main())
