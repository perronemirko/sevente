#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""Ad-hoc tokenizer support: inject tokenizer.ggml.* metadata into a GGUF that lacks it.

Some HF GGUFs (e.g. unsloth/Qwen3.6-35B-A3B-GGUF) ship the weights but NO tokenizer metadata,
so the engine's Vocab::load throws and the server feeds garbage ids (degenerate output).
This tool re-stamps the GGUF header with the tokenizer metadata read from the HF tokenizer.json
(fast-tokenizers BPE/ByteLevel), using the SAME mapping as tools/safetensors_to_gguf.py.
The tensor data blob is copied byte-for-byte (offsets are relative to data_start, so they stay valid).

  uso: gguf_inject_tokenizer.py <in.gguf> <tokenizer.json> <out.gguf>
Then serve <out.gguf> as usual (the engine reads tokenizer.ggml.* and tokenizes correctly).
"""
import os
import struct
import sys
import json


def bytes_to_unicode():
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


# ---- GGUF header reader (returns parsed KV + raw tensor-info bytes + data region) ----
def s_(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def kv_str(k, v):
    return s_(k) + struct.pack("<I", 8) + s_(v)


def kv_arr_str(k, vals):
    return s_(k) + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(vals)) + b"".join(s_(v) for v in vals)


def kv_num(k, v):
    return s_(k) + struct.pack("<I", 4) + struct.pack("<I", v)


def read_header(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"GGUF", "not gguf"
    ver, = struct.unpack("<I", data[4:8])
    n_tensors, = struct.unpack("<Q", data[8:16])
    n_kv, = struct.unpack("<Q", data[16:24])
    off = 24

    def rd_str():
        nonlocal off
        (l,) = struct.unpack("<Q", data[off:off + 8]); off += 8
        v = data[off:off + l].decode("utf-8", "replace"); off += l
        return v

    def rd_scalar(t):
        nonlocal off
        if t in (0, 1, 7):
            v = data[off]; off += 1; return v
        if t in (2, 3):
            v = struct.unpack("<H", data[off:off + 2])[0]; off += 2; return v
        if t in (4, 5, 6):
            v = struct.unpack("<I", data[off:off + 4])[0]; off += 4; return v
        if t in (10, 11, 12):
            v = struct.unpack("<Q", data[off:off + 8])[0]; off += 8; return v
        return None

    kv_keys = []
    for _ in range(n_kv):
        k = rd_str()
        t, = struct.unpack("<I", data[off:off + 4]); off += 4
        if t == 9:  # array
            at, = struct.unpack("<I", data[off:off + 4]); off += 4
            n, = struct.unpack("<Q", data[off:off + 8]); off += 8
            for _ in range(n):
                if at == 8: rd_str()
                else: rd_scalar(at)
        elif t == 8:
            rd_str()
        else:
            rd_scalar(t)
        kv_keys.append(k)

    # tensor infos (skip, keep raw)
    tinfo_start = off
    for _ in range(n_tensors):
        rd_str()
        nd, = struct.unpack("<I", data[off:off + 4]); off += 4
        for _ in range(nd): off += 8
        off += 4  # dtype
        off += 8  # offset
    tinfo_end = off
    align = 32
    # alignment may be in kv; default 32 (matches the writer). data_start = align up from tinfo_end.
    data_start = (tinfo_end + align - 1) // align * align
    return {
        "ver": ver, "n_tensors": n_tensors, "n_kv": n_kv,
        "kv_end": tinfo_start, "tinfo_end": tinfo_end, "data_start": data_start,
        "kv_keys": set(kv_keys), "raw": data,
    }


def main():
    if len(sys.argv) != 4:
        sys.stderr.write("uso: %s <in.gguf> <tokenizer.json> <out.gguf>\n" % sys.argv[0])
        return 2
    inp, tokp, outp = sys.argv[1], sys.argv[2], sys.argv[3]

    h = read_header(inp)
    if "tokenizer.ggml.model" in h["kv_keys"]:
        print("tokenizer metadata already present in %s; nothing to do." % inp)
        return 0

    with open(tokp) as f:
        tk = json.load(f)
    vocab = tk["model"]["vocab"]
    n = max(vocab.values()) + 1
    toks = [""] * n
    for t, tid in vocab.items():
        toks[tid] = to_bytelevel(t)
    merges = ["%s %s" % (to_bytelevel(a), to_bytelevel(b)) for a, b in tk["model"].get("merges", [])]
    kvs = [kv_str("tokenizer.ggml.model", "gpt2"),
           kv_arr_str("tokenizer.ggml.tokens", toks),
           kv_arr_str("tokenizer.ggml.merges", merges)]
    eos = tk.get("eos_token")
    if eos and eos in vocab:
        kvs.append(kv_num("tokenizer.ggml.eos_token_id", vocab[eos]))
    pad = tk.get("pad_token")
    if pad and pad in vocab:
        kvs.append(kv_num("tokenizer.ggml.padding_token_id", vocab[pad]))

    raw = h["raw"]
    # GGUF layout: [magic+ver][n_tensors][n_kv][KV...][tensor infos][pad][data].
    # Insert the new KV at the end of the existing KV block (before tensor infos) and bump n_kv.
    head = bytearray(raw[:8]) + struct.pack("<QQ", h["n_tensors"], h["n_kv"] + len(kvs))
    kv_block = raw[24:h["kv_end"]]      # existing KV bytes
    tinfo_block = raw[h["kv_end"]:h["data_start"]]  # tensor infos + alignment padding
    data_blob = raw[h["data_start"]:]

    new_hdr = head + kv_block + b"".join(kvs) + tinfo_block
    # recompute data_start alignment for the new header
    new_data_start = (len(new_hdr) + 32 - 1) // 32 * 32
    new_hdr += b"\0" * (new_data_start - len(new_hdr))
    with open(outp, "wb") as f:
        f.write(new_hdr)
        f.write(data_blob)
    print("wrote %s: +tokenizer.ggml.* (%d tokens, %d merges) from %s; data blob copied verbatim (%.2f GB)."
          % (outp, len(toks), len(merges), tokp, len(data_blob) / 1e9))
    return 0


if __name__ == "__main__":
    main()
