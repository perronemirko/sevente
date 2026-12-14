#!/usr/bin/env python3
"""Controlla un GGUF: tipo di ogni tensore layer per layer e tensori a zero o troncati.
Uso: python3 gguf_check.py modello.gguf     (solo libreria standard, sola lettura)"""
import os
import re
import struct
import sys
from collections import defaultdict

# id -> (nome, elementi per blocco, byte per blocco)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
         11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
         18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
         21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
         30: ("BF16", 1, 2)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}


def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def rstr(f):
    return f.read(rd(f, "<Q")).decode("utf-8", "replace")


def rval(f, t):
    if t == 8:
        return rstr(f)
    if t == 9:
        et, n = rd(f, "<I"), rd(f, "<Q")
        if et in SCALAR:
            f.seek(n * struct.calcsize(SCALAR[et]), 1)
        else:
            for _ in range(n):
                rval(f, et)
        return None
    return rd(f, SCALAR[t])


def scan(f, start, size, total):
    if start + size > total:
        return "TRONCATO"
    f.seek(start)
    left = size
    while left:
        b = f.read(min(1 << 24, left))
        if b.count(0) != len(b):
            break
        left -= len(b)
    else:
        return "TUTTO ZERO"
    if size > 8192:
        f.seek(start + size - 4096)
        if f.read(4096).count(0) == 4096:
            return "CODA A ZERO"
    return None


def ranges(nums):
    out = []
    for n in sorted(nums):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def main(path):
    total = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit("non e' un file GGUF")
        rd(f, "<I")
        n_tensors, n_kv = rd(f, "<Q"), rd(f, "<Q")
        align = 32
        for _ in range(n_kv):
            key = rstr(f)
            val = rval(f, rd(f, "<I"))
            if key == "general.alignment":
                align = val
        tensors = []
        for _ in range(n_tensors):
            name = rstr(f)
            dims = [rd(f, "<Q") for _ in range(rd(f, "<I"))]
            tensors.append((name, dims, rd(f, "<I"), rd(f, "<Q")))
        data0 = (f.tell() + align - 1) // align * align

        per_suffix = defaultdict(lambda: defaultdict(list))
        other, bad = [], []
        for name, dims, t, off in tensors:
            tname, blk, bsize = TYPES.get(t, (f"tipo{t}", None, None))
            m = re.match(r"blk\.(\d+)\.(.+)", name)
            if m:
                per_suffix[m.group(2)][tname].append(int(m.group(1)))
            else:
                other.append((name, tname, dims))
            if blk is None:
                continue
            n = 1
            for d in dims:
                n *= d
            status = scan(f, data0 + off, n // blk * bsize, total)
            if status:
                bad.append((off, name, tname, status))

    print("== tipi per tensore (layer) ==")
    for suffix in sorted(per_suffix):
        parts = [f"{t}[{ranges(ls)}]" for t, ls in sorted(per_suffix[suffix].items())]
        print(f"{suffix:28s} {'  '.join(parts)}")
    print("== fuori dai layer ==")
    for name, tname, dims in other:
        print(f"{name:28s} {tname}  {'x'.join(map(str, dims))}")
    print(f"== tensori a zero o troncati: {len(bad)} ==")
    for _, name, tname, status in sorted(bad)[:40]:
        print(f"{status:12s} {name} ({tname})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])