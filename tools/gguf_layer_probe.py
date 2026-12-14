#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
"""Probe dei data di LAYER N di un GGUF: dequantiza i tensori di quell layer (plus output/output_norm)
e stampo dae di realta' e' dae (min/max/mean/absmax/fraction zero + sample). Serve a distinguerle
"weights a zero / download incompleto" dae "weights integri". Pure python, sola' lettura, no GPU.
Port dei dequantizeri e' faithful dae src/dequant.cpp. iQ3_S codebook e' parsa dae src/iq3s_table.h.
Uso: python3 gguf_layer_probe.py model.gguf [layer] [--max-blocks N]
"""
import os
import re
import struct
import sys
from collections import defaultdict

# id ggml -> (nome, elementi per bloco, byte per bloco)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
         11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
         18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
         21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
         30: ("BF16", 1, 2)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}

KQ2XS = [1, 2, 4, 8, 16, 32, 64, 128]   # kmask_iq2xs (ggml-common.h)
KIQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def load_iq3s_grid():
    """Parsa iq3s_grid[512] dae src/iq3s_table.h (faithful, no duplicate the table)."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "src", "iq3s_table.h")
    if not os.path.isfile(path):
        path = "src/iq3s_table.h"
    txt = open(path).read()
    body = txt.split("{", 1)[1].split("}", 1)[0]
    vals = [int(t, 16) for t in re.findall(r"0x[0-9a-fA-F]+", body)]
    if len(vals) != 512:
        raise SystemExit("cannot parse iq3s_grid (got %d)" % len(vals))
    return vals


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


def fp16(b, o):
    return struct.unpack("<e", b[o:o + 2])[0]


def bf16(b, o):
    return struct.unpack("<f", struct.pack("<I", struct.unpack("<H", b[o:o + 2])[0] << 16))[0]


def scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def dq(tid, blk):
    """Dequantiza' i bloco dae byte blk -> list dae float (elems dae TYPES[tid][1])."""
    if tid == 0:
        return list(struct.unpack("<%df" % (len(blk) // 4), blk))
    if tid == 1:
        return list(struct.unpack("<%dh" % (len(blk) // 2), blk))
    if tid == 30:
        return [bf16(blk, 2 * i) for i in range(len(blk) // 2)]
    if tid == 8:  # Q8_0
        d = fp16(blk, 0)
        return [d * struct.unpack("<b", blk[2 + j:3 + j])[0] for j in range(32)]
    if tid == 20:  # IQ4_NL
        d = fp16(blk, 0)
        out = [0.0] * 32
        for j in range(16):
            out[j] = d * KIQ4NL[blk[2 + j] & 0xF]
            out[j + 16] = d * KIQ4NL[blk[2 + j] >> 4]
        return out
    if tid == 12:  # Q4_K
        d, mn = fp16(blk, 0), fp16(blk, 2)
        sc, q, out, is_ = blk[4:16], 16, [], 0
        for j in range(0, 256, 64):
            s1, m1 = scale_min_k4(is_, sc)
            s2, m2 = scale_min_k4(is_ + 1, sc)
            d1, m1v, d2, m2v = d * s1, mn * m1, d * s2, mn * m2
            for l in range(32):
                out.append(d1 * (blk[q + l] & 0xF) - m1v)
            for l in range(32):
                out.append(d2 * (blk[q + l] >> 4) - m2v)
            q += 32
            is_ += 2
        return out
    if tid == 13:  # Q5_K
        d, mn = fp16(blk, 0), fp16(blk, 2)
        sc, qh, ql, out, is_, u1, u2 = blk[4:16], 16, 48, [], 0, 1, 2
        for j in range(0, 256, 64):
            s1, m1 = scale_min_k4(is_, sc)
            s2, m2 = scale_min_k4(is_ + 1, sc)
            d1, m1v, d2, m2v = d * s1, mn * m1, d * s2, mn * m2
            for l in range(32):
                out.append(d1 * ((blk[ql + l] & 0xF) + ((blk[qh + l] & u1) and 16 or 0)) - m1v)
            for l in range(32):
                out.append(d2 * ((blk[ql + l] >> 4) + ((blk[qh + l] & u2) and 16 or 0)) - m2v)
            ql += 32
            is_ += 2
            u1 <<= 2
            u2 <<= 2
        return out
    if tid == 14:  # Q6_K
        d = fp16(blk, 208)
        out = [0.0] * 256
        for bi in range(2):
            base = bi * 128
            qlb, qhb, scb = bi * 64, 128 + bi * 32, 192 + bi * 8
            for l in range(32):
                is_ = l // 16
                q1 = ((blk[qlb + l] & 0xF) | (((blk[qhb + l] >> 0) & 3) << 4)) - 32
                q2 = ((blk[qlb + l + 32] & 0xF) | (((blk[qhb + l] >> 2) & 3) << 4)) - 32
                q3 = ((blk[qlb + l] >> 4) | (((blk[qhb + l] >> 4) & 3) << 4)) - 32
                q4 = ((blk[qlb + l + 32] >> 4) | (((blk[qhb + l] >> 6) & 3) << 4)) - 32
                out[base + l] = d * struct.unpack("<b", bytes([blk[scb + is_ + 0]]))[0] * q1
                out[base + l + 32] = d * struct.unpack("<b", bytes([blk[scb + is_ + 2]]))[0] * q2
                out[base + l + 64] = d * struct.unpack("<b", bytes([blk[scb + is_ + 4]]))[0] * q3
                out[base + l + 96] = d * struct.unpack("<b", bytes([blk[scb + is_ + 6]]))[0] * q4
        return out
    if tid == 10:  # Q2_K
        d, mn = fp16(blk, 80), fp16(blk, 82)
        sc, q, out = blk[:16], 16, [0.0] * 256
        for g in range(16):
            dl, ml = d * (sc[g] & 0xF), mn * (sc[g] >> 4)
            for e in range(16):
                j = g * 16 + e
                bb, s, l = j // 128, (j % 128) // 32, j % 32
                v = (blk[q + bb * 32 + l] >> (s * 2)) & 3
                out[j] = dl * v - ml
        return out
    if tid == 11:  # Q3_K
        d = fp16(blk, 108)
        hm, q, sc, out = blk[:32], 32, 96, [0.0] * 256
        for j in range(256):
            gi = j // 16
            lo = (sc[gi % 8] >> ((gi // 8) * 4)) & 0xF
            hi = (sc[8 + gi % 4] >> ((gi // 4) * 2)) & 3
            dl = d * (lo | (hi << 4)) - d * 32.0
            bb, s, l = j // 128, (j % 128) // 32, j % 32
            ql = (blk[q + bb * 32 + l] >> (s * 2)) & 3
            m, l2 = j // 32, j % 32
            qh = ((hm[l2] >> m) & 1) ^ 1
            out[j] = dl * (ql - (qh << 2))
        return out
    if tid == 23:  # IQ4_XS
        d = fp16(blk, 0)
        sh = struct.unpack("<H", blk[2:4])[0]
        sl, q, out = blk[4:8], 8, [0.0] * 256
        scl = []
        for i in range(8):
            lo = (sl[i // 2] >> ((i % 2) * 4)) & 0xF
            hi = (sh >> (2 * i)) & 3
            scl.append((lo | (hi << 4)) - 32)
        for g in range(8):
            dl = d * scl[g]
            for e in range(32):
                n2, l = e // 16, e % 16
                nib = (blk[q + g * 16 + l] >> (n2 * 4)) & 0xF
                out[g * 32 + e] = dl * KIQ4NL[nib]
        return out
    if tid == 21:  # IQ3_S (faithful port of deq_iq3_s)
        grid = load_iq3s_grid()
        d = fp16(blk, 0)
        qs0, qh0, sg0, sc = 2, 66, 74, 106
        out = [0.0] * 256
        for ib32 in range(0, 8, 2):
            db1 = d * (1 + 2 * (blk[sc + ib32 // 2] & 0xF))
            db2 = d * (1 + 2 * (blk[sc + ib32 // 2] >> 4))
            qs = qs0 + ib32 * 8
            qh = qh0 + ib32
            sgn = sg0 + ib32 * 4
            for half, db in ((0, db1), (1, db2)):
                for l in range(4):
                    g1 = grid[blk[qs + 2 * l] | ((blk[qh] << (8 - 2 * l)) & 256)]
                    g2 = grid[blk[qs + 2 * l + 1] | ((blk[qh] << (7 - 2 * l)) & 256)]
                    base = ib32 * 32 + half * 32 + l * 8
                    for j in range(4):
                        s1 = -1.0 if (blk[sgn + l] & KQ2XS[j]) else 1.0
                        s2 = -1.0 if (blk[sgn + l] & KQ2XS[j + 4]) else 1.0
                        out[base + j] = db * ((g1 >> (8 * j)) & 0xFF) * s1
                        out[base + j + 4] = db * ((g2 >> (8 * j)) & 0xFF) * s2
                qs += 8
                sgn += 4
                qh += 1
        return out
    return None


def ranges(nums):
    out = []
    for n in sorted(nums):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def main(path, layer, max_blocks):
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

        targets = [t for t in tensors if t[0].startswith("blk.%d." % layer) or t[0] in ("output.weight", "output_norm.weight")]
        if not targets:
            sys.exit("no tensor di layer %d (check prefix)" % layer)

        print("== probe dei layer %d (%d tensor) ==" % (layer, len(targets)))
        for name, dims, tid, off in targets:
            tname, blk, bsize = TYPES.get(tid, ("tipo%d" % tid, None, None))
            n = 1
            for d in dims:
                n *= d
            if blk is None:
                print("%-30s %s  n=%d  (dequant not implemented)" % (name, tname, n))
                continue
            nb = n // blk
            # sample blocks: cap total dequant work
            cap = max(1, max_blocks)
            stride = max(1, nb // cap)
            sample = list(range(0, nb, stride))[:cap]
            f.seek(data0 + off)
            vals = []
            for bi in sample:
                f.seek(data0 + off + bi * bsize)
                raw = f.read(bsize)
                if len(raw) < bsize:
                    break
                got = dq(tid, raw)
                if got is None:
                    break
                vals.extend(got)
            if not vals:
                print("%-30s %s  n=%d  (no sample)" % (name, tname, n))
                continue
            nz = sum(1 for v in vals if v != 0.0)
            mn, mx = min(vals), max(vals)
            absmax = max(abs(v) for v in vals)
            mean = sum(vals) / len(vals)
            frac_zero = 100.0 * (len(vals) - nz) / len(vals)
            flag = "ZERO!" if absmax == 0.0 else ("SUSPECT" if frac_zero > 50 else "ok")
            samp = " ".join("%.4g" % v for v in vals[:6])
            print("%-30s %s  n=%d  sampled=%d  min=%.4g max=%.4g mean=%.4g absmax=%.4g zero%%=%.1f  %s  samp=[%s]"
                  % (name, tname, n, len(vals), mn, mx, mean, absmax, frac_zero, flag, samp))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    path = args[0]
    layer = int(args[1]) if len(args) > 1 and not args[1].startswith("--") else 32
    max_blocks = 4096
    for a in args:
        if a.startswith("--max-blocks"):
            max_blocks = int(a.split("=")[1]) if "=" in a else int(args[args.index(a) + 1])
    main(path, layer, max_blocks)
