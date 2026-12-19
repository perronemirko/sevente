#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""Genera blocchi casuali per ogni tipo e il risultato atteso calcolato da gguf-py (oracolo INDIPENDENTE dal C++).
Uso: gen_dequant_ref.py <cartella>      (pip install gguf numpy)"""
import os, sys
import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf.quants import dequantize

# tipo -> (enum, elementi/blocco, byte/blocco, offset dei campi half da rendere finiti)
TYPES = {"Q8_0": (Q.Q8_0, 32, 34, [0]), "Q4_K": (Q.Q4_K, 256, 144, [0, 2]), "Q5_K": (Q.Q5_K, 256, 176, [0, 2]),
         "Q6_K": (Q.Q6_K, 256, 210, [208]), "IQ4_NL": (Q.IQ4_NL, 32, 18, [0]),
         "Q2_K": (Q.Q2_K, 256, 84, [80, 82]), "Q3_K": (Q.Q3_K, 256, 110, [108]), "IQ4_XS": (Q.IQ4_XS, 256, 136, [0]),
         "Q4_0": (Q.Q4_0, 32, 18, [0]), "Q4_1": (Q.Q4_1, 32, 20, [0, 2]),
         "Q5_0": (Q.Q5_0, 32, 22, [0]), "Q5_1": (Q.Q5_1, 32, 24, [0, 2]),
         "Q8_1": (Q.Q8_1, 32, 36, [0]),  # gguf-py no dequantize: ref = d * qs (se generari qui)
         "F16": (Q.F16, 1, 2, []), "BF16": (Q.BF16, 1, 2, [])}
NB = 64  # blocchi per tipo (le righe F16/BF16 hanno NB*32 elementi)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1234)
for name, (qt, be, bb, halfs) in TYPES.items():
    nb = NB if be > 1 else NB * 32
    raw = rng.integers(0, 256, size=(nb, bb), dtype=np.uint8)
    for off in halfs:
        raw[:, off:off + 2] = rng.normal(0, 0.05, size=(nb, 1)).astype(np.float16).view(np.uint8)
    if name == "F16":
        raw = rng.normal(0, 1, size=(nb, 1)).astype(np.float16).view(np.uint8).reshape(nb, 2)
    if name == "BF16":
        raw = (rng.normal(0, 1, size=(nb,)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(nb, 2)
    if name == "Q8_1":  # gguf-py no implementa: ref = d * qs (d = half at 0)
        d = np.frombuffer(raw[:, 0:2].tobytes(), dtype=np.float16).astype(np.float32)
        qs = raw[:, 4:36].astype(np.int8).astype(np.float32)
        exp = (d[:, None] * qs).reshape(-1).astype(np.float32)
    else:
        exp = dequantize(raw, qt).astype(np.float32).reshape(-1)
    assert exp.size == nb * be, (name, exp.size)
    raw.tofile(os.path.join(out, name + ".bin"))
    exp.tofile(os.path.join(out, name + ".f32"))
    print(name, "blocchi:", nb, "elementi:", exp.size)
