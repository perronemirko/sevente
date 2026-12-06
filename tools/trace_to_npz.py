#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
# Copyright (c) 2026 Mirko Perrone
# Full text + terms: see LICENSE (aatel.org mirko perrone)
# NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
#
"""Converte il trace di run_cpu (<pref>.ids.bin + <pref>.dec.bin) nel .npz di expert_policy_sim.py.
Uso: trace_to_npz.py <prefisso> <n_layer=40> <topk=8>   ->   <prefisso>.npz  (ids [T,L,K] uint8, is_decode [T] bool)"""
import sys
import numpy as np

pref = sys.argv[1]
L = int(sys.argv[2]) if len(sys.argv) > 2 else 40
K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
ids = np.fromfile(pref + ".ids.bin", dtype=np.uint8).reshape(-1, L, K)
dec = np.fromfile(pref + ".dec.bin", dtype=np.uint8).astype(bool)
assert len(ids) == len(dec), (ids.shape, dec.shape)
np.savez(pref + ".npz", ids=ids, is_decode=dec)
print(f"{pref}.npz: {len(ids)} token ({int(dec.sum())} decode) x {L} layer x top-{K}")
