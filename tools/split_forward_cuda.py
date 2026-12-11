#!/usr/bin/env python3
# AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1 - Copyright (c) 2026 Mirko Perrone - see LICENSE.
# Generator: split src/forward_cuda.cu into a multi-TU architecture under src/CUDA/.
# Pure line-slicing + signature->prototype transform; content stays verbatim.
import sys, re

SRC = "src/forward_cuda.cu"
OUTDIR = "src/CUDA"

with open(SRC) as f:
    L = f.read().split("\n")  # L[0] is line 1
def g(a, b):  # inclusive 1-based -> list of lines
    return L[a-1:b]

LICENSE = "\n".join(g(1, 5))

# ---- region boundaries (1-based, inclusive) ----
GK_START, GK_END = 24, 2069          # namespace gk { ... } // namespace gk
CONST_LINES = [26] + list(range(336, 346)) + list(range(391, 394)) + [1084, 1871]
CONST_SET = set(CONST_LINES)

IMPL_START, IMPL_END = 2124, 2926   # struct GpuForward::Impl { ... };
GDET_START, GDET_END = 2072, 2122  # namespace gdet {...} + using gdet::...

# GpuForward:: free-standing methods
THIN_A = (2928, 3497)               # ctor, dtor, reset, pos, rebalance, qsa_get_score, stats, step
PREFILL = (3498, 3947)              # section comment + prefill()
THIN_B = (3949, 3996)               # MTP wrappers + test_matvec

MOVE = {  # Impl methods moved out-of-line
 "dalloc_f","hostalloc_f","up","upvec","mv","mv_group","hc_mix","hc_combine",
 "deltanet","qsa_indexer","full_attn","moe","ple_block","body",
 "conv_elems","ssm_elems","state_base_floats","qsa_raw_live_floats",
 "qsa_pool_live_floats","state_floats","allocate_snapshot_","save_state_",
 "restore_state_","state_get_","state_put_","reset_states_","ple_gather","mtp_run",
}

# std headers the original forward_cuda.cu had at top (lines 11-17)
STD = ["#include <algorithm>", "#include <cmath>", "#include <cstring>",
       "#include <numeric>", "#include <stdexcept>", "#include <string>", "#include <vector>"]
# host-side includes needed by the orchestration/prefill/thin TUs
HOST_INC = ['#include "cuda_rt.h"', '#include "dequant.h"', '#include "ops.h"']
# minimal includes for the kernel TU (device code only)
KERN_INC = ['#include "cuda_rt.h"']
# impl.h needs cuda_rt.h (inline release/~Impl/run_graph) + <algorithm>
IMPL_INC = ['#include "cuda_rt.h"']

def strip_comment(line):
    # remove a trailing // comment (not inside a string; these lines have none)
    i = line.find("//")
    return line[:i] if i >= 0 else line

def is_member_def_start(i):  # i is 1-based line index inside Impl body
    s = L[i-1]
    if not s.startswith("    "):
        return False
    body = strip_comment(s[4:]).rstrip()
    if body.startswith(("struct ", "enum ")):
        return False
    if "(" not in body:
        return False
    if not body.endswith("{"):
        return False
    return True

def method_name(i):
    s = strip_comment(L[i-1][4:])
    m = re.match(r'.*?\b([A-Za-z_~][A-Za-z0-9_]*)\s*\(', s)
    return m.group(1) if m else None

def find_end(i):  # first line == "    }" after i
    j = i + 1
    while j <= IMPL_END:
        if L[j-1] == "    }":
            return j
        j += 1
    return -1

# ---- build impl header (prototypes) + orchestration (defs) ----
impl_header_lines = []
orch_defs = []
impl_header_lines.append("struct GpuForward::Impl {")
i = IMPL_START + 1
while i <= IMPL_END:
    if i == IMPL_END:
        break
    if is_member_def_start(i):
        nm = method_name(i)
        end = find_end(i)
        if nm in MOVE:
            sig = L[i-1]
            # prototype: drop trailing comment, replace trailing { with ;
            proto = strip_comment(sig).rstrip()
            assert proto.endswith("{")
            proto = proto[:-1].rstrip() + ";"
            impl_header_lines.append(proto)
            # out-of-line def: rettype GpuForward::Impl::name(params) ... {
            stripped = strip_comment(sig)[4:].rstrip()
            ppos = stripped.index("(")
            head = stripped[:ppos]
            rest = stripped[ppos:]  # starts with '('
            nm2 = re.match(r'.*?\b([A-Za-z_~][A-Za-z0-9_]*)$', head)
            name = nm2.group(1)
            rettype = head[:len(head)-len(name)].rstrip()
            # strip default args from the DEFINITION (keep them only in the header prototype)
            rest_def = re.sub(r'\s*=\s*[A-Za-z0-9_.\-]+(?=[,)])', '', rest)
            # drop the trailing '{' of the signature (we re-add a clean one)
            rest_def = re.sub(r'\s*\{\s*$','', rest_def)
            qual = rettype + (" " if rettype else "") + "GpuForward::Impl::" + name + rest_def + " {"
            orch_defs.append(qual)
            orch_defs.extend(g(i+1, end))  # body verbatim (starts after sig line)
            i = end + 1
            continue
        else:
            # keep inline verbatim
            impl_header_lines.extend(g(i, end))
            i = end + 1
            continue
    impl_header_lines.append(L[i-1])
    i += 1
impl_header_lines.append("};")

# ---- kernels.cu body (gk minus shared consts) ----
kern_body = [L[k-1] for k in range(GK_START, GK_END+1) if k not in CONST_SET]

# ---- kernels.h prototypes ----
protos = []
k = GK_START
while k <= GK_END:
    s = L[k-1]
    if s.startswith("__global__ void "):
        sig = [s]
        j = k
        while not strip_comment(L[j-1]).rstrip().endswith("{"):
            j += 1
            sig.append(L[j-1])
        # turn into declaration: last line's { -> ;
        last = strip_comment(sig[-1]).rstrip()
        assert last.endswith("{")
        sig[-1] = last[:-1].rstrip() + ";"
        protos.extend(sig)
        k = j + 1
        continue
    k += 1

const_block = [L[c-1] for c in CONST_LINES]

# ---- assemble files ----
def write(path, content):
    with open(path, "w") as f:
        f.write(content)
    print("WROTE", path, len(content.split(chr(10))), "lines")

# forward_cuda_kernels.h
kh = []
kh.append(LICENSE)
kh.append("// forward_cuda_kernels.h - declarations dei kernel di namespace gk + shared constants,")
kh.append("// so i host TU (orchestration/prefill/thin) can launch them (CUDA separate compilation).")
kh.append("#pragma once")
kh.append("#include <cstdint>")
kh.append("#include <cstddef>")
kh.append("namespace q4 {")
kh.append("namespace gk {")
kh.extend(const_block)
kh.append("")
kh.extend(protos)
kh.append("}  // namespace gk")
kh.append("}  // namespace q4")
write(OUTDIR + "/forward_cuda_kernels.h", "\n".join(kh) + "\n")

# forward_cuda_launch.h
lh = []
lh.append(LICENSE)
lh.append("// forward_cuda_launch.h - namespace gdet: host launch helpers (Dev, pick_nl, mv_block...).")
lh.append("#pragma once")
lh.append("#include <cstdint>")
lh.append("#include <cstdlib>")
lh.append("namespace q4 {")
lh.extend(g(GDET_START, GDET_END))
lh.append("}  // namespace q4")
write(OUTDIR + "/forward_cuda_launch.h", "\n".join(lh) + "\n")

# forward_cuda_impl.h
ih = []
ih.append(LICENSE)
ih.append("// forward_cuda_impl.h - struct GpuForward::Impl: data members + method prototypes.")
ih.append("// The heavy method bodies live in forward_cuda_orchestration.cu (out-of-line).")
ih.append("#pragma once")
ih.append('#include "forward_cuda.h"')
ih.extend(IMPL_INC)
ih.extend(STD)
ih.append('#include "forward_cuda_launch.h"')
ih.append('#include "forward_cuda_kernels.h"')
ih.append("namespace q4 {")
ih.extend(impl_header_lines)
ih.append("}  // namespace q4")
write(OUTDIR + "/forward_cuda_impl.h", "\n".join(ih) + "\n")

# forward_cuda_kernels.cu
kc = []
kc.append(LICENSE)
kc.append("// forward_cuda_kernels.cu - TU dei kernel GPU (namespace gk). Compiled by nvcc (CUDA) or g++ (-DQ4_CUDA_EMU).")
kc.extend(KERN_INC)
kc.extend(STD)
kc.append('#include "forward_cuda_kernels.h"')
kc.append("namespace q4 {")
kc.extend(kern_body)
kc.append("}  // namespace q4")
write(OUTDIR + "/forward_cuda_kernels.cu", "\n".join(kc) + "\n")

# forward_cuda_orchestration.cu
oc = []
oc.append(LICENSE)
oc.append("// forward_cuda_orchestration.cu - out-of-line dei Impl methods: allocation, upload, layer graph,")
oc.append("// state snapshot. Compiled by nvcc (CUDA) or g++ (-DQ4_CUDA_EMU).")
oc.append('#include "forward_cuda.h"')
oc.extend(HOST_INC)
oc.extend(STD)
oc.append('#include "forward_cuda_launch.h"')
oc.append('#include "forward_cuda_kernels.h"')
oc.append('#include "forward_cuda_impl.h"')
oc.append("namespace q4 {")
oc.extend(orch_defs)
oc.append("}  // namespace q4")
write(OUTDIR + "/forward_cuda_orchestration.cu", "\n".join(oc) + "\n")

# forward_cuda_prefill.cu
pf = []
pf.append(LICENSE)
pf.append("// forward_cuda_prefill.cu - batched prefill (port from Strata): pb_* scratch + GpuForward::prefill().")
pf.append('#include "forward_cuda.h"')
pf.extend(HOST_INC)
pf.extend(STD)
pf.append('#include "forward_cuda_launch.h"')
pf.append('#include "forward_cuda_kernels.h"')
pf.append('#include "forward_cuda_impl.h"')
pf.append("namespace q4 {")
pf.extend(g(*PREFILL))
pf.append("}  // namespace q4")
write(OUTDIR + "/forward_cuda_prefill.cu", "\n".join(pf) + "\n")

# forward_cuda.cu (thin)
th = []
th.append(LICENSE)
th.append("// forward_cuda.cu - thin TU: ctor, step, rebalance_experts, MTP wrappers, test_matvec.")
th.append("// Kernel i namespace gk e in forward_cuda_kernels.cu; Impl methods e in forward_cuda_orchestration.cu;")
th.append("// prefill e in forward_cuda_prefill.cu.")
th.append('#include "forward_cuda.h"')
th.extend(HOST_INC)
th.extend(STD)
th.append('#include "forward_cuda_launch.h"')
th.append('#include "forward_cuda_kernels.h"')
th.append('#include "forward_cuda_impl.h"')
th.append("namespace q4 {")
th.extend(g(*THIN_A))
th.extend(g(*THIN_B))
th.append("}  // namespace q4")
write(OUTDIR + "/forward_cuda.cu", "\n".join(th) + "\n")

print("DONE")
