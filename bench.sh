#!/bin/sh
# Uso:  sh bench.sh LABEL [BINARIO]      es.  sh bench.sh baseline | sh bench.sh vload
# Esegue: (1) velocita' senza ncu, default e Q4_NL_THRESH=1
#         (2) ncu su k_matvec / k_moe_* nel decode (serve sudo per i contatori GPU)
# Output in /tmp/bench_LABEL_*.txt e /tmp/bench_LABEL_ncu.csv
L=${1:?label}
BIN=${2:-./build_cuda/run_cpu_cuda}
M=models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
A="$M --prompt 'The capital of France is' --n 32 --gpu-full"
export Q4_VRAM_MARGIN_MB=150

echo "== velocita' default =="
eval $BIN $A 2>&1 | tee /tmp/bench_${L}_default.txt | grep -E "throughput|generati"
echo "== velocita' Q4_NL_THRESH=1 (proiezione finale a 16 lane) =="
Q4_NL_THRESH=1 eval $BIN $A 2>&1 | tee /tmp/bench_${L}_thresh1.txt | grep -E "throughput|generati"

echo "== ncu (decode, salta il prefill; senza flush cache ne' blocco clock) =="
sudo -E env "PATH=$PATH" ncu --csv --log-file /tmp/bench_${L}_ncu.csv \
  --kernel-name regex:"k_matvec|k_moe_gate_up|k_moe_down" \
  --launch-skip 1000 --launch-count 120 --cache-control none --clock-control none \
  --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  $BIN $M --prompt "The capital of France is" --n 8 --gpu-full >/dev/null 2>&1
echo "scritto /tmp/bench_${L}_ncu.csv"

# riepilogo per kernel e dimensione di griglia: lanci, tempo totale (us), DRAM % pesata sul tempo, conflitti, wavefront
python3 - "$L" <<'EOF'
import csv, sys, collections
L = sys.argv[1]
rows = list(csv.reader(open(f"/tmp/bench_{L}_ncu.csv")))
hdr = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
h = rows[hdr]
ix = {n: h.index(n) for n in ("ID", "Kernel Name", "Grid Size", "Metric Name", "Metric Unit", "Metric Value")}
to_us = {"nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3, "second": 1e6}

def num(v, unit):
    v = v.strip()
    # ncu puo' scrivere i decimali con la virgola (locale): per le percentuali la virgola e' decimale
    v = v.replace(",", ".") if unit.strip() == "%" else v.replace(",", "")
    return float(v)

launch = {}
for r in rows[hdr + 1:]:
    if len(r) <= max(ix.values()):
        continue
    try:
        x = num(r[ix["Metric Value"]], r[ix["Metric Unit"]])
    except ValueError:
        continue
    d = launch.setdefault(r[ix["ID"]], {"k": r[ix["Kernel Name"]].split("(")[0], "g": r[ix["Grid Size"]], "m": {}})
    unit = r[ix["Metric Unit"]]
    d["m"][r[ix["Metric Name"]]] = x * to_us.get(unit, 1.0)

grp = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
for d in launch.values():
    m = d["m"]
    t = m.get("gpu__time_duration.sum", 0.0)
    g = grp[(d["k"], d["g"])]
    g[0] += 1
    g[1] += t
    g[2] += t * m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0)
    g[3] += m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", 0.0)
    g[4] += m.get("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", 0.0)
tot = sum(g[1] for g in grp.values()) or 1.0
print(f"{'kernel':14s} {'griglia':18s} {'lanci':>5s} {'tempo us':>9s} {'%tot':>5s} {'DRAM%':>6s} {'conflitti':>10s} {'wavefront':>10s}")
for (k, gs), g in sorted(grp.items(), key=lambda kv: -kv[1][1])[:14]:
    dram = g[2] / g[1] if g[1] else 0.0
    print(f"{k:14s} {gs:18s} {g[0]:5d} {g[1]:9.0f} {100 * g[1] / tot:5.1f} {dram:6.1f} {g[3]:10.0f} {g[4]:10.0f}")
EOF