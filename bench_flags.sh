#!/bin/sh
# Uso: sh bench_flags.sh "<ids a,b,c>" [N] [extra args di run_cpu_cuda, es. --gpu-full]
# Lancia baseline / FUSE / GRAPH / FUSE+GRAPH e salva l'output completo in /tmp/bench_*.txt
M=${Q4_MODEL:-models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
IDS=$1; N=${2:-32}; shift 2 2>/dev/null
for cfg in "0 0" "1 0" "0 1" "1 1"; do
  set -- $cfg
  f=/tmp/bench_fuse$1_graph$2_n$N.txt
  echo "=== Q4_FUSE=$1 Q4_GRAPH=$2 n=$N ==="
  Q4_FUSE=$1 Q4_GRAPH=$2 ./build_cuda/run_cpu_cuda "$M" --ids "$IDS" --n "$N" --ctx 2048 $EXTRA 2>&1 | tee "$f" | tail -n 6
done
echo; echo "Confronta gli id generati:"; md5sum /tmp/bench_fuse*_n$N.txt
