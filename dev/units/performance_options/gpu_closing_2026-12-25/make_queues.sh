#!/bin/bash
# The queues of the session.
cd "$(dirname "$0")"; rm -f queue_*
o=results/v4.jsonl
old() { echo "cd old && PYTHONPATH=/root/work/T3Toolbox_0d5ff1e6e python v4_ledger.py --ladder $1 --layout $2 --chunk 0 --out ../results/v4_old.jsonl"; }
for l in medium small large; do for y in ragged uniform; do for c in 1 0; do
  echo "python v4_ledger.py --ladder $l --layout $y --compiled $c --out $o"; done; done; done > queue_m3
for y in ragged uniform; do for c in 1 0; do echo "python v4_names.py --layout $y --compiled $c > results/names_${y}_$c.txt 2>&1"; done; done >> queue_m3
for l in small medium; do for y in ragged uniform; do old $l $y; done; done >> queue_m3      # yesterday's library, on today's machine
for s in medium large; do for c in apply_fg jets_fg probe_munu probe_z apply_gn jets_gn; do for y in ragged uniform; do
  for W in $([ $s = medium ] && echo 300000 1000000 || echo 100000 300000); do for k in 1 0; do
  echo "python m2_peak.py --case $c --size $s --layout $y --W $W --compiled $k"; done; done; done; done; done > queue_m2
for b in 16e9 60e9; do for k in apply jets; do for y in ragged uniform; do
  p="python measured_plan_gpu.py --kind $k --layout $y --budget $b --out results/m1.jsonl --step"; echo "$p search && $p within && $p measured"; done; done; done > queue_m1
for k in apply jets; do echo "timeout 1200 python measured_plan_gpu.py --kind $k --layout ragged --size medium --budget 16e9 --out results/m1.jsonl --pairs 1 --step search"; done >> queue_m1
v1() { a="--size $1 --kind $2 --hessian $3 --layout $4 --budget $5 --fraction $6 --out results/v1.jsonl $7"; echo "python v1_plan_within.py plan $a && python v1_plan_within.py run $a"; }
for bf in "16e9 0.7" "16e9 0.45" "4e9 0.45" "60e9 0.45"; do for c in "large jets gauss_newton ragged" "large jets exact ragged" "medium jets gauss_newton ragged" "medium jets exact ragged" "large jets exact uniform"; do
  v1 $c $bf; case "$bf" in 16e9*) v1 $c $bf "--multiple 65536";; esac; done; done > queue_m4
for bf in "16e9 0.7" "16e9 0.45" "4e9 0.45" "60e9 0.45"; do v1 large apply gauss_newton uniform $bf; done >> queue_m4
v1 large apply gauss_newton ragged 16e9 0.45 >> queue_m4; v1 medium apply exact ragged 4e9 0.45 >> queue_m4
for d in 32 64; do for k in jets apply; do for c in 1 0; do echo "python m5_many_modes.py --kind $k --d $d --compiled $c"; done; done; done > queue_m5
wc -l queue_*
