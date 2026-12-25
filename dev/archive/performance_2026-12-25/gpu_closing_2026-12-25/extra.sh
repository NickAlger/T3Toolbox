#!/bin/bash
# After the chain: the M4 cases that went over the budget, on the library and on the scratch copy without the cycle (lib_fixed.sh); and a longer fit on both.
cd /root/work/gpu_closing; echo $$ > pid_extra
until [ -e done_chain ]; do sleep 3; done
j="python v1_plan_within.py run --size large --kind jets --hessian exact --times 0"
for f in "--layout ragged --budget 16e9 --fraction 0.45" "--layout ragged --budget 16e9 --fraction 0.45 --multiple 65536" "--layout uniform --budget 16e9 --fraction 0.45 --multiple 65536" "--layout ragged --budget 60e9 --fraction 0.45" "--layout uniform --budget 60e9 --fraction 0.45"; do
  echo "cp -n results/v1.jsonl results/v1_fixed.jsonl; PYTHONPATH=/root/work/lib_fixed $j $f --out results/v1_fixed.jsonl"; done > queue_extra
for L in T3Toolbox lib_fixed; do for h in exact gauss_newton; do echo "echo $L $h; PYTHONPATH=/root/work/$L python m4_trace.py --hessian $h --W 65536 --B 8192 --max_newton 12"; done; done >> queue_extra
rm -f results/v1_fixed.jsonl; cp results/v1.jsonl results/v1_fixed.jsonl
for g in 0 1 2 3; do bash worker.sh $g queue_extra & done; wait; touch done_extra
