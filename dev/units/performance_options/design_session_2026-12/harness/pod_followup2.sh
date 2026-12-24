#!/bin/bash
# Second follow-ups: each GPU's list starts when nothing else of ours runs on that GPU.
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" cases_followup2.py cases > logs/cases_followup2.txt
awk 'NR % 2 == 0' cases/F5_layout.jsonl > results/queue_F5a.jsonl
awk 'NR % 2 == 1' cases/F5_layout.jsonl > results/queue_F5b.jsonl
busy() { if [ "$1" = 3 ]; then pgrep -f "queue_3.jsonl" > /dev/null || pgrep -f "steps.py" > /dev/null
          else pgrep -f "pod_followup.sh" > /dev/null || pgrep -f "queue_$1.jsonl" > /dev/null; fi; }
free_gpu() { while true; do                 # free at two looks 25 s apart: no gap between two of our lists is that long
                 if ! busy "$1"; then sleep 25; busy "$1" || return 0; fi; sleep 15; done; }
( free_gpu 0; "$PYTHON" run.py --cases cases/F6_sites_large.jsonl --out results/F6.jsonl --device gpu:0 --timeout 900 ) > logs/follow2_0.log 2>&1 &
( free_gpu 1; "$PYTHON" run.py --cases results/queue_F5a.jsonl --out results/F5a.jsonl --device gpu:1 --timeout 1500 ) > logs/follow2_1.log 2>&1 &
( free_gpu 2; "$PYTHON" run.py --cases results/queue_F5b.jsonl --out results/F5b.jsonl --device gpu:2 --timeout 1500 ) > logs/follow2_2.log 2>&1 &
( free_gpu 3; "$PYTHON" run.py --cases cases/F3_jets_probe.jsonl --out results/F3.jsonl --device gpu:3 --timeout 900 ) > logs/follow2_3.log 2>&1 &
wait
echo "second follow-ups done"
