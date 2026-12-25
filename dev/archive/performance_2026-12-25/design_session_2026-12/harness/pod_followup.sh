#!/bin/bash
# Follow-ups after the first pass: each GPU's list starts when that GPU's first-pass queue (and step lists) are done.
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" cases_followup.py cases > logs/cases_followup.txt
awk 'NR % 2 == 0' cases/F1_chunk_large.jsonl > results/queue_F1a.jsonl
awk 'NR % 2 == 1' cases/F1_chunk_large.jsonl > results/queue_F1b.jsonl
free_gpu() { while pgrep -f "queue_$1.jsonl" > /dev/null || { [ "$1" = 3 ] && pgrep -f "steps.py" > /dev/null; }; do sleep 15; done; }
( free_gpu 0
  "$PYTHON" run.py --cases cases/E6_memory.jsonl --out results/E6_memory.jsonl --device gpu:0 --timeout 900 --no-preallocate
  "$PYTHON" run.py --cases cases/F1n_n_chunks.jsonl --out results/F1n.jsonl --device gpu:0 --timeout 900
  "$PYTHON" run.py --cases cases/F2_order_large.jsonl --out results/F2.jsonl --device gpu:0 --timeout 900 ) > logs/follow_0.log 2>&1 &
( free_gpu 1; "$PYTHON" run.py --cases results/queue_F1a.jsonl --out results/F1a.jsonl --device gpu:1 --timeout 1200 ) > logs/follow_1.log 2>&1 &
( free_gpu 2; "$PYTHON" run.py --cases results/queue_F1b.jsonl --out results/F1b.jsonl --device gpu:2 --timeout 1200 ) > logs/follow_2.log 2>&1 &
wait
echo "follow-ups done"
