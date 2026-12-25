#!/bin/bash
# Reruns with XLA's dot merger off (XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0), after everything else is done.
# Then the sharding phase with the default flags and with the merger off, and the whole-fit ledgers.
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
N=4
while pgrep -f "run.py" > /dev/null || pgrep -f "steps.py" > /dev/null || pgrep -f "pod_followup" > /dev/null; do sleep 20; done
"$PYTHON" - <<'PY'
import json
keep = []
for name in ('E2_order', 'E2_order_probe', 'E3_jets', 'E4_sites', 'E5_layout', 'F2_order_large', 'F3_jets_probe', 'F5_layout', 'E9_hold', 'E10_pad'):
    keep += [l for l in open('cases/%s.jsonl' % name)]
for l in open('cases/E1_chunk.jsonl'):                      # the chunk ladder of the main regimes
    c = json.loads(l)
    if c['d'] == 8 and c['N'] in (256, 512) and (c['r'], c['n']) in ((32, 16), (128, 16), (16, 128), (8, 16)) and c['order'] in ([2], []):
        keep.append(l)
open('results/queue_nomerge.jsonl', 'w').writelines(keep)
print(len(keep), 'cases with the merger off')
PY
export XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0
for ((k = 0; k < N; k++)); do
    awk -v n="$N" -v k="$k" 'NR % n == k' results/queue_nomerge.jsonl > "results/queue_nomerge_$k.jsonl"
    "$PYTHON" run.py --cases "results/queue_nomerge_$k.jsonl" --out "results/nomerge_$k.jsonl" --device "gpu:$k" --timeout 1500 > "logs/nomerge_$k.log" 2>&1 &
done
wait
"$PYTHON" run.py --cases cases/E8_shard.jsonl --out results/E8_shard_nomerge.jsonl --device gpu:0,1,2,3 --timeout 900 > logs/shard_nomerge.log 2>&1
unset XLA_FLAGS
"$PYTHON" run.py --cases cases/E8_shard.jsonl --out results/E8_shard.jsonl --device gpu:0,1,2,3 --timeout 900 > logs/shard.log 2>&1
PYTHON="$PYTHON" bash pod_battery.sh ledger > logs/ledger.log 2>&1
echo "nomerge, shard and ledger done"
