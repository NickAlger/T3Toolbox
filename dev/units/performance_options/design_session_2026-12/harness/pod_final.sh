#!/bin/bash
# After pod_nomerge.sh: the combined list F7, more whole-fit ledgers, then jax on the CPU.
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
while pgrep -f "pod_nomerge" > /dev/null; do sleep 20; done
"$PYTHON" cases_followup3.py cases > logs/cases_followup3.txt
N=4
for ((k = 0; k < N; k++)); do
    awk -v n="$N" -v k="$k" 'NR % n == k' cases/F7_plain.jsonl > "results/queue_F7p_$k.jsonl"
    awk -v n="$N" -v k="$k" 'NR % n == k' cases/F7_nomerge.jsonl > "results/queue_F7n_$k.jsonl"
    ( "$PYTHON" run.py --cases "results/queue_F7p_$k.jsonl" --out "results/F7_plain_$k.jsonl" --device "gpu:$k" --timeout 900
      XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0 "$PYTHON" run.py --cases "results/queue_F7n_$k.jsonl" --out "results/F7_nomerge_$k.jsonl" --device "gpu:$k" --timeout 900 ) > "logs/F7_$k.log" 2>&1 &
done
wait
# whole fits: the medium ladder with the merger off, and in true float32
L="--d 8 --N 128 --true 16 --ladder 4,8,12,16 --W 200000"
for pad in level max; do
    XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0 PYTHONPATH=../proto_lib JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$PYTHON" fit_ledger.py $L --pad $pad --jit 1 --out results/ledger_nomerge.jsonl >> logs/ledger2.log 2>&1
    JAX_DEFAULT_MATMUL_PRECISION=highest PYTHONPATH=../proto_lib JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$PYTHON" fit_ledger.py $L --pad $pad --jit 1 --dtype float32 --out results/ledger_float32.jsonl >> logs/ledger2.log 2>&1
done
PYTHONPATH=../proto_lib JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$PYTHON" fit_ledger.py $L --pad level --jit 1 --layout ragged --out results/ledger_ragged.jsonl >> logs/ledger2.log 2>&1
PYTHONPATH=../proto_lib JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$PYTHON" fit_ledger.py $L --pad level --jit 0 --out results/ledger_nojit.jsonl >> logs/ledger2.log 2>&1
# jax on the CPU (nothing else running now)
grep '"r": 32' cases/E2_order.jsonl | grep '"n": 16' > results/queue_cpu.jsonl
cat cases/E1w_whole.jsonl >> results/queue_cpu.jsonl
"$PYTHON" run.py --cases results/queue_cpu.jsonl --out results/cpu.jsonl --device cpu --timeout 900 > logs/cpu.log 2>&1
echo "final phase done"
