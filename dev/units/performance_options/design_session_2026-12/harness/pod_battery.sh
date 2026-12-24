#!/bin/bash
# The first pass of the battery on the GPU machine. Run from bench/ after pod_setup.sh has passed:
#     nohup bash pod_battery.sh PHASE > logs/PHASE.log 2>&1 &
# Every phase resumes where it stopped (the runner skips cases that have a result line).
#
#   gpu      the one-GPU engine cases, dealt over the GPUs, and the step lists on the last GPU's queue
#   memory   E6 with preallocation off (run alone on GPU 0, so that peaks mean something)
#   shard    E8 on all GPUs (nothing else may run)
#   cpu      the numpy step list and a few jax cases on the CPU (nothing else should run: timings want a quiet machine)
#   ledger   whole-fit compile ledgers on GPU 0
set -eo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
N=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
TIMEOUT="${TIMEOUT:-900}"
mkdir -p results logs cases
"$PYTHON" cases.py cases > logs/cases.txt

case "$1" in
gpu)
    # one queue of all one-GPU engine cases; heavier groups first so that a late stop loses the cheap ones
    cat cases/E2_order.jsonl cases/E2_order_probe.jsonl cases/E2_carrier.jsonl cases/E1_chunk.jsonl \
        cases/E1b_two.jsonl cases/E1b_two_reference.jsonl cases/E1_chunk_exact.jsonl cases/E1w_whole.jsonl \
        cases/E3_jets.jsonl cases/E4_sites.jsonl cases/E5_layout.jsonl cases/E7_precision.jsonl \
        cases/E7_precision_probe.jsonl cases/E7_float32_time.jsonl cases/E9_hold.jsonl cases/E10_pad.jsonl \
        > results/queue_all.jsonl
    for ((k = 0; k < N; k++)); do
        awk -v n="$N" -v k="$k" 'NR % n == k' results/queue_all.jsonl > "results/queue_$k.jsonl"
        (
            "$PYTHON" run.py --cases "results/queue_$k.jsonl" --out "results/gpu_$k.jsonl" --device "gpu:$k" --timeout "$TIMEOUT"
            if [ "$k" = "$((N - 1))" ]; then                       # then the step lists, in one process each
                for name in S_steps_jax_float64 S_steps_jax_float32; do
                    PYTHONPATH=../proto_lib JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=$k "$PYTHON" steps.py \
                        --cases "cases/$name.jsonl" --out "results/$name.jsonl"
                done
            fi
        ) > "logs/gpu_$k.log" 2>&1 &
    done
    wait ;;
memory)
    "$PYTHON" run.py --cases cases/E6_memory.jsonl --out results/E6_memory.jsonl --device gpu:0 --timeout "$TIMEOUT" --no-preallocate ;;
shard)
    "$PYTHON" run.py --cases cases/E8_shard.jsonl --out results/E8_shard.jsonl --device "gpu:$(seq -s, 0 $((N - 1)))" --timeout "$TIMEOUT" ;;
cpu)
    PYTHONPATH=../proto_lib JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= "$PYTHON" steps.py \
        --cases cases/S_steps_numpy.jsonl --out results/S_steps_numpy.jsonl
    grep '"r": 32' cases/E2_order.jsonl | grep '"n": 16' > results/queue_cpu.jsonl || true     # the base regime, every rule
    cat cases/E1w_whole.jsonl >> results/queue_cpu.jsonl
    "$PYTHON" run.py --cases results/queue_cpu.jsonl --out results/cpu.jsonl --device cpu --timeout "$TIMEOUT" ;;
ledger)
    for pad in level max; do
        for size in "--d 6 --N 64 --true 8 --ladder 2,4,6,8 --W 20000" "--d 8 --N 128 --true 16 --ladder 4,8,12,16 --W 200000"; do
            PYTHONPATH=../proto_lib JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$PYTHON" fit_ledger.py $size --pad $pad --jit 1 \
                --out results/ledger.jsonl
        done
    done ;;
*)
    echo "usage: bash pod_battery.sh gpu|memory|shard|cpu|ledger"; exit 1 ;;
esac
echo "phase $1 done"
