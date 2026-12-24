#!/bin/bash
# One queue of runs on one GPU:  bash pod_queue.sh GPU LAYOUT TAG...   Each tag names a run below; a marker file says the queue is done.
cd "$(dirname "$0")"
gpu=$1; layout=$2; shift 2
export CUDA_VISIBLE_DEVICES=$gpu JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/root/work/T3Toolbox
big="--d 8 --N 128 --true 16 --W 200000 --Wval 50000 --jit 1"
for tag in "$@"; do
    case $tag in
        A15) opts="--ladder 4,8,12,16 --noise 1e-3 --max_newton 15" ;;
        A60) opts="--ladder 4,8,12,16 --noise 1e-3 --max_newton 60" ;;
        C)   opts="--ladder 4,8,12,16 --noise 0 --max_newton 100 --gtol 1e-12" ;;
        D60) opts="--ladder 4,8,12,16 --noise 1e-3 --decay 2 --max_newton 60" ;;
        D0)  opts="--ladder 4,8,12,16 --noise 0 --decay 2 --max_newton 100 --gtol 1e-12" ;;
        E1)  opts="--ladder 4,8,12,16 --noise 1e-3 --max_newton 60 --data_seed 1" ;;
        E2)  opts="--ladder 4,8,12,16 --noise 1e-3 --max_newton 60 --data_seed 2" ;;
        A15u) opts="--unit 1 --ladder 4,8,12,16 --noise 1e-3 --max_newton 15" ;;
        A60u) opts="--unit 1 --ladder 4,8,12,16 --noise 1e-3 --max_newton 60" ;;
        Cu)   opts="--unit 1 --ladder 4,8,12,16 --noise 0 --max_newton 100 --gtol 1e-12" ;;
        D60u) opts="--unit 1 --ladder 4,8,12,16 --noise 1e-3 --decay 2 --max_newton 60" ;;
        Fu)   opts="--unit 1 --ladder 16 --noise 1e-3 --max_newton 6 --start random" ;;
        F)   opts="--ladder 16 --noise 1e-3 --max_newton 6 --start random" ;;
    esac
    echo "== $tag $layout" >> log2_$gpu.txt
    /root/work/venv/bin/python layers_check.py $big $opts --layout $layout --tag $tag --out runs2_$gpu.jsonl 2>&1 | grep -v "Warning\|warn" >> log2_$gpu.txt
done
touch done2_$gpu
