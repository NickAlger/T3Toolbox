#!/bin/bash
# The flat-spectrum problem at a smaller size with many more samples:  bash pod_small.sh GPU LAYOUT W TAG NOISE
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=$1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/root/work/T3Toolbox
/root/work/venv/bin/python layers_check.py --d 8 --N 32 --true 6 --ladder 2,4,6 --W $3 --Wval 20000 --jit 1 --unit 1 --noise $5 \
    --max_newton 200 --layout $2 --tag $4 --out runs3.jsonl 2>&1 | grep -v "Warning\|warn" >> log3_$4_$2.txt
touch done3_$4_$2
