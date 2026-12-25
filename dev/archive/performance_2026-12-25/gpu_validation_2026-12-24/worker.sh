#!/bin/bash
# One worker on one GPU:  bash worker.sh GPU QUEUE_FILE   takes lines (commands) off the queue, first come first served, until it is empty.
cd /root/work/gpu_validation
export CUDA_VISIBLE_DEVICES=$1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=/root/work/T3Toolbox
q=$2; name=$(basename $q)_$1
rm -f done_$name; echo $$ > pid_$name
while [ ! -e stop ]; do
    line=$(flock $q.lock bash -c "head -1 $q; sed -i 1d $q")
    [ -z "$line" ] && break
    echo "== $(date +%T) $line" >> log_$name.txt
    timeout 1500 bash -c "${line//python/\/root\/work\/venv\/bin\/python}" >> log_$name.txt 2>&1 || echo "FAILED $line" >> log_$name.txt
done
touch done_$name
