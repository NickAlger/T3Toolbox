#!/bin/bash
# One worker on one GPU:  bash worker.sh GPU QUEUE_FILE   takes command lines off the queue, first come first served, until it is empty.
cd /root/work/gpu_closing
export CUDA_VISIBLE_DEVICES=$1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95 PYTHONPATH=${LIB:-/root/work/T3Toolbox}
q=$2; name=$(basename $q)_$1; limit=${LIMIT:-1500}
rm -f done_$name; echo $$ > pid_$name
while [ ! -e stop ]; do
    line=$(flock $q.lock bash -c "head -1 $q; sed -i 1d $q")
    [ -z "$line" ] && break
    echo "== $(date +%T) $line" >> results/logs/$name.txt
    timeout $limit bash -c "${line//python/\/root\/work\/venv\/bin\/python}" >> results/logs/$name.txt 2>&1 || echo "FAILED ($?) $line" >> results/logs/$name.txt
done
touch done_$name
