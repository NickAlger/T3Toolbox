#!/bin/bash
# Set up a rented GPU machine and run the harness's own test there. From anywhere:  bash pod_setup.sh
# The folder must hold bench/ and proto_lib/ side by side, as on the laptop. PYTHON=... picks the interpreter.
set -eo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"

"$PYTHON" -c 'import sys; print("python", sys.version); assert sys.version_info >= (3, 11), "jax 0.10.2 needs python 3.11"'
"$PYTHON" -m pip install --upgrade "jax[cuda12]==0.10.2" numpy opt_einsum
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

# jax must see every GPU: JAX_PLATFORMS=cuda makes a GPU that it cannot use an error
N=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "$PYTHON" -c "
import jax
print('jax', jax.__version__, 'sees', jax.devices())
assert len(jax.devices()) == $N, 'jax sees fewer GPUs than nvidia-smi'"

# The smoke list: the one-device cases dealt over the GPUs, then the sharded cases on all of them. Resumes if run again.
mkdir -p results/smoke_gpu
grep -v '"n_shards"' smoke.jsonl > results/smoke_gpu/one.jsonl
grep '"n_shards"' smoke.jsonl > results/smoke_gpu/sharded.jsonl
for ((k = 0; k < N; k++)); do
    awk -v n="$N" -v k="$k" 'NR % n == k' results/smoke_gpu/one.jsonl > "results/smoke_gpu/cases_$k.jsonl"
    "$PYTHON" run.py --cases "results/smoke_gpu/cases_$k.jsonl" --out "results/smoke_gpu/out_$k.jsonl" \
        --device "gpu:$k" --timeout 300 > "results/smoke_gpu/log_$k.txt" 2>&1 &
done
wait
"$PYTHON" run.py --cases results/smoke_gpu/sharded.jsonl --out results/smoke_gpu/out_sharded.jsonl \
    --device "gpu:$(seq -s, 0 $((N - 1)))" --timeout 300
cat results/smoke_gpu/out_*.jsonl > results/smoke_gpu.jsonl
"$PYTHON" check_smoke.py results/smoke_gpu.jsonl --cases smoke.jsonl
