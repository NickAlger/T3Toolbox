#!/usr/bin/env bash
# K7 revision 1 (design B, measurement 4): the files that use the shared helpers, on a tree with helpers_hostile.py
# applied (today's library otherwise), one file at a time, single process; each helper call logged with its test.
#   helpers_runs.sh TREE OUT
set -u
T=$1; OUT=$2; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; : > "$OUT/helper_calls.tsv"; : > "$OUT/times.tsv"
FILES="tests/test_sampling_uniform.py tests/test_contractions_sharding.py tests/test_fitting.py tests/test_optimizers_frontend.py
tests/test_manifold.py tests/test_tucker_tensor_train.py tests/test_uniform_probing.py tests/backend/test_padded_start.py
tests/backend/test_zero_reference.py tests/backend/test_curvature.py tests/backend/test_uniform_fitting.py
tests/backend/test_optimizer_display.py tests/backend/test_optimizers.py tests/backend/test_uniform_curvature.py"
cd "$T"
for f in $FILES; do
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    name=$(echo "$f" | tr '/' '_'); t0=$(date +%s)
    K7_HELPER_LOG="$OUT/helper_calls.tsv" PYTHONPATH="$T" timeout 3000 "$PY" -B -m pytest -q -p no:cacheprovider \
        --tb=line -rfE "$f" > "$OUT/$name.txt" 2>&1
    printf '%s\t%s\t%s\n' "$f" "$(( $(date +%s) - t0 ))" "$(tail -1 "$OUT/$name.txt")" >> "$OUT/times.tsv"
done
echo DONE >> "$OUT/times.tsv"
