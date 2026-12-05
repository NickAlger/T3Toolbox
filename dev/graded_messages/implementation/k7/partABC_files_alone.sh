#!/usr/bin/env bash
# K7 part ABC: the files that use the four shared helpers, each alone, single process, on a tree; test_dispatch.py
# only by -k (the 21 tests of partABC_records/dispatch_k.txt, review r2's scan), never whole. Waits for 4 GB free
# before each file.
#   partABC_files_alone.sh TREE OUT
set -u
T=$1; OUT=$2; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; : > "$OUT/times.tsv"
FILES="tests/test_junk_coverage.py tests/test_sampling_uniform.py tests/test_contractions_sharding.py
tests/test_fitting.py tests/test_optimizers_frontend.py tests/test_manifold.py tests/test_tucker_tensor_train.py
tests/test_uniform_probing.py tests/backend/test_padded_start.py tests/backend/test_zero_reference.py
tests/backend/test_curvature.py tests/backend/test_uniform_fitting.py tests/backend/test_optimizer_display.py
tests/backend/test_optimizers.py tests/backend/test_uniform_curvature.py tests/test_oracle_sweep.py
tests/test_sampling_typed.py tests/test_dispatch.py"
cd "$T"
for f in $FILES; do
    [ -e "$f" ] || { printf '%s\t-\tabsent\n' "$f" >> "$OUT/times.tsv"; continue; }
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    name=$(echo "$f" | tr '/' '_'); t0=$(date +%s)
    K=(); [ "$f" = tests/test_dispatch.py ] && K=(-k "$(cat "$HERE/partABC_records/dispatch_k.txt")")
    PYTHONPATH="$T" timeout 3000 "$PY" -B -m pytest -q -p no:cacheprovider --tb=short -rfE "${K[@]}" "$f" \
        > "$OUT/$name.txt" 2>&1
    printf '%s\t%s\t%s\n' "$f" "$(( $(date +%s) - t0 ))" "$(tail -1 "$OUT/$name.txt")" >> "$OUT/times.tsv"
done
echo DONE >> "$OUT/times.tsv"
