#!/usr/bin/env bash
# K7 part ABC: the floor (tttt: Python 3.9, numpy 1.22, jax 0.4.30) on the working tree, serially, single process: the
# two new modules, the helpers' users, tests/test_dispatch.py last (whole). Waits for 4 GB free before each file.
#   partABC_floor.sh OUT
set -u
OUT=$1; PY=/home/nick/miniconda3/envs/tttt/bin/python; cd /home/nick/repos/T3Toolbox
mkdir -p "$OUT"; : > "$OUT/times.tsv"
FILES="tests/test_junk_coverage.py tests/test_sampling_uniform.py tests/test_contractions_sharding.py
tests/test_fitting.py tests/test_optimizers_frontend.py tests/test_manifold.py tests/test_tucker_tensor_train.py
tests/test_uniform_probing.py tests/backend/test_padded_start.py tests/backend/test_zero_reference.py
tests/backend/test_curvature.py tests/backend/test_uniform_fitting.py tests/backend/test_optimizer_display.py
tests/backend/test_optimizers.py tests/backend/test_uniform_curvature.py tests/test_oracle_sweep.py
tests/test_dispatch.py"
for f in $FILES; do
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    name=$(echo "$f" | tr '/' '_'); t0=$(date +%s)
    PYTHONPATH="$PWD" timeout 5400 "$PY" -B -m pytest -q -p no:cacheprovider --tb=short -rfEs "$f" > "$OUT/$name.txt" 2>&1
    printf '%s\t%s\t%s\n' "$f" "$(( $(date +%s) - t0 ))" "$(tail -1 "$OUT/$name.txt")" >> "$OUT/times.tsv"
done
echo DONE >> "$OUT/times.tsv"
