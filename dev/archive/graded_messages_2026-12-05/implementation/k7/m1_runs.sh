#!/usr/bin/env bash
# K7 revision 1 (m1): the reviewer's failing nodes under layer 1 with the constructors and operations the design's
# rule leaves out (m1_variant.py), on the four files they live in; then the same files under the design's plugin only.
#   m1_runs.sh PROTOTREE OUT
set -u
P=$1; OUT=$2; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; touch "$OUT/m1.tsv"
FILES="tests/backend/test_uniform_fitting.py tests/test_uniform_manifold.py tests/test_uniform_frame_variations_format.py tests/backend/test_geometry.py"
cd "$P"
for v in ${M1_VARIANTS:-design constructors operations}; do
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    extra=""; [ $v != design ] && extra="-p m1_variant"
    K7_M1=$v PYTHONPATH="$P:$HERE" timeout 3000 "$PY" -B -m pytest -q -p no:cacheprovider --tb=line -rf $extra $FILES \
        > "$OUT/m1_$v.txt" 2>&1
    printf '%s\t%s\t%s\n' "$v" "$(grep -c '^FAILED\|^SUBFAILED' "$OUT/m1_$v.txt")" "$(tail -1 "$OUT/m1_$v.txt")" >> "$OUT/m1.tsv"
done
echo DONE >> "$OUT/m1.tsv"
