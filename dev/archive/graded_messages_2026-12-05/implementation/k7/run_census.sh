#!/usr/bin/env bash
# K7 design: the census (k7_census.py) over the test files, one at a time; as run_matrix.sh (MODE, JUNK unread).
#   run_matrix.sh TREE OUTDIR MODE JUNK [FILE ...]      (no FILE: every tests/**/test_*.py but test_dispatch.py)
# Each file: OUTDIR/<file>.xml (junit), OUTDIR/<file>.txt (the tail of the output), OUTDIR/times.tsv (seconds).
# Refuses to start a file while MemAvailable < 4000 MB (waits). Never runs test_dispatch.py whole.
set -u
TREE=$1; OUT=$2; MODE=$3; JUNK=$4; shift 4
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"
cd "$TREE"
if [ $# -eq 0 ]; then
    set -- $(ls tests/test_*.py tests/backend/test_*.py | grep -v 'tests/test_dispatch.py')
fi
for f in "$@"; do
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    name=$(echo "$f" | tr '/:' '__')
    t0=$(date +%s)
    K7_MODE=$MODE K7_JUNK=$JUNK K7_OUT="$OUT/json" PYTHONPATH="$TREE:$HERE" \
        timeout 3000 "$PY" -B -m pytest -q -p no:cacheprovider -p k7_census --tb=line -rfE \
        --junitxml="$OUT/$name.xml" "$f" > "$OUT/$name.txt" 2>&1
    rc=$?
    t1=$(date +%s)
    printf '%s\t%s\t%s\n' "$f" "$((t1 - t0))" "$rc" >> "$OUT/times.tsv"
done
echo DONE >> "$OUT/times.tsv"
