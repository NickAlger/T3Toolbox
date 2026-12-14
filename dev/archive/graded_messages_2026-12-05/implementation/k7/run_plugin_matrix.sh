#!/usr/bin/env bash
# K7 revision 1: run test files one at a time, single process, on a tree from install_proto.sh (the plugin installed
# from conftest.py), with T3TOOLBOX_HOSTILE_PADDING=MODE (on | finite | off); extra pytest args in K7_PYTEST_ARGS.
#   run_plugin_matrix.sh TREE OUTDIR MODE [FILE ...]   (no FILE: every tests/**/test_*.py but test_dispatch.py)
# Each file: OUTDIR/<file>.xml (junit), OUTDIR/<file>.txt; OUTDIR/times.tsv. Waits while MemAvailable < 4000 MB.
set -u
TREE=$1; OUT=$2; MODE=$3; shift 3
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; cd "$TREE"
if [ $# -eq 0 ]; then set -- $(ls tests/test_*.py tests/backend/test_*.py | grep -v 'tests/test_dispatch.py'); fi
for f in "$@"; do
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    name=$(echo "$f" | tr '/:' '__'); t0=$(date +%s)
    T3TOOLBOX_HOSTILE_PADDING=$MODE PYTHONPATH="$TREE" timeout 3000 "$PY" -B -m pytest -q -p no:cacheprovider \
        --tb=short -rfE ${K7_PYTEST_ARGS:-} --junitxml="$OUT/$name.xml" "$f" > "$OUT/$name.txt" 2>&1
    rc=$?; printf '%s\t%s\t%s\n' "$f" "$(( $(date +%s) - t0 ))" "$rc" >> "$OUT/times.tsv"
done
echo DONE >> "$OUT/times.tsv"
