#!/usr/bin/env bash
# K7 design: does a default fixture kill a mutant that removes one input's selection, with the dedicated junk tests
# deselected?   mutants.sh BASETREE OUTDIR [MUTANT ...]   (each mutant on a fresh copy; modes off, door, build)
set -u
BASE=$1; OUT=$2; shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"
FILES="tests/test_frontend_sampling.py tests/test_sampling_typed.py tests/test_transposes_typed.py
tests/test_least_squares_oracle.py tests/test_oracle_data_space.py tests/backend/test_uniform_fitting.py
tests/test_packed_frontend.py tests/test_data_preparation.py tests/test_engine_data_space.py"
DESELECT='not garbage and not junk and not dirty and not hostile and not corrupt and not Junk and not Garbage and not KpAtTTSlack and not Cast and not inf_ and not nan'
MUTANTS=${*:-"none y w full_weight D L U R V H D_dot L_dot held exit oracle unscale"}
for m in $MUTANTS; do
    T="$OUT/tree_$m"; rm -rf "$T"; cp -r "$BASE" "$T"
    "$PY" -B "$HERE/mutate.py" "$T" "$m" || { echo "$m: mutation not applied" >> "$OUT/summary.tsv"; continue; }
    for mode in off door build; do
        while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
        cd "$T"
        K7_MODE=$mode K7_JUNK=hostile K7_OUT="$OUT/json" PYTHONPATH="$T:$HERE" timeout 1800 "$PY" -B -m pytest -q \
            -p no:cacheprovider -p k7_shim -k "$DESELECT" $FILES > "$OUT/${m}_${mode}.txt" 2>&1
        line=$(tail -1 "$OUT/${m}_${mode}.txt")
        printf '%s\t%s\t%s\n' "$m" "$mode" "$line" >> "$OUT/summary.tsv"
        cd - > /dev/null
    done
    rm -rf "$T"
done
echo DONE >> "$OUT/summary.tsv"
