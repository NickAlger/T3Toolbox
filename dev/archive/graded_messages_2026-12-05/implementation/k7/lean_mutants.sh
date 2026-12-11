#!/usr/bin/env bash
# K7 revision 1 (lean): each mutant (mutate.py's names, and two product masks) against
#   (A) the lean registry alone (tests/test_junk_coverage.py), on a tree with part L's library (LTREE), and
#   (S) today's default-tier suite, dedicated junk tests INCLUDED, test_dispatch.py excepted, on today's library (BASE),
#       run with -x (the first failing node is recorded; a survivor runs every file).
#   lean_mutants.sh BASE LTREE OUT [MUTANT ...]
set -u
BASE=$1; LTREE=$2; OUT=$3; shift 3
HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
MUTANTS=${*:-"none y w full_weight D U L R V H D_dot L_dot Vc held exit oracle unscale product product_D"}
mkdir -p "$OUT"; touch "$OUT/registry.tsv" "$OUT/suite.tsv"
FIRST="tests/test_sampling_uniform.py tests/test_sampling_typed.py tests/test_transposes_typed.py tests/test_oracle_data_space.py tests/test_data_preparation.py tests/test_engine_data_space.py tests/test_uniform_probing.py tests/test_packed_frontend.py tests/test_block_sums.py tests/test_least_squares_oracle.py tests/test_frontend_sampling.py"
mutate() {   # TREE NAME
    case $2 in
      none) ;;
      product|product_D) "$PY" - "$1" "$2" <<'PY'
import sys; p = sys.argv[1] + '/t3toolbox/backend/sampling_variables.py'; s = open(p).read()
o = "    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))\n"; assert s.count(o) == 1
new = ("    return x * total  # MUTANT\n" if sys.argv[2] == 'product' else
       "    if spec == _UNIFORM_MASKS['D']:  # MUTANT\n        return x * total\n" + o)
open(p, 'w').write(s.replace(o, new))
PY
      ;;
      *) "$PY" -B "$HERE/mutate.py" "$1" "$2";;
    esac
}
for m in $MUTANTS; do                                   # (A) the registry, fast
    T="$OUT/treeA"; rm -rf "${T:?}"; cp -r "$LTREE" "$T"; mutate "$T" "$m" || continue
    cd "$T"; PYTHONPATH="$T" timeout 900 "$PY" -B -m pytest -q -p no:cacheprovider tests/test_junk_coverage.py \
        > "$OUT/registry_$m.txt" 2>&1
    printf '%s\t%s\t%s\n' "$m" "$(grep -c '^FAILED\|^SUBFAILED' "$OUT/registry_$m.txt")" "$(tail -1 "$OUT/registry_$m.txt")" >> "$OUT/registry.tsv"
    cd - > /dev/null
done
rm -rf "${OUT:?}/treeA"
for m in $MUTANTS; do                                   # (S) today's suite, junk tests included, -x
    [ "$m" = none ] && continue                       # (the tree at HEAD is green: K6's gate)
    T="$OUT/treeS"; rm -rf "${T:?}"; cp -r "$BASE" "$T"; mutate "$T" "$m" || continue
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    cd "$T"; REST=$(ls tests/test_*.py tests/backend/test_*.py | grep -v 'tests/test_dispatch.py' | grep -v -F -x -f <(echo "$FIRST" | tr ' ' '\n'))
    t0=$(date +%s)
    PYTHONPATH="$T" timeout 5400 "$PY" -B -m pytest -x -q -p no:cacheprovider --tb=line $FIRST $REST > "$OUT/suite_$m.txt" 2>&1
    printf '%s\t%s\t%s\t%s\n' "$m" "$(( $(date +%s) - t0 ))" "$(grep -m1 '^FAILED\|^SUBFAILED' "$OUT/suite_$m.txt" | cut -c1-200)" "$(tail -1 "$OUT/suite_$m.txt")" >> "$OUT/suite.tsv"
    cd - > /dev/null
done
rm -rf "${OUT:?}/treeS"; echo DONE >> "$OUT/suite.tsv"
