#!/usr/bin/env bash
# K7 design review round 2 (reviewer 2): a sample of the door mutants, (R) against the registry alone on the
# part-D tree, (S) against the ONE suite file the design says kills it first, on today's library (junk tests on).
#   r2_mutants.sh BASE LIB OUT      (BASE, LIB: scratch trees with tests/test_junk_coverage.py copied in)
# Mutants: D (D's entry selection), exit, product_D (D masked by a product), oracle (the oracle's selection of y);
# registry-only controls: dirty_noop (the junk writer writes nothing), product_D_finite (core junk forced finite),
# (each test-side edit is asserted to apply: round 2 found the designer's product_D_finite sed matching only the
# withdrawn draft's line).
set -u
BASE=$1; LIB=$2; OUT=$3; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
K7=/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k7
mkdir -p "$OUT"; : > "$OUT/r2_mutants.tsv"
mut() {   # TREE NAME
  case $2 in
    product_D|product_D_finite) "$PY" - "$1" <<'PY'
import sys; p = sys.argv[1] + '/t3toolbox/backend/sampling_variables.py'; s = open(p).read()
o = "    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))\n"; assert s.count(o) == 1
open(p, 'w').write(s.replace(o, "    if spec == _UNIFORM_MASKS['D']:  # MUTANT\n        return x * total\n" + o))
PY
    ;;&
    product_D_finite) sed -i "s/clean, junk = env(None, None), env('hostile', row.cores)/clean, junk = env(None, None), env('hostile', F)/" "$1/tests/test_junk_coverage.py"
        grep -q "env('hostile', F)$" "$1/tests/test_junk_coverage.py" || { echo "product_D_finite: edit did not apply" >&2; exit 1; };;
    product_D) ;;
    dirty_noop) sed -i 's/^    if which is None:$/    if True:  # MUTANT/' "$1/tests/test_junk_coverage.py"
        grep -q "if True:  # MUTANT" "$1/tests/test_junk_coverage.py" || { echo "dirty_noop: edit did not apply" >&2; exit 1; };;
    none) ;;
    *) "$PY" -B "$K7/mutate.py" "$1" "$2";;
  esac
}
declare -A FILE=( [D]=tests/test_sampling_uniform.py [exit]=tests/test_sampling_uniform.py
                  [product_D]=tests/test_sampling_uniform.py [oracle]=tests/test_oracle_data_space.py )
for m in none D exit product_D oracle dirty_noop product_D_finite; do
  T="$OUT/treeR"; rm -rf "$T"; cp -r "$LIB" "$T"; mut "$T" "$m"; grep -c MUTANT "$T/tests/test_junk_coverage.py" "$T/t3toolbox/backend/sampling_variables.py" > /dev/null
  (cd "$T" && PYTHONPATH="$T" timeout 600 "$PY" -B -m pytest -q -p no:cacheprovider tests/test_junk_coverage.py > "$OUT/R_$m.txt" 2>&1)
  printf 'R\t%s\t%s\t%s\n' "$m" "$(grep -c '^FAILED\|^SUBFAILED' "$OUT/R_$m.txt")" "$(tail -1 "$OUT/R_$m.txt")" >> "$OUT/r2_mutants.tsv"
done
rm -rf "$OUT/treeR"
for m in D exit product_D oracle; do
  while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
  T="$OUT/treeS"; rm -rf "$T"; cp -r "$BASE" "$T"; mut "$T" "$m"
  (cd "$T" && PYTHONPATH="$T" timeout 1500 "$PY" -B -m pytest -q -p no:cacheprovider --tb=no -rf "${FILE[$m]}" > "$OUT/S_$m.txt" 2>&1)
  printf 'S\t%s\t%s\t%s\n' "$m" "$(grep '^FAILED' "$OUT/S_$m.txt" | sed 's/ - .*//' | sort -u | tr '\n' ' ' | cut -c1-400)" "$(tail -1 "$OUT/S_$m.txt")" >> "$OUT/r2_mutants.tsv"
done
rm -rf "$OUT/treeS"; echo DONE >> "$OUT/r2_mutants.tsv"
