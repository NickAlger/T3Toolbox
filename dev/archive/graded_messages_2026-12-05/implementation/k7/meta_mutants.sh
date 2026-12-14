#!/usr/bin/env bash
# K7 revision 1 (S2): does the meta-test ALONE (the hostile default off) kill these mutants?
#   meta_mutants.sh PROTOTREE OUT     (PROTOTREE from install_proto.sh)
#   product:      the engine's _masked selects by a product (x * mask) instead of where(mask, x, 0)
#   product_finite: the same, with the meta-test's core junk finite everywhere (what finite junk alone would see)
#   product_D, product_D_finite: only the store D masked by a product (hostile cores; finite cores)
#   dirty_noop:   the meta-test's junk writer returns its input (the junk never lands)
#   V, D, y, w:   one input's entry selection removed in the engine (mutate.py)
set -u
P=$1; OUT=$2; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; : > "$OUT/meta_mutants.tsv"
for m in ${MUTANTS:-none product product_finite product_D product_D_finite dirty_noop V D y w}; do
    T="$OUT/tree_$m"; rm -rf "$T"; cp -r "$P" "$T"
    case $m in
      product|product_finite) "$PY" - "$T" <<'PY'
import sys; p = sys.argv[1] + '/t3toolbox/backend/sampling_variables.py'; s = open(p).read()
o = "    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))\n"; assert s.count(o) == 1
open(p, 'w').write(s.replace(o, "    return x * total  # MUTANT\n"))
PY
      ;;&
      product_D|product_D_finite) "$PY" - "$T" <<'PY'
import sys; p = sys.argv[1] + '/t3toolbox/backend/sampling_variables.py'; s = open(p).read()
o = "    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))\n"; assert s.count(o) == 1
open(p, 'w').write(s.replace(o, "    if spec == _UNIFORM_MASKS['D']:  # MUTANT: the store D masked by a product\n"
                                "        return x * total\n" + o))
PY
      ;;&
      product_finite|product_D_finite) sed -i "s/junk = env('hostile', row.cores)/junk = env('hostile', F)/" "$T/tests/test_junk_coverage.py";;
      dirty_noop) sed -i 's/    if which is None:\n        return x/X/; s/^    if which is None:$/    if True:  # MUTANT/' "$T/tests/test_junk_coverage.py";;
      none|product) ;;
      *) "$PY" -B "$HERE/mutate.py" "$T" "$m";;
    esac
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    cd "$T"
    T3TOOLBOX_HOSTILE_PADDING=off PYTHONPATH="$T" timeout 900 "$PY" -B -m pytest -q -p no:cacheprovider \
        tests/test_junk_coverage.py > "$OUT/meta_$m.txt" 2>&1
    printf '%s\t%s\t%s\n' "$m" "$(grep -c '^SUBFAILED\|^FAILED' "$OUT/meta_$m.txt")" "$(tail -1 "$OUT/meta_$m.txt")" \
        >> "$OUT/meta_mutants.tsv"
    cd - > /dev/null; rm -rf "$T"
done
