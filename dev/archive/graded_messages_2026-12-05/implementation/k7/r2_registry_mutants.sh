#!/usr/bin/env bash
# K7 revision 2 (m1, m6): the registry alone against its mutants; EVERY edit, library and test-side, asserted to apply.
#   r2_registry_mutants.sh TREE OUT      (TREE: proto_lib.py + helpers_hostile.py + the registry in tests/)
set -u
P=$1; OUT=$2; shift 2; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; : > "$OUT/r2_registry_mutants.tsv"
edit() {   # FILE OLD NEW: replace once, or fail
    "$PY" - "$@" <<'PY'
import sys; p, old, new = sys.argv[1:4]; s = open(p).read()
assert s.count(old) == 1, ('edit did not apply once', p, s.count(old), old)
open(p, 'w').write(s.replace(old, new))
PY
}
MASKED='    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))
'
for m in ${*:-none y w full_weight D U L R V H D_dot L_dot Vc held exit oracle unscale product product_D product_D_finite dirty_noop helper_junk_off}; do
    T="$OUT/tree"; rm -rf "${T:?}"; cp -r "$P" "$T"; SV="$T/t3toolbox/backend/sampling_variables.py"; TJ="$T/tests/test_junk_coverage.py"
    case $m in
      none) ok=0;;
      product) edit "$SV" "$MASKED" "    return x * total  # MUTANT
"; ok=$?;;
      product_D|product_D_finite) edit "$SV" "$MASKED" "    if spec == _UNIFORM_MASKS['D']:  # MUTANT
        return x * total
$MASKED"; ok=$?
        if [ $ok = 0 ] && [ $m = product_D_finite ]; then
            edit "$TJ" "clean, junk = env(None, None), env('hostile', row.cores)" "clean, junk = env(None, None), env('hostile', F)"; ok=$?; fi;;
      dirty_noop) edit "$T/tests/_hostile.py" "    if kind is None:
        return x" "    if True:  # MUTANT
        return x"; ok=$?;;
      helper_junk_off) edit "$T/tests/_fits.py" "        junk=True,                                   # junk in the padding of the packed batch and the start" "        junk=False,  # MUTANT"; ok=$?;;
      *) "$PY" -B "$HERE/mutate.py" "$T" "$m"; ok=$?;;
    esac
    [ $ok = 0 ] || { printf '%s\tEDIT NOT APPLIED\n' "$m" >> "$OUT/r2_registry_mutants.tsv"; continue; }
    (cd "$T" && PYTHONPATH="$T" timeout 900 "$PY" -B -m pytest -q -p no:cacheprovider tests/test_junk_coverage.py > "$OUT/$m.txt" 2>&1)
    printf '%s\t%s\t%s\n' "$m" "$(grep -c '^FAILED\|^SUBFAILED' "$OUT/$m.txt")" "$(tail -1 "$OUT/$m.txt")" >> "$OUT/r2_registry_mutants.tsv"
done
rm -rf "${OUT:?}/tree"
