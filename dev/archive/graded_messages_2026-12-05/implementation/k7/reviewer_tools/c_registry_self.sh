#!/usr/bin/env bash
# K7 part ABC reviewer (Claude), 2026-12-05: mutants OF THE REGISTRY ITSELF, each crossed with library mutants, every
# edit asserted to apply once. For each registry mutant R (test-side) and library mutant L: the registry alone
# (tests/test_junk_coverage.py), failures counted; plus c_names.py (each row calls what it names) per R.
#   R: none self (the junk run compared with itself) masks (the point's real region read from its own masks)
#      padtan (no padding check for a tangent output) leavestan (a tangent output yields no leaves: nothing compared)
#      wrongcall (UT3Tangent.apply's row calls entries)
#   L: none, the door mutants of k7/mutate.py (y w full_weight D U L R V H D_dot L_dot Vc held exit oracle unscale),
#      apply (ut3_apply_masks returns its input unmasked: a finite leak downstream of the doors), phantom (the point's
#      Tucker masks claim one more rank than the cores hold), tanpad (the frontend LocalModel's tangents get padding 1)
#   c_registry_self.sh TREE OUT ["R list"] ["L list"]     (TREE: part D + part ABC; light: ~3 s a run)
set -u
P=$1; OUT=$2; RS=${3:-"none self masks padtan leavestan wrongcall"}
LS=${4:-"none y w full_weight D U L R V H D_dot L_dot Vc held exit oracle unscale apply phantom tanpad"}
K7="$(cd "$(dirname "$0")/.." && pwd)"; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; : > "$OUT/self.tsv"
edit() { "$PY" - "$@" <<'PY'
import sys; p, old, new = sys.argv[1:4]; s = open(p).read()
assert s.count(old) == 1, ('edit did not apply once', p, s.count(old), old[:80])
open(p, 'w').write(s.replace(old, new))
PY
}
for r in $RS; do for l in $LS; do
  T="$OUT/tree"; rm -rf "${T:?}"; cp -r "$P" "$T"; TJ="$T/tests/test_junk_coverage.py"; ok=0
  case $r in
    none) ;;
    self) edit "$TJ" "        a, b = row.call(clean), row.call(junk)
" "        a, b = row.call(junk), row.call(junk)  # MUTANT
" || ok=1;;
    masks) edit "$TJ" "        point_real = [a != 0 for a in u3c.t3_to_ut3(ones_like_cores(x.data), N=self.N, n=n, r=r)[:2]]
" "        point_real = [a != 0 for a in __import__('t3toolbox.backend.ut3_masking', fromlist=['x']).ut3_apply_masks((np.ones_like(ux.data[0]), np.ones_like(ux.data[1])) + tuple(ux.data[2:]))]  # MUTANT
" || ok=1;;
    padtan) edit "$TJ" "    arrays = out.variations.data[:2] if pad == 'tangent' else out[:2]
" "    if pad == 'tangent':  # MUTANT
        return []
    arrays = out[:2]
" || ok=1;;
    leavestan) edit "$TJ" "        return [v.variations.data[0], v.variations.data[1]]
" "        return []  # MUTANT
" || ok=1;;
    wrongcall) edit "$TJ" "('apply', lambda e: e.ut.apply(e.pww), None)," "('apply', lambda e: e.ut.entries(e.index), None),  # MUTANT" || ok=1;;
  esac
  case $l in
    none) ;;
    apply) edit "$T/t3toolbox/backend/ut3_masking.py" "    N = tucker_supercore.shape[-1]
    shape_mask = prefix_mask(shape, N)" "    return tucker_supercore, tt_supercore  # MUTANT
    N = tucker_supercore.shape[-1]
    shape_mask = prefix_mask(shape, N)" || ok=1;;
    phantom) edit "$T/t3toolbox/backend/ut3_masking.py" "    tucker_edge_mask = prefix_mask(tucker_ranks, n)" \
        "    tucker_edge_mask = prefix_mask(np.minimum(np.asarray(tucker_ranks) + 1, n), n)  # MUTANT" || ok=1;;
    tanpad) edit "$T/t3toolbox/fitting.py" "        return _tangent_at(self.frame, raw)
" "        return _tangent_at(self.frame, tuple(a + 1.0 for a in raw[:2]) + tuple(raw[2:]))  # MUTANT
" || ok=1;;
    *) "$PY" -B "$K7/mutate.py" "$T" "$l" > /dev/null || ok=1;;
  esac
  [ $ok = 0 ] || { printf '%s\t%s\tEDIT NOT APPLIED\n' "$r" "$l" >> "$OUT/self.tsv"; continue; }
  (cd "$T" && PYTHONPATH="$T" timeout 900 "$PY" -B -m pytest -q -p no:cacheprovider --tb=line \
      tests/test_junk_coverage.py > "$OUT/${r}_${l}.txt" 2>&1)
  names=""; [ $l = none ] && names=$(cd "$T" && PYTHONPATH="$T" "$PY" -B "$HERE/c_names.py" "$T" 2>&1 | tail -1)
  printf '%s\t%s\t%s\t%s\t%s\n' "$r" "$l" "$(grep -c '^FAILED\|^SUBFAILED' "$OUT/${r}_${l}.txt")" \
      "$(tail -1 "$OUT/${r}_${l}.txt")" "$names" >> "$OUT/self.tsv"
done; done
rm -rf "${OUT:?}/tree"
