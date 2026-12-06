#!/usr/bin/env bash
# K7 part ABC: the registry alone against its mutants, on the BUILT tree (part D + part ABC's steps); every edit,
# library and test-side, asserted to apply once. r2_registry_mutants.sh adapted: its 22 rows (the 17 door mutants by
# mutate.py, unchanged; the product rows; the finite-core control; the junk writer writing nothing; _fits.uniform's
# junk off, its line as built) plus the controls of the build: each other helper's junk off, a new name in each twins'
# __all__ (a real function), a stale entry (a name dropped from __all__), a known row without its reason, and
# (ABC4) leaves() returning nothing for an output type (a packed result).
#   partABC_registry_mutants.sh TREE OUT [NAMES]
set -u
P=$1; OUT=$2; shift 2; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; : > "$OUT/registry_mutants.tsv"
edit() {   # FILE OLD NEW: replace once, or fail
    "$PY" - "$@" <<'PY'
import sys; p, old, new = sys.argv[1:4]; s = open(p).read()
assert s.count(old) == 1, ('edit did not apply once', p, s.count(old), old)
open(p, 'w').write(s.replace(old, new))
PY
}
MASKED='    return xnp.where(total, x, xnp.zeros((), dtype=x.dtype))
'
ALL="none y w full_weight D U L R V H D_dot L_dot Vc held exit oracle unscale product product_D product_D_finite
dirty_noop uniform_junk_off frontend_batch_junk_off packed_junk_off uniformcase_finite new_name_ut3 new_name_utv
stale_entry known_no_reason leaves_empty"
for m in ${*:-$ALL}; do
    T="$OUT/tree"; rm -rf "${T:?}"; cp -r "$P" "$T"; SV="$T/t3toolbox/backend/sampling_variables.py"
    TJ="$T/tests/test_junk_coverage.py"; ok=0
    case $m in
      none) ;;
      product) edit "$SV" "$MASKED" "    return x * total  # MUTANT
" || ok=1;;
      product_D|product_D_finite) edit "$SV" "$MASKED" "    if spec == _UNIFORM_MASKS['D']:  # MUTANT
        return x * total
$MASKED" || ok=1
        if [ $ok = 0 ] && [ $m = product_D_finite ]; then
            edit "$TJ" "clean, junk = env(None, None), env('hostile', row.cores)" \
                       "clean, junk = env(None, None), env('hostile', F)" || ok=1; fi;;
      dirty_noop) edit "$T/tests/_hostile.py" "    if kind is None:
        return x" "    if True:  # MUTANT
        return x" || ok=1;;
      uniform_junk_off) edit "$T/tests/_fits.py" \
          "        junk=True,                                   # junk in the padding of the packed batch and of the start" \
          "        junk=False,  # MUTANT" || ok=1;;
      frontend_batch_junk_off) edit "$T/tests/_fits.py" \
          "        junk=True,                            # junk in the padding of the packed members" \
          "        junk=False,  # MUTANT" || ok=1;;
      packed_junk_off) edit "$T/tests/_derivative_data.py" "def _packed(value, N, order=(), junk=True):" \
          "def _packed(value, N, order=(), junk=False):  # MUTANT" || ok=1;;
      uniformcase_finite) edit "$T/tests/test_sampling_uniform.py" "seed=0, junk='hostile', junk_in=None):" \
          "seed=0, junk='finite', junk_in=None):  # MUTANT" || ok=1;;
      new_name_ut3) edit "$T/t3toolbox/backend/ut3_sampling.py" "    'ut3_entries_corewise_hessian',
]
" "    'ut3_entries_corewise_hessian',
    'ut3_new_function',  # MUTANT
]


def ut3_new_function(x):  # MUTANT
    return x
" || ok=1;;
      new_name_utv) edit "$T/t3toolbox/backend/utv_sampling.py" "    'utv_entries_transpose',
]
" "    'utv_entries_transpose',
    'utv_new_function',  # MUTANT
]


def utv_new_function(frame):  # MUTANT
    return frame
" || ok=1;;
      stale_entry) edit "$T/t3toolbox/backend/ut3_sampling.py" "    'ut3_full_sum',
" "" || ok=1;;
      known_no_reason) edit "$TJ" "KNOWN_G2 = dict(reason='the corewise geometry passes" \
          "KNOWN_G2 = dict(reason=' ' if True else 'the corewise geometry passes" || ok=1;;
      leaves_empty) edit "$TJ" "    if isinstance(v, ut3.PackedVectors):
        return [v.array]" "    if isinstance(v, ut3.PackedVectors):
        return []  # MUTANT" || ok=1;;
      *) "$PY" -B "$HERE/mutate.py" "$T" "$m" || ok=1;;
    esac
    [ $ok = 0 ] || { printf '%s\tEDIT NOT APPLIED\n' "$m" >> "$OUT/registry_mutants.tsv"; continue; }
    (cd "$T" && PYTHONPATH="$T" timeout 900 "$PY" -B -m pytest -q -p no:cacheprovider --tb=line \
        tests/test_junk_coverage.py > "$OUT/$m.txt" 2>&1)
    printf '%s\t%s\t%s\n' "$m" "$(grep -c '^FAILED\|^SUBFAILED' "$OUT/$m.txt")" "$(tail -1 "$OUT/$m.txt")" \
        >> "$OUT/registry_mutants.tsv"
done
rm -rf "${OUT:?}/tree"
