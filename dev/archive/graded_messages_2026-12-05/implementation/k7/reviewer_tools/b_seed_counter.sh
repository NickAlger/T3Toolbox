#!/usr/bin/env bash
# K7 build reviewer (Claude), 2026-12-05: part ABC, S3's check able to fail. Copies TREE, puts a module-global counter
# back into tests/_hostile.py's rng() (revision 1's form: the junk then depends on how many draws ran before the
# test), and runs the designer's r2_seed_check.sh on one helper-built file: expect 0 tests with the same junk in both
# orders (the unmutated tree: all of them).
#   b_seed_counter.sh TREE FILE OUT
set -u
T=$1; F=$2; OUT=$3; K7="$(cd "$(dirname "$0")/.." && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
rm -rf "$OUT/tree"; mkdir -p "$OUT"; cp -r "$T" "$OUT/tree"
"$PY" - "$OUT/tree/tests/_hostile.py" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
m = re.search(r'\ndef rng\(.*?\n(?=\ndef |\n\S)', s, re.S)
assert m, 'rng() not found'
new = ('\nimport itertools as _it\n_COUNTER = _it.count()\n\n\ndef rng(*args, **kwargs):\n'
       '    return np.random.default_rng([20261205, next(_COUNTER)])   # MUTANT: a module-global counter\n')
s = s[:m.start()] + new + s[m.end():]
open(p, 'w').write(s)
print('rng() replaced by a module-global counter')
PY
bash "$K7/r2_seed_check.sh" "$OUT/tree" "$F" "$OUT/seed" 2>&1 | tail -1
rm -rf "$OUT/tree"
