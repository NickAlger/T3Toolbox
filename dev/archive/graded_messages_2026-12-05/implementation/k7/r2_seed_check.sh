#!/usr/bin/env bash
# K7 revision 2 (S3): one helper-built file run in its order and in the reverse order; the junk each test saw compared.
#   r2_seed_check.sh TREE FILE OUT
set -u
T=$1; F=$2; OUT=$3; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; rm -f "$OUT/forward.log" "$OUT/reverse.log"; cd "$T"
PYTHONPATH="$T:$T/tests:$HERE" "$PY" -B -m pytest -q -p no:cacheprovider --collect-only "$F" 2>/dev/null | grep '::' > "$OUT/nodes.txt"
[ -s "$OUT/nodes.txt" ] || { echo "no nodes collected" >&2; exit 1; }
K7_SEED_LOG="$OUT/forward.log" PYTHONPATH="$T:$T/tests:$HERE" "$PY" -B -m pytest -q -p no:cacheprovider -p r2_seed_check "$F" | tail -1
K7_SEED_LOG="$OUT/reverse.log" PYTHONPATH="$T:$T/tests:$HERE" "$PY" -B -m pytest -q -p no:cacheprovider -p r2_seed_check $(tac "$OUT/nodes.txt") | tail -1
"$PY" - "$OUT" <<'PY'
import collections, sys
out = sys.argv[1]
def read(name):
    d = collections.defaultdict(list)
    for line in open(out + '/' + name):
        t, h = line.rstrip('\n').split('\t'); d[t].append(h)
    return d
f, r = read('forward.log'), read('reverse.log')
same = sum(f[t] == r[t] for t in f)
print('tests with junk: %d forward, %d reverse; the same junk in both orders: %d; differing: %d'
      % (len(f), len(r), same, len([t for t in f if f[t] != r.get(t)])))
PY
