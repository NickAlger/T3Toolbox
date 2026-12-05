#!/usr/bin/env bash
# K7 part ABC reviewer (Claude), 2026-12-05: a contributor follows the page. On a copy of TREE: (1) a new public
# function in ut3_sampling (correct: it hands its padded inputs to the engine untouched) -> the registry must fail,
# naming it; (2) the case written as the page says (a few lines on an Env) -> green; (3) the same function made to read
# its input's padding (a product on data) -> red. Every edit asserted to apply once.
#   c_page_follow.sh TREE OUT
set -u
P=$1; OUT=$2; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python; mkdir -p "$OUT"
edit() { "$PY" - "$@" <<'PY'
import sys; p, old, new = sys.argv[1:4]; s = open(p).read()
assert s.count(old) == 1, ('edit did not apply once', p, s.count(old), old[:80])
open(p, 'w').write(s.replace(old, new))
PY
}
run() { (cd "$T" && PYTHONPATH="$T" timeout 600 "$PY" -B -m pytest -q -p no:cacheprovider --tb=line tests/test_junk_coverage.py > "$OUT/$1.txt" 2>&1)
        echo "$1: $(tail -1 "$OUT/$1.txt")"; grep -h "^FAILED\|^SUBFAILED\|Error:" "$OUT/$1.txt" | cut -c1-220 | head -4; }
T="$OUT/tree"; rm -rf "$T"; cp -r "$P" "$T"; U="$T/t3toolbox/backend/ut3_sampling.py"; J="$T/tests/test_junk_coverage.py"
edit "$U" "__all__ = [
    'ut3_entries',
" "__all__ = [
    'ut3_probe_doubled',
    'ut3_entries',
"
cat >> "$U" <<'PY'


def ut3_probe_doubled(x, ww):
    """Twice the probe (the page's exercise): its padded inputs handed to the engine untouched."""
    return 2.0 * ut3_probe(x, ww)
PY
run 1_new_name_no_case
edit "$J" "    'ut3_sampling.ut3_full_sum': [case(lambda e: ut3s.ut3_full_sum(e.u))]," \
"    'ut3_sampling.ut3_full_sum': [case(lambda e: ut3s.ut3_full_sum(e.u))],
    'ut3_sampling.ut3_probe_doubled': [case(lambda e: ut3s.ut3_probe_doubled(e.u, e.ww), 'edge')],"
run 2_with_its_case
edit "$U" "    return 2.0 * ut3_probe(x, ww)" "    return (1.0 + 0.0 * ww.sum()) * 2.0 * ut3_probe(x, ww)   # reads the sample's padding"
run 3_reads_padding
rm -rf "$T"
