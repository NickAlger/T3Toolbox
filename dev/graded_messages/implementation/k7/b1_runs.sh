#!/usr/bin/env bash
# K7 revision 1 (B1): the reviewer's demonstration turned around. The engine's entry selection of the direction V is
# removed (mutate.py V); three files run with the dedicated junk tests deselected, on a tree with the plugin:
#   ctrl_door: no mutant, door working | V_door: the mutant, door working | V_broken: the mutant, the engine's door
#   adapter raising on every call | ctrl_broken: no mutant, the door broken | V_off: the mutant, the plugin off.
#   b1_runs.sh PROTOTREE OUT
set -u
P=$1; OUT=$2; HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$OUT"; : > "$OUT/b1.tsv"
FILES="tests/test_frontend_sampling.py tests/test_transposes_typed.py tests/test_fitting.py"
DESELECT='not garbage and not junk and not dirty and not hostile and not corrupt and not Junk and not Garbage and not KpAtTTSlack and not Cast and not inf_ and not nan'
for run in ctrl_door V_door V_broken ctrl_broken V_off; do
    T="$OUT/tree"; rm -rf "$T"; cp -r "$P" "$T"
    case $run in V_*) "$PY" -B "$HERE/mutate.py" "$T" V;; esac
    case $run in *_broken) "$PY" - "$T" <<'PY'
import sys; p = sys.argv[1] + '/tests/_hostile_padding.py'; s = open(p).read()
o = "def _engine_door(b):\n"; assert s.count(o) == 1
open(p, 'w').write(s.replace(o, o + "    raise RuntimeError('a broken door (measurement)')\n"))
PY
    ;; esac
    mode=on; [ $run = V_off ] && mode=off
    while [ "$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)" -lt 4000 ]; do sleep 20; done
    cd "$T"
    T3TOOLBOX_HOSTILE_PADDING=$mode PYTHONPATH="$T" timeout 3000 "$PY" -B -m pytest -q -p no:cacheprovider --tb=line \
        -k "$DESELECT" $FILES > "$OUT/$run.txt" 2>&1
    printf '%s\t%s\t%s\t%s\n' "$run" "$(grep -c 'HostilePaddingError' "$OUT/$run.txt")" \
        "$(grep -c '^FAILED\|^SUBFAILED' "$OUT/$run.txt")" "$(tail -1 "$OUT/$run.txt")" >> "$OUT/b1.tsv"
    cd - > /dev/null
done
rm -rf "$OUT/tree"; echo DONE >> "$OUT/b1.tsv"
