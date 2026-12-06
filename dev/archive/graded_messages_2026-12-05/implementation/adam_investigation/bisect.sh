#!/bin/bash
# Run adam_steps.py on 2026.5.0 and on every code commit since, and compare each with 2026.5.0 (steps 1 and 2).
# Usage: bash bisect.sh <scratch dir>   (archives the trees there; delete them afterwards)
set -e
S=$1; P=/home/nick/miniconda3/envs/t3toolbox/bin/python; D=$(cd "$(dirname "$0")" && pwd); R=$(git -C "$D" rev-parse --show-toplevel)
mkdir -p "$S"
for c in v2026.5.0 $(git -C "$R" log --reverse --format=%h v2026.5.0..HEAD -- t3toolbox); do
  mkdir -p "$S/$c"; git -C "$R" archive "$c" t3toolbox | tar -x -C "$S/$c"
  PYTHONPATH="$S/$c" "$P" -B "$D/adam_steps.py" "$S/s_$c.npz"
  echo "== $c $(git -C "$R" log -1 --format=%s "$c" | cut -c1-60)"
  "$P" -B "$D/compare.py" "$S/s_v2026.5.0.npz" "$S/s_$c.npz" --short | grep -E "_(1|2) " | awk '{print "   ",$1,$3}'
done
