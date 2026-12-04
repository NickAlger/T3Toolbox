#!/bin/bash
# K6, build reviewer (Claude), 2026-12-04: freeze the working tree's library, tests, docs and examples into a scratch
# folder (the tracked files as they are on disk, plus the untracked files of those folders), leaving out the other
# sessions' untracked files (docs/howdoi/, examples/howdoi/) and dev/. Prints what it copied and the diff stat.
#     b_snap.sh OUT                 (OUT must not exist)
set -euo pipefail
REPO=/home/nick/repos/T3Toolbox
OUT=$1
[ -e "$OUT" ] && { echo "exists: $OUT"; exit 1; }
mkdir -p "$OUT"
cd "$REPO"
git ls-files -co --exclude-standard -- t3toolbox tests docs examples pyproject.toml \
  | grep -v -E '^(docs/howdoi/|examples/howdoi/|docs/_build/)' \
  | while read -r f; do [ -f "$f" ] && echo "$f"; done > "$OUT/.files"
tar -cf - -T "$OUT/.files" | tar -xf - -C "$OUT"
echo "copied $(wc -l < "$OUT/.files") files into $OUT at $(date +%H:%M:%S); HEAD $(git rev-parse --short HEAD)"
git status --short -- t3toolbox tests docs examples | grep -v -E 'docs/howdoi/|examples/howdoi/' || true
