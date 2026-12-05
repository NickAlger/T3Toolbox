#!/bin/bash
# K7 part ABC reviewer (Claude), 2026-12-05: pytest on a frozen tree, -v, detached, no plugin of ours (part ABC changes
# no library line, so no values witness). Refuses below 4 GB available. Prints the PID; wait with
# `tail --pid=PID -f /dev/null`.
#     c_suite.sh TREE RUNPREFIX [ENV=VAL ...] -- [pytest args ...]     (default args: tests/ -n 2)
# Writes RUNPREFIX_v.log.gz and RUNPREFIX.exit. Example, the slow tier serially:
#     c_suite.sh F runs/slow T3TOOLBOX_SLOW_TESTS=1 -- tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py tests/test_sampling_uniform.py
set -euo pipefail
TREE=$1; PREFIX=$2; shift 2
ENVS=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do ENVS+=("$1"); shift; done; [ $# -gt 0 ] && shift
ARGS=("$@"); [ ${#ARGS[@]} -eq 0 ] && ARGS=(tests/ -n 2)
avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ "$avail" -ge 4000 ] || { echo "only $avail MB available"; exit 1; }
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$(dirname "$PREFIX")"; cd "$TREE"
nohup env "${ENVS[@]}" bash -c "PYTHONPATH='$TREE' '$PY' -B -m pytest ${ARGS[*]} -v -p no:cacheprovider \
  2>&1 | gzip > '${PREFIX}_v.log.gz'; echo \${PIPESTATUS[0]} > '${PREFIX}.exit'" > /dev/null 2>&1 &
echo $!
