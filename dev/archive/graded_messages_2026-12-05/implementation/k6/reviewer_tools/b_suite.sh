#!/bin/bash
# K6, build reviewer (Claude), 2026-12-04: the suite (or the given test paths) on a frozen tree, -v, with the values
# witness b_witness, detached. Prints the PID; wait with `tail --pid=PID -f /dev/null`.
#     b_suite.sh TREE RUNPREFIX [pytest args ...]        (default: tests/ -n 2)
# Writes RUNPREFIX_v.log.gz (the -v log), RUNPREFIX.gw*.jsonl (the witness), RUNPREFIX.exit (pytest's exit code).
set -euo pipefail
TREE=$1; PREFIX=$2; shift 2
ARGS=("$@"); [ ${#ARGS[@]} -eq 0 ] && ARGS=(tests/ -n 2)
RT=/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k6/reviewer_tools
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p "$(dirname "$PREFIX")"
cd "$TREE"
nohup bash -c "B6W='$PREFIX' PYTHONPATH='$TREE:$RT' '$PY' -B -m pytest ${ARGS[*]} -v -p b_witness -p no:cacheprovider \
  2>&1 | gzip > '${PREFIX}_v.log.gz'; echo \${PIPESTATUS[0]} > '${PREFIX}.exit'" > /dev/null 2>&1 &
echo $!
