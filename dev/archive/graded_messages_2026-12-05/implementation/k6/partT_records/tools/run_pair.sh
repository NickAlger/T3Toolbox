#!/bin/bash
# run_pair.sh LABEL PYTEST_ARGS...: run the given test file(s) (relative to a tree's root) once on part A's tree and
# once on part T's, each with the value witness; logs and records in work/runs/LABEL.{A,T}.{log,jsonl}.
S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partT
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
L=$1; shift
mkdir -p $S/work/runs
for side in A T; do
  avail=$(free -m | awk '/^Mem:/ {print $7}')
  if [ "$avail" -lt 2500 ]; then echo "only $avail MB available: stop"; exit 2; fi
  cd $S/$side
  find . -name __pycache__ -prune -exec rm -rf {} +
  K6T_WITNESS_OUT=$S/work/runs/$L.$side.jsonl PYTHONPATH=$S/$side:$S/tools timeout 3000 $PY -B -m pytest "$@" -q -p k6T_witness \
     -p no:cacheprovider -p no:randomly > $S/work/runs/$L.$side.log 2>&1
  echo "$side: $(tail -1 $S/work/runs/$L.$side.log)"
done
$PY $S/tools/k6T_witness.py compare $S/work/runs/$L.A.jsonl $S/work/runs/$L.T.jsonl | tail -4
