#!/bin/bash
# K6, build reviewer (Claude), 2026-12-04: the floor (env tttt: Python 3.9, numpy 1.22, jax 0.4.30) on a frozen tree,
# serially: the given test files, then the given modules' doctests. Detached; prints the PID.
#     b_floor.sh TREE LOGDIR "tests/a.py tests/b.py" "t3toolbox/x.py t3toolbox/y.py"
TREE=$1; LOG=$2; TESTS=$3; MODS=$4
PY=/home/nick/miniconda3/envs/tttt/bin/python
mkdir -p "$LOG"; cd "$TREE"
nohup bash -c "for t in $TESTS; do PYTHONPATH='$TREE' '$PY' -B -m pytest \$t -q -p no:cacheprovider > '$LOG'/\$(basename \$t .py).txt 2>&1; done; \
  for m in $MODS; do PYTHONPATH='$TREE' '$PY' -B -m pytest --doctest-modules \$m -q -p no:cacheprovider > '$LOG'/doctest_\$(basename \$m .py).txt 2>&1; done" \
  > /dev/null 2>&1 &
echo $!
