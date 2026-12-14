#!/bin/bash
# nodes.sh TREE LABEL TESTFILE [pytest args]: a -v run of one test file, its outcomes per node and subtest kept sorted
S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partR
T=$1; L=$2; F=$3; shift 3
mkdir -p $S/nodes
cd $S/$T && PYTHONPATH=$PWD timeout 3000 /home/nick/miniconda3/envs/t3toolbox/bin/python -B -m pytest -v -rA -p no:cacheprovider $F "$@" > $S/nodes/$L.$T.log 2>&1
grep -E "^tests/.*(PASSED|FAILED|SKIPPED|XFAIL|ERROR)|^(SUB)?(PASSED|FAILED)" $S/nodes/$L.$T.log | sed -E 's/ +\[ *[0-9]+%\]$//' | sort > $S/nodes/$L.$T.txt
tail -1 $S/nodes/$L.$T.log
