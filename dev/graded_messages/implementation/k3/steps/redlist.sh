#!/bin/bash
# The red nodes of single test files on the scratch tree, each with its first error line (light runs, one at a time).
#   ./redlist.sh tests/test_a.py [tests/test_b.py ...]
S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_partA_build/tree
L=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_partA_build/logs
mkdir -p $L
cd $S
for f in "$@"; do
    log=$L/$(basename $f .py).log
    PYTHONPATH=$S timeout 1800 /home/nick/miniconda3/envs/t3toolbox/bin/python -B -m pytest $f -q -p no:cacheprovider \
        -rf --tb=line > $log 2>&1
    echo "== $f: $(tail -1 $log)"
    grep -E "^(FAILED|SUBFAILED)" $log | sed 's/ - .*//' | sort | uniq -c | head -60
    grep -E "^/.*: [A-Za-z]*Error" $log | sed 's/^.*t3toolbox\///' | sort | uniq -c | sort -rn | head -12
done
