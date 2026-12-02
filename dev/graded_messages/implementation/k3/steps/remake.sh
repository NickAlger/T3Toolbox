#!/bin/bash
# Remake the scratch tree from part T's commit and apply the build steps given (e.g. ./remake.sh 2 3).
# Part A whole, in its order: ./remake.sh 2 3 3_tests 4 4_tests 5 5x 6 7_tests 8
set -e
B=$(cd $(dirname $0) && pwd)
S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_partA_build/tree
R=/home/nick/repos/T3Toolbox
rm -rf $S && mkdir -p $S
# from part T's commit (part A now stands on the working tree, so the working tree is no longer the start)
git -C $R archive c63e7886 t3toolbox tests docs examples README.md pyproject.toml | tar -x -C $S
find $S -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 step$k.py $S; done
