#!/bin/bash
# Remake the scratch tree from HEAD and apply the build steps given (./remake.sh A1 A2 A3 A3_tests A4 A5); TREE=DIR
# overrides the scratch tree. A5 is part A's fixes after its build review. Part T's steps follow part A's, in the order
# of k4/partT_progress.md's step list (./remake.sh A1 A2 A3 A3_tests A4 A5 T_derivative_data T_uniform_probing ...).
set -e
B=$(cd $(dirname $0) && pwd)
S=${TREE:-/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k4_partA_build/tree}
R=/home/nick/repos/T3Toolbox
rm -rf $S && mkdir -p $S
git -C $R archive HEAD t3toolbox tests docs examples README.md pyproject.toml | tar -x -C $S
find $S -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 -B step$k.py $S; done
