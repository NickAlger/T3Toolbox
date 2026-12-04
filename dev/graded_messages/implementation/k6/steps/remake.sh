#!/bin/bash
# K6: remake a scratch tree from a commit and apply the build steps given. TREE=DIR (required: no default, so that no
# part's run overwrites another's tree) is the scratch tree, deleted and remade; BASE=REV the commit (default HEAD).
# Part A, from k6-wip's head before part A (984732a4: the library, tests, docs and examples of graded-messages at K5's
# end), in this order:
#   BASE=984732a4 TREE=<dir> ./remake.sh A1 A2 A3 A4_tests
set -e
B=$(cd $(dirname $0) && pwd)
S=${TREE:?remake.sh: give the scratch tree, TREE=DIR (it is deleted and remade)}
R=/home/nick/repos/T3Toolbox
rm -rf $S && mkdir -p $S
git -C $R archive ${BASE:-HEAD} t3toolbox tests docs examples README.md pyproject.toml | tar -x -C $S
find $S -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 -B step$k.py $S; done
