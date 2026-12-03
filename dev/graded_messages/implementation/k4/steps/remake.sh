#!/bin/bash
# Remake a scratch tree from a commit and apply the build steps given; TREE=DIR overrides the scratch tree, BASE=REV the
# commit. Part A is committed (b5be7453, "K4 part A: ..."), so by default the tree starts from it and only part T's
# steps are applied, in the order of k4/partT_progress.md's step list:
#   ./remake.sh T_derivative_data T_uniform_probing ... T_jax_absent
# Part A again, and both parts, start from the commit before it (A5 is part A's fixes after its build review):
#   BASE=b5be7453^ ./remake.sh A1 A2 A3 A3_tests A4 A5 [T_derivative_data ... T_jax_absent]
# Part R's steps follow part T's (k4/partR_progress.md), on b5be7453 with part T's, or on part T's commit alone:
#   ./remake.sh T_derivative_data ... T_jax_absent R1 R2 R3 R4 R_tests R_new_tests R5
# (R5, the design's O5, is part R's closer's: after R_new_tests, whose test file it extends.)
set -e
B=$(cd $(dirname $0) && pwd)
S=${TREE:-/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k4_partA_build/tree}
R=/home/nick/repos/T3Toolbox
rm -rf $S && mkdir -p $S
git -C $R archive ${BASE:-b5be7453} t3toolbox tests docs examples README.md pyproject.toml | tar -x -C $S
find $S -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 -B step$k.py $S; done
