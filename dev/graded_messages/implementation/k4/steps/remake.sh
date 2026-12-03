#!/bin/bash
# Remake a scratch tree from a commit and apply the build steps given; TREE=DIR overrides the scratch tree, BASE=REV the
# commit. Parts A (b5be7453) and T (6af185e5, "K4 part T: ...") are committed, so by default the tree starts from part
# T's commit and only part R's steps are applied (k4/partR_progress.md; R5, the design's O5, R6, the fifth reviewer's
# Q1 to Q5, and R7, the references that rendered unlinked, are part R's closer's, after R_new_tests; R8, the review's
# finding 1 and minor, after R7):
#   ./remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7 R8
# Part T and part R from part A's commit (part T's steps in the order of k4/partT_progress.md's step list):
#   BASE=b5be7453 ./remake.sh T_derivative_data T_uniform_probing ... T_jax_absent [R1 ... R8]
# Part A again, and all three parts, from the commit before it (A5 is part A's fixes after its build review):
#   BASE=b5be7453^ ./remake.sh A1 A2 A3 A3_tests A4 A5 [T_derivative_data ... T_jax_absent [R1 ... R8]]
set -e
B=$(cd $(dirname $0) && pwd)
S=${TREE:-/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k4_partA_build/tree}
R=/home/nick/repos/T3Toolbox
rm -rf $S && mkdir -p $S
git -C $R archive ${BASE:-6af185e5} t3toolbox tests docs examples README.md pyproject.toml | tar -x -C $S
find $S -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 -B step$k.py $S; done
