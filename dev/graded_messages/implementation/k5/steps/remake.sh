#!/bin/bash
# K5: remake a scratch tree from a commit and apply the build steps given; TREE=DIR (required: no default, so that no
# part's run overwrites another's tree) is the scratch tree,
# BASE=REV the commit (default HEAD: part T starts from K4's library and tests, 614676f9, unchanged at HEAD).
# Part T, in the order of k5/partT_progress.md's step list:
#   ./remake.sh T_<file> ...
# Part S, from part T's commit 31bd509d (part T's steps are in it): BASE=31bd509d ./remake.sh S1 S2 S3_tests alone
# Part R, after part S's S1 S2 S3_tests (or from part S's commit, BASE=<it>, alone): R1 R2 R3 R4 R5_tests R6 R7
set -e
B=$(cd $(dirname $0) && pwd)
S=${TREE:?remake.sh: give the scratch tree, TREE=DIR (it is deleted and remade)}
R=/home/nick/repos/T3Toolbox
rm -rf $S && mkdir -p $S
git -C $R archive ${BASE:-HEAD} t3toolbox tests docs examples README.md pyproject.toml | tar -x -C $S
find $S -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 -B step$k.py $S; done
