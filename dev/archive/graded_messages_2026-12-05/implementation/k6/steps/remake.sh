#!/bin/bash
# K6: remake a scratch tree from a commit and apply the build steps given. TREE=DIR (required: no default, so that no
# part's run overwrites another's tree) is the scratch tree, deleted and remade; BASE=REV the commit (default HEAD).
# Part A, from k6-wip's head before part A (984732a4: the library, tests, docs and examples of graded-messages at K5's
# end), in this order:
#   BASE=984732a4 TREE=<dir> ./remake.sh A1 A2 A3 A4_tests
# Part T (the call forms of the tests, the six examples and two pages, on part A's library), from part A's commit
# 25b8ef96 by the twelve T steps alone (or from 984732a4 with A1 A2 A3 A4_tests before them: the same tree):
#   BASE=25b8ef96 TREE=<dir> ./remake.sh T_derivative_data T_sweep_models T_block_sums \
#       T_data_preparation T_dispatch T_frontend_sampling T_jets T_optimizers_frontend T_sampling_typed T_type_laws \
#       T_jax_absent T_pages_examples
# Part R (the end state), from part A's commit 25b8ef96 with the twelve T steps first (or from part T's commit by the
# R steps alone):
#   BASE=25b8ef96 TREE=<dir> ./remake.sh T_derivative_data T_sweep_models T_block_sums T_data_preparation T_dispatch \
#       T_frontend_sampling T_jets T_optimizers_frontend T_sampling_typed T_type_laws T_jax_absent T_pages_examples \
#       R1_jets R2_data_preparation R3_fitting R4_tensors R5_geometry_optimizers R6_sampling_steps R7_pages \
#       R8_tests_data_preparation R9_tests_jets R10_tests_texts R11_tests_padded_start R12_tests_fold_and_labels \
#       R13_texts_pair_names
set -e
B=$(cd $(dirname $0) && pwd)
S=${TREE:?remake.sh: give the scratch tree, TREE=DIR (it is deleted and remade)}
R=/home/nick/repos/T3Toolbox
rm -rf $S && mkdir -p $S
git -C $R archive ${BASE:-HEAD} t3toolbox tests docs examples README.md pyproject.toml | tar -x -C $S
find $S -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 -B step$k.py $S; done
