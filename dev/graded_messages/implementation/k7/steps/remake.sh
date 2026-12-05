#!/bin/bash
# K7 part D: remake a scratch tree from a commit and apply the build steps given. TREE=DIR (required: no default, so
# that no run overwrites another's tree) is the scratch tree, deleted and remade; BASE=REV the commit (required too).
# Part D, from k7-wip's head before part D (f832a93a: the library, tests, docs and examples of graded-messages at K6's
# end, unchanged since 126b2b90), in this order:
#   BASE=f832a93a TREE=<dir> ./remake.sh D1_fitting D2_sampling_variables D3_jets_data_preparation D4_texts \
#       D5_tests_ragged_sequences D6_tests_jets D7_tests_data_preparation D8_tests_fitting \
#       D9_tests_sampling_uniform D10_tests_packed_frontend D11_shapes_first_and_a_number D12_guard_texts
# Part ABC (tests and one page only), after part D: part D's steps as above, then
#       ABC1_new_test_modules ABC2_helpers ABC3_page ABC4_given_frames_and_exactness
#   (part D is committed as 8293413d: BASE=8293413d TREE=<dir> ./remake.sh ABC1_new_test_modules ABC2_helpers ABC3_page \
#       ABC4_given_frames_and_exactness).
# The archive holds t3toolbox, tests, docs, examples, README.md, pyproject.toml and CHANGELOG.md (docs/release_notes.md
# includes ../CHANGELOG.md, so a Sphinx build of the copy needs it).
set -e
B=$(cd $(dirname $0) && pwd)
S=${TREE:?remake.sh: give the scratch tree, TREE=DIR (it is deleted and remade)}
REV=${BASE:?remake.sh: give the commit, BASE=REV}
R=/home/nick/repos/T3Toolbox
rm -rf "${S:?}" && mkdir -p "$S"
git -C $R archive $REV t3toolbox tests docs examples README.md pyproject.toml CHANGELOG.md | tar -x -C "$S"
find "$S" -name __pycache__ -prune -exec rm -rf {} +
cd $B
for k in "$@"; do python3 -B step$k.py "$S"; done
