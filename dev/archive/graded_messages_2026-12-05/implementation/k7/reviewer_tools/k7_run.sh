#!/bin/bash
# K7 reviewer: one single-process pytest run of the uniform-touching test files with the k7_hostile plugin.
# Usage: k7_run.sh TREE OUTPREFIX MODE [SCOPE] [extra pytest args...]
# Writes OUTPREFIX.log (the -rfE summary), OUTPREFIX.<worker>.json (the plugin's records). Needs 4 GB free.
TREE=$1; OUT=$2; MODE=$3; SCOPE=${4:-all}; shift 4
TOOLS=$(cd "$(dirname "$0")" && pwd)
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
FREE=$(free -m | awk '/^Mem:/{print $7}')
if [ "$FREE" -lt 4000 ]; then echo "only $FREE MB available: not starting" >&2; exit 2; fi
cd "$TREE" || exit 2
FILES=${K7_FILES:-$(grep -rlE "from_t3|pack_vectors|PackedVectors|pack_batch|\.pack\(|ut3_orthogonal_representations|t3_to_ut3|UT3Frame|UT3Tangent|UniformTuckerTensorTrain|ut3_|utv_|uniform" tests --include='test_*.py' | grep -v test_dispatch | sort)}
K7H_MODE=$MODE K7H_SCOPE=$SCOPE K7H_OUT=$OUT PYTHONPATH=$TREE:$TOOLS \
  $PY -B -m pytest -p k7_hostile -p no:cacheprovider -q -rfE "$@" $FILES > "$OUT.log" 2>&1
echo "exit $?" >> "$OUT.log"
