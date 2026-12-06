#!/usr/bin/env bash
# K7 revision 1: a scratch tree with the design's prototypes: the library edits (proto_lib.py PARTS), the plugin
# installed from conftest.py, the plugin's test and the meta-test copied into tests/.
#   install_proto.sh BASE TREE [PARTS]      (PARTS for proto_lib.py; 'none' for the library unchanged)
set -eu
BASE=$1; TREE=$2; PARTS=${3:-G1,F14,F5,F6,S4,G3}
HERE="$(cd "$(dirname "$0")" && pwd)"
rm -rf "$TREE"; cp -r "$BASE" "$TREE"
[ "$PARTS" = none ] || /home/nick/miniconda3/envs/t3toolbox/bin/python -B "$HERE/proto_lib.py" "$TREE" "$PARTS"
cp "$HERE/proto/_hostile_padding.py" "$HERE/proto/test_hostile_padding.py" "$HERE/proto/test_junk_coverage.py" \
   "$TREE/tests/"
cat >> "$TREE/tests/conftest.py" <<'PY'

import _hostile_padding                                              # noqa: E402  (after the guard above)
from _hostile_padding import pytest_runtest_setup, pytest_report_header   # noqa: E402,F401

_hostile_padding.install()
PY
