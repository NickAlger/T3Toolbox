#!/bin/bash
# remake the K5 measuring prototype: remake_proto.sh DIR [r1|r2]   (r2 implies r1)
set -e
R=/home/nick/repos/T3Toolbox
K=$R/dev/graded_messages/implementation/k5
rm -rf $1; mkdir -p $1
git -C $R archive HEAD t3toolbox tests examples docs pyproject.toml README.md | tar -x -C $1
python3 $K/proto_edit.py $1
if [ "$2" = r1 ] || [ "$2" = r2 ]; then python3 $K/proto_edit_r1.py $1; fi
if [ "$2" = r2 ]; then python3 $K/proto_edit_r2.py $1; fi
