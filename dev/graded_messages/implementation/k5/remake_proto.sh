#!/bin/bash
# remake the K5 measuring prototype: remake_proto.sh DIR
set -e
R=/home/nick/repos/T3Toolbox
rm -rf $1; mkdir -p $1
git -C $R archive HEAD t3toolbox tests examples docs pyproject.toml README.md | tar -x -C $1
python3 $R/dev/graded_messages/implementation/k5/proto_edit.py $1
[ "$2" = r1 ] && python3 $R/dev/graded_messages/implementation/k5/proto_edit_r1.py $1
