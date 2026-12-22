#!/bin/bash
# K5, third reviewer: the frozen copy of a tree's library as the package t3toolbox_T (for r3_dual.py).
#   r3_mkT.sh TREE OUTDIR    -> OUTDIR/t3toolbox_T (only the import lines are renamed, so the messages are untouched)
set -e
rm -rf "$2/t3toolbox_T" && mkdir -p "$2" && cp -r "$1/t3toolbox" "$2/t3toolbox_T"
find "$2/t3toolbox_T" -name __pycache__ -prune -exec rm -rf {} +
find "$2/t3toolbox_T" -name "*.py" -exec sed -i -E 's/^(\s*)(import|from) t3toolbox(\.|\s)/\1\2 t3toolbox_T\3/' {} +
if grep -rqE "^\s*(import|from) t3toolbox[^_]" "$2/t3toolbox_T"; then echo "an import left unrenamed"; exit 1; fi
echo "made $2/t3toolbox_T"
