#!/bin/bash
# K4: the prototype (or the base tree) outside the suite: module doctests, each page, every example.
#   proto_outside.sh TREE OUTDIR     (TREE: a scratch copy with t3toolbox/ examples/ docs/; OUTDIR: logs + status)
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
P=$(realpath $1); O=$(realpath $2); mkdir -p $O; : > $O/status
cd $P
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P $PY -B -m pytest --doctest-modules t3toolbox -q -n 2 -p no:cacheprovider > $O/modules.log 2>&1; echo "modules $?" >> $O/status
cd $P/docs
for f in getting_started.rst *.md contributor/*.md; do
  [ "$f" = contributor/doctest_style.md ] && continue
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P $PY -B -m doctest $f > $O/page_$(echo $f | tr / _).log 2>&1; echo "page $f $?" >> $O/status
done
cd $P
for e in examples/*.py; do
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P timeout 900 $PY -B $e > $O/ex_$(basename $e).log 2>&1; echo "example $e $?" >> $O/status
done
echo DONE >> $O/status
