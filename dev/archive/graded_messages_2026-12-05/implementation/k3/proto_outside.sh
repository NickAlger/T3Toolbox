#!/bin/bash
# the prototype outside the suite: module doctests, the quickstart, each page, the entries example and the other 13
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
P=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/proto
R=/home/nick/repos/T3Toolbox
cd $P
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P $PY -B -m pytest --doctest-modules t3toolbox -q -n 2 -p no:cacheprovider > /tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/out_modules.log 2>&1; echo "modules $?" > /tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/outside.status
cd $R/docs
for f in getting_started.rst *.md contributor/*.md; do
  [ "$f" = contributor/doctest_style.md ] && continue
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P $PY -B -m doctest $f > /tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/page_$(echo $f | tr / _).log 2>&1; echo "page $f $?" >> /tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/outside.status
done
cd $P
for e in examples/*.py; do
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P timeout 900 $PY -B $e > /tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/ex_$(basename $e).log 2>&1; echo "example $e $?" >> /tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/outside.status
done
echo DONE >> /tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k3_implementer/outside.status
