#!/bin/bash
# run_examples.sh: the six examples that call the converter, each on part A's tree then part T's (one at a time),
# outputs in work/examples/<name>.{A,T}.out; then a diff of each pair (a line differing only in its numbers followed by
# "s" or "seconds" is a timing line). Stops if under 2.5 GB is available.
S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partT
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
mkdir -p $S/work/examples
for name in fit_hilbert_from_apply_derivatives fit_hilbert_from_apply_derivatives_flat \
            fit_hilbert_from_apply_derivatives_topt fit_hilbert_uniform_probe_derivatives_newton_cg \
            fit_probe_display fit_shared_factors_jetted_probes; do
  for side in A T; do
    avail=$(free -m | awk '/^Mem:/ {print $7}')
    if [ "$avail" -lt 2500 ]; then echo "only $avail MB available: stop"; exit 2; fi
    cd $S/$side
    start=$SECONDS
    PYTHONPATH=$S/$side MPLBACKEND=Agg timeout 1200 $PY -B examples/$name.py > $S/work/examples/$name.$side.out 2>&1
    echo "$name $side rc=$? $((SECONDS - start))s"
  done
  if cmp -s $S/work/examples/$name.A.out $S/work/examples/$name.T.out; then echo "$name: byte for byte"
  else echo "$name: differs:"; diff $S/work/examples/$name.A.out $S/work/examples/$name.T.out | head -20; fi
done
echo ALLDONE
