#!/bin/bash
# sanity of engine_dense_pins.py: each mutant of the OLD engine (a scratch copy) must make it fail
S=${SCRATCH:?set SCRATCH to a folder holding tree/ (a git archive of the base)}
PY=/home/nick/miniconda3/envs/t3toolbox/bin/python
H=/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k1/reviewer_tools/engine_dense_pins.py
mut() {  # name file old new [harness args]: the harness must FAIL on each (run on a tree before part 2)
  local name="$1"
  rm -rf $S/mut; mkdir -p $S/mut; cp -r $S/tree/t3toolbox $S/mut/
  $PY - "$S/mut/t3toolbox/backend/$2" "$3" "$4" <<'PY'
import sys
p, a, b = sys.argv[1:4]
s = open(p).read(); assert s.count(a) == 1, ('not unique', a); open(p, 'w').write(s.replace(a, b))
PY
  shift 4
  echo "== $name: $(cd $S && PYTHONPATH=$S/mut $PY -B $H --api old "$@" 2>&1 | tail -1)"
}
mut "M1 omega unsquared" jets.py "    return omega_X * omega_X" "    return omega_X"
mut "M2 weight after the flip" sampling_steps.py "jets._flipped(jets.data_metric(array, omega, None), lens.P)" "jets.data_metric(jets._flipped(array, lens.P), omega, None)"
mut "M3 y not masked (uniform)" sampling_variables.py "'y': (('N', None),), 'weight'" "'y': (), 'weight'" --layout uniform
mut "M4 weight not masked (uniform)" sampling_variables.py "'y': (('N', None),), 'weight': (('N', None),)," "'y': (('N', None),), 'weight': ()," --layout uniform --kind probe
mut "M5 _with_K skipped" sampling_steps.py "    if weight is None or lens.K == 0:" "    if True:"
mut "M6 sum over W kept for keep_W? (blocks of g at sample 0 only)" sampling_steps.py "        weighted = jets.data_metric(array, omega, None)" "        weighted = jets.data_metric(array, None if omega is None else omega[..., :1] if omega.shape[-1] > 1 else omega, None)"
rm -rf $S/mut
