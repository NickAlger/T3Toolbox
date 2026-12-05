#!/bin/bash
# K6 part T on the floor environment (tttt): the converted test files and test_jax_absent, one at a time, test_dispatch
# last; one log each in gate/floor/.
S=/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/k6_partT
PY=/home/nick/miniconda3/envs/tttt/bin/python
cd /home/nick/repos/T3Toolbox
$PY -c "import sys, numpy, jax; print('floor:', sys.version.split()[0], 'numpy', numpy.__version__, 'jax', jax.__version__)"
for t in tests/test_block_sums.py tests/test_data_preparation.py tests/test_frontend_sampling.py tests/test_jets.py \
         tests/test_sampling_typed.py tests/test_type_laws.py tests/test_jax_absent.py tests/test_optimizers_frontend.py \
         "tests/test_oracle_sweep.py -k TestO2ModelOracleSweep" tests/test_dispatch.py; do
  avail=$(free -m | awk '/^Mem:/ {print $7}')
  if [ "$avail" -lt 2500 ]; then echo "only $avail MB available: stop before $t"; exit 2; fi
  name=$(basename ${t%% *} .py)
  find tests t3toolbox -name __pycache__ -prune -exec rm -rf {} +
  start=$SECONDS
  PYTHONPATH=$PWD $PY -B -m pytest $t -q -p no:cacheprovider > $S/gate/floor/$name.log 2>&1
  echo "$t rc=$? $((SECONDS - start))s: $(tail -1 $S/gate/floor/$name.log)"
done
echo FLOORDONE
