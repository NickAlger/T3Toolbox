#!/bin/bash
# V0: the settings' own tests with jax on a GPU.  bash v0_tests.sh GPUS(e.g. 0 or 0,1)  -> results/v0_<gpus>.txt
cd /root/work/gpu_validation/lib_copy
export CUDA_VISIBLE_DEVICES=$1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$PWD
for t in ${2:-samples_in_sequence plan sampling_first_pairs sampling_settings plan_within samples_on_devices reduced_float32}; do
  echo "== $t"; /root/work/venv/bin/python -m pytest tests/test_$t.py -q -p no:cacheprovider -rfEs --tb=short --durations=3 2>&1 | tail -80
done > ../results/v0_$1.txt
touch ../done_v0_$1
