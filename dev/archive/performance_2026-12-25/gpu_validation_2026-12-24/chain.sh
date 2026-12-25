#!/bin/bash
# After V1: the other GPUs help with the ledger; then, with every GPU free, the runs that need all four; then V3.
cd /root/work/gpu_validation
echo $$ > pid_chain
for g in 1 2 3; do ( until [ -e done_queue_v1_$g ]; do sleep 5; done; bash worker.sh $g queue_v4 ) & done
wait; until [ -e done_queue_v4_0 ]; do sleep 5; done
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95 PYTHONPATH=/root/work/T3Toolbox
py=/root/work/venv/bin/python
for n in 4 1; do
  timeout 1500 $py v2_devices.py --kind apply --hessian gauss_newton --W 4194304 --B 65536 --devices $n
  timeout 1500 $py v2_devices.py --kind jets --hessian exact --W 786432 --B 16384 --devices $n --max_newton 4
done > log_v2.txt 2>&1
timeout 1500 $py v2_awkward.py > results/v2_awkward.txt 2>&1
bash v0_tests.sh 0,1,2,3 samples_on_devices
unset XLA_PYTHON_CLIENT_MEM_FRACTION
cat > queue_v3 <<'Q'
python v3_first_pairs.py --hessian exact --layout ragged --W 32768
python v3_first_pairs.py --hessian gauss_newton --layout ragged --W 32768
python v3_first_pairs.py --hessian exact --layout uniform --W 32768
python v3_first_pairs.py --kind apply --hessian exact --layout ragged --W 65536
python v3_first_pairs.py --hessian exact --layout ragged --W 65536 --chunk 8192
python v1_chunks.py --W 524288
python v1_chunks.py --hessian exact --W 524288
python v1_chunks.py --kind jets --hessian exact --W 131072
python v1_chunks.py --kind jets --hessian exact --layout uniform --W 131072
python v1_chunks.py --layout uniform --W 524288
Q
for g in 0 1 2 3; do bash worker.sh $g queue_v3 & done; wait
touch done_chain
