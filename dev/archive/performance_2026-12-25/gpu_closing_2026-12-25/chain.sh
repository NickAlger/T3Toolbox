#!/bin/bash
# The session: M2 and M3, then M1 and M4, on four GPUs as four workers; then M6, which needs all four; then M5.
cd /root/work/gpu_closing; echo $$ > pid_chain
( bash worker.sh 0 queue_m2; bash worker.sh 0 queue_m3 ) & ( bash worker.sh 1 queue_m2; bash worker.sh 1 queue_m3 ) &
( bash worker.sh 2 queue_m3; bash worker.sh 2 queue_m2 ) & ( bash worker.sh 3 queue_m3; bash worker.sh 3 queue_m2 ) &
wait; touch done_23
( LIMIT=3600 bash worker.sh 0 queue_m1; bash worker.sh 0 queue_m4 ) & ( LIMIT=3600 bash worker.sh 1 queue_m1; bash worker.sh 1 queue_m4 ) &
( bash worker.sh 2 queue_m4; LIMIT=3600 bash worker.sh 2 queue_m1 ) & ( bash worker.sh 3 queue_m4; LIMIT=3600 bash worker.sh 3 queue_m1 ) &
wait; touch done_14
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.95 PYTHONPATH=/root/work/T3Toolbox
py=/root/work/venv/bin/python
for n in 4 1; do
  timeout 1500 $py v2_devices.py --kind apply --hessian gauss_newton --W 4194304 --B 65536 --devices $n
  timeout 1500 $py v2_devices.py --kind jets --hessian exact --W 786432 --B 16384 --devices $n --max_newton 4
done > results/logs/v2.txt 2>&1
rm -rf lib_copy; cp -r /root/work/T3Toolbox lib_copy
( cd lib_copy; CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$PWD timeout 1800 $py -m pytest tests/test_samples_on_devices.py -q -p no:cacheprovider -rfEs --tb=short > ../results/devices_test.txt 2>&1 )
touch done_6
for g in 0 1 2 3; do bash worker.sh $g queue_m5 & done; wait
touch done_chain
