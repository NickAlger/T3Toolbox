#!/bin/bash
# The jump between B = 16384 and 32768 with jets: is it XLA's dot merger?  The ladder again with the merger off.
cd /root/work/gpu_validation; echo $$ > pid_last2
until [ -e done_last ]; do sleep 5; done
export XLA_FLAGS=--xla_gpu_dot_merger_threshold_mb=0
cat > queue_flag <<'Q'
python v1_chunks.py --kind jets --hessian exact --W 65536
python v1_chunks.py --kind jets --hessian exact --layout uniform --W 65536
python v1_chunks.py --kind jets --W 65536
Q
bash worker.sh 1 queue_flag & bash worker.sh 2 queue_flag & bash worker.sh 3 queue_flag &
unset XLA_FLAGS
echo "python v1_chunks.py --kind jets --W 65536" > queue_noflag; bash worker.sh 0 queue_noflag &
wait; touch done_last2
