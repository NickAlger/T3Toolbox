#!/bin/bash
cd /root/work/gpu_validation; echo $$ > pid_last
until [ -e done_chain ]; do sleep 5; done
cat > queue_last <<'Q'
python v4_names.py --layout ragged --chunk 0
python v4_names.py --layout ragged --chunk 20000
python v4_names.py --layout uniform --chunk 0
python v4_names.py --layout uniform --chunk 20000
python repro_device_put.py
python v1_chunks.py --kind jets --W 4096 --least 1
Q
for g in 0 1 2 3; do bash worker.sh $g queue_last & done; wait; touch done_last
