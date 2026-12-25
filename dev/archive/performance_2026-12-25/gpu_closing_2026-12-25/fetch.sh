#!/bin/bash
# bash fetch.sh HOST PORT KEY : the raw results from the machine
cd "$(dirname "$0")"; ssh -p $2 -i $3 $1 'cd /root/work/gpu_closing/results && tar cz --exclude=yesterday .' | tar xz --no-same-owner -C results
