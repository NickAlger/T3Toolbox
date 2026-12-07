#!/bin/bash
# usage: run_suite.sh LABEL WORKERS "EXTRA PYTEST ARGS" ; sequential use only; watchdog at 1.5 GB available
S=/tmp/claude-1000/s/785933023547/scratchpad/speed
P=/home/nick/miniconda3/envs/t3toolbox/bin/python
R=$S/final_results.txt; label=$1; n=$2; extra=$3; tag=$(echo "$label" | tr -c 'a-zA-Z0-9' '_')
cd /home/nick/repos/T3Toolbox; export PYTHONPATH=$PWD:$S
echo "== $label" >> $R; : > $S/mem_$tag.txt
$P -m pytest tests/ -q -p no:cacheprovider -n $n $extra --junitxml=$S/junit_$tag.xml > $S/suite_$tag.log 2>&1 &
pid=$!; start=$(date +%s); minav=999999; killed=0
while kill -0 $pid 2>/dev/null; do
  av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo); [ $av -lt $minav ] && minav=$av
  echo "$(( $(date +%s) - start )) $av $(ps -o rss= --ppid $pid | awk '{printf "%d ", $1/1024}')" >> $S/mem_$tag.txt
  if [ $av -lt 1500 ]; then pkill -P $pid; kill $pid; killed=1; fi
  sleep 5
done
echo "  wall $(( $(date +%s) - start )) s; least memory available $minav MB; stopped by watchdog: $killed" >> $R
echo "  $(tail -1 $S/suite_$tag.log | cut -c1-110)" >> $R
echo "  largest worker: $(awk '{for (i=3;i<=NF;i++) if ($i>m) m=$i} END {print m}' $S/mem_$tag.txt) MB; workers together at peak: $(awk '{s=0; for (i=3;i<=NF;i++) s+=$i; if (s>m) m=s} END {print m}' $S/mem_$tag.txt) MB" >> $R
