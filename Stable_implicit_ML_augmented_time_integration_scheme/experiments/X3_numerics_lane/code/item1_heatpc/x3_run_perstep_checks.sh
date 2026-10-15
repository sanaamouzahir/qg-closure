#!/bin/bash
# Laptop runner of the pending per-step logging checks (WSL: bash x3_run_perstep_checks.sh > out/perstep/logs/runner.out).
# coordinator rule 2026-10-15: start only if MemAvailable >= peak (3.6 GB) + 1.5 GB, retry every 2 min; MemoryMax cap;
# command line starts with x3_ (visible to the queue runners' filters)
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X3_numerics_lane/code/item1_heatpc
export PYTHONPATH=/mnt/c/Users/mouza/u1reg/stock/src JAX_PLATFORMS=cpu
PY=$HOME/venvs/u1wsl/bin/python
L=out/perstep/logs; mkdir -p $L
freemb() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
while read -r args; do
  [ -z "$args" ] && continue
  tag=$(echo $args | tr ' ' '_')
  while [ "$(freemb)" -lt 5200 ]; do echo "$(date +%T) WAIT RAM $(freemb) MB before $tag"; sleep 120; done
  echo "$(date +%T) RUN $tag (free $(freemb) MB)"
  ( /usr/bin/time -v systemd-run --user --scope -q -p MemoryMax=4200M nice -n 10 bash -c "exec -a x3_check_perstep $PY -u -W ignore x3_check_perstep.py $args" ) > $L/$tag.log 2>&1
  echo "$(date +%T) END $tag rc=$? peakKB=$(grep 'Maximum resident' $L/$tag.log | awk '{print $NF}')"
done <<'Q'
run mgpc off
run mgpc on
run mgpc on count
split none on
split pslog on
split pslog on count
split mgpc on count
eval
Q
echo ALLDONE
