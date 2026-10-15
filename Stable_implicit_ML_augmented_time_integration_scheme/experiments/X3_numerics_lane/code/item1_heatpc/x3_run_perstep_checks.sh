#!/bin/bash
# Laptop runner of the pending per-step logging checks (WSL: bash x3_run_perstep_checks.sh > out/perstep/logs/runner.out).
# coordinator rule 2026-10-15: start only if MemAvailable >= peak (3.6 GB) + 1.5 GB; list = the last batch run (identity pair), earlier batch: run/split checks, retry every 2 min; MemoryMax cap;
# the script name x3_check_perstep.py is on the command line (exec -a removed: it broke venv prefix detection)
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X3_numerics_lane/code/item1_heatpc
export PYTHONPATH=/mnt/c/Users/mouza/u1reg/stock/src JAX_PLATFORMS=cpu
PY=$HOME/venvs/u1wsl/bin/python
L=out/perstep/logs; mkdir -p $L
freemb() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
# coordinator rule 2026-10-15 ~19:15: never start while an E35 python item is PAUSED (stat T, v3 runner SIGSTOP) or has
# RSS > 4 GB; let it resume and finish first.  Prints the reason, returns 0 = blocked.
e35busy() { ps -eo stat=,rss=,args= | awk '/e35_[A-Za-z0-9_]*\.py/ && !/awk/ { if ($1 ~ /^T/ || $2 > 4194304) b = 1 } END { exit !b }'; }
while read -r args; do
  [ -z "$args" ] && continue
  tag=$(echo $args | tr ' ' '_')
  while e35busy || [ "$(freemb)" -lt 5200 ]; do
    if e35busy; then echo "$(date +%T) WAIT E35 item paused or RSS > 4 GB before $tag"; else echo "$(date +%T) WAIT RAM $(freemb) MB before $tag"; fi
    sleep 120
  done
  echo "$(date +%T) RUN $tag (free $(freemb) MB)"
  ( /usr/bin/time -v systemd-run --user --scope -q -p MemoryMax=4200M nice -n 10 $PY -u -W ignore x3_check_perstep.py $args ) > $L/$tag.log 2>&1
  echo "$(date +%T) END $tag rc=$? peakKB=$(grep 'Maximum resident' $L/$tag.log | awk '{print $NF}')"
done <<'Q'
ids
ids plain
eval
Q
echo ALLDONE
