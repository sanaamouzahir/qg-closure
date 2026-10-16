#!/bin/bash
# X4R2 1-D identity cells (numpy/scipy, WSL CPU), RAM-gated: peak < 0.5 GB per cell -> waits for MemAvailable >= 2048 MB
# (peak + 1.5 GB) and for no E35 item in PAUSE; MemoryMax 1000M on the scope; cmdline starts with x4_ (laptop rule).
#   bash x4_rbench1d_v2_run.sh <cell> [<cell> ...]      -> ../checks/x4r2/cell_<cell>.json + .log
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/scheme/code
Q=../../../E35_robustness_cost_arms/logs/queue.out
for c in "$@"; do
  while true; do
    av=$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)
    last=$(grep -E ' (PAUSE|RESUME) ' $Q 2>/dev/null | tail -1 | awk '{print $2}')
    e35=$(pgrep -f 'e35_' | head -1)            # a PAUSE line binds only while an E35 process is alive (stale after a WSL restart)
    [ "$av" -ge 2048 ] && { [ "$last" != "PAUSE" ] || [ -z "$e35" ]; } && break
    sleep 60
  done
  echo "$(date +%T) START x4r2 cell $c avail=${av}MB e35_last=${last} e35_pid=${e35:-none}"
  /usr/bin/time -v systemd-run --user --scope -q -p MemoryMax=1000M nice -n 10 \
    $HOME/venvs/u1wsl/bin/python -I -u x4_rbench1d_v2.py "$c" ../checks/x4r2/cell_$c.json > ../checks/x4r2/cell_$c.log 2>&1
  echo "$(date +%T) END cell $c rc=$? (log ../checks/x4r2/cell_$c.log)"
done
