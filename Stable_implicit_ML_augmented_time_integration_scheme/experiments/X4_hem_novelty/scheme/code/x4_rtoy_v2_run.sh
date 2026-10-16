#!/bin/bash
# X4R2 toy check (v2) (JAX CPU, WSL), RAM-gated like x4_newton_toy_run.sh: peak ~0.4 GB per child -> waits for MemAvailable
# >= 2336 MB and for no E35 item in PAUSE; MemoryMax 1500M on the scope.
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/scheme/code
Q=../../../E35_robustness_cost_arms/logs/queue.out
export PYTHONPATH=/mnt/c/Users/mouza/u1reg/stock/src     # JAX-Fluids stock source (as the E35 queue and the X4 toys)
while true; do
  av=$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)
  last=$(grep -E ' (PAUSE|RESUME) ' $Q 2>/dev/null | tail -1 | awk '{print $2}')
  e35=$(pgrep -f 'e35_' | head -1)              # a PAUSE line binds only while an E35 process is alive
  [ "$av" -ge 2336 ] && { [ "$last" != "PAUSE" ] || [ -z "$e35" ]; } && break
  sleep 60
done
echo "$(date +%T) START x4r2 toy avail=${av}MB e35_last=${last}"
JAX_PLATFORMS=cpu /usr/bin/time -v systemd-run --user --scope -q -p MemoryMax=1500M nice -n 10 \
  $HOME/venvs/u1wsl/bin/python -u x4_rtoy_v2.py "$@" 2>&1
echo "$(date +%T) END rc=$?"
