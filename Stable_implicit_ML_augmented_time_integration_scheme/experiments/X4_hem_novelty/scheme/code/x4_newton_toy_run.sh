#!/bin/bash
# X4N toy check (JAX CPU, WSL), RAM-gated: peak ~0.35 GB per child (X4 toy record) -> waits for MemAvailable >= 2336 MB
# (peak rounded to 0.8 GB + 1.5 GB) and for no E35 item in PAUSE (last PAUSE/RESUME line of E35 logs/queue.out);
# MemoryMax 1500M on the scope.  Small job (< 500 MB): allowed while an E35 item runs (coordinator rule 2026-10-15).
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/scheme/code
Q=../../../E35_robustness_cost_arms/logs/queue.out
export PYTHONPATH=/mnt/c/Users/mouza/u1reg/stock/src     # JAX-Fluids stock source (as the E35 queue and the X4 toy)
while true; do
  av=$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)
  last=$(grep -E ' (PAUSE|RESUME) ' $Q 2>/dev/null | tail -1 | awk '{print $2}')
  [ "$av" -ge 2336 ] && [ "$last" != "PAUSE" ] && break
  sleep 60
done
echo "$(date +%T) START x4n toy avail=${av}MB e35_last=${last}"
JAX_PLATFORMS=cpu /usr/bin/time -v systemd-run --user --scope -q -p MemoryMax=1500M nice -n 10 \
  $HOME/venvs/u1wsl/bin/python -u x4_newton_toy.py 2>&1
echo "$(date +%T) END rc=$?"
