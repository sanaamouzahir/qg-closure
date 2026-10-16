#!/bin/bash
# X4 +wform toy check (JAX CPU, WSL), RAM-gated: waits until MemAvailable >= 800 MB peak + 1.5 GB, MemoryMax 1500M.
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/scheme/code
while [ "$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)" -lt 2336 ]; do sleep 120; done
echo "$(date +%T) START toy avail=$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)MB"
JAX_PLATFORMS=cpu /usr/bin/time -v systemd-run --user --scope -q -p MemoryMax=1500M nice -n 10 \
  $HOME/venvs/u1wsl/bin/python -u x4e_toy_wform.py 2>&1
echo "$(date +%T) END rc=$?"
