#!/bin/bash
# X4 E-form audit, laptop WSL runner (coordinator RAM rule: MemAvailable >= peak + 1.5 GB, MemoryMax cap, x4_ name).
# usage: bash x4_eform_run.sh <grid> <peakMB> <capMB> [M ...]
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/scheme/code
G=$1; PK=$2; CAP=$3; shift 3
need=$((PK + 1536))
avail=$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)
if [ "$avail" -lt "$need" ]; then echo "REFUSE: MemAvailable ${avail} MB < ${need} MB"; exit 2; fi
echo "$(date +%T) START grid=$G avail=${avail}MB cap=${CAP}MB"
X4_GRID=$G /usr/bin/time -v systemd-run --user --scope -q -p MemoryMax=${CAP}M nice -n 10 \
  $HOME/venvs/u1wsl/bin/python -u x4_eform_state.py "$@" 2>&1
echo "$(date +%T) END rc=$?"
