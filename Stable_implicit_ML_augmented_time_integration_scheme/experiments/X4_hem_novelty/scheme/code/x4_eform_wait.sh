#!/bin/bash
# X4 E-form audit: RAM-gated queue (retry every 2 min until MemAvailable >= peak + 1.5 GB), then x4_eform_run.sh.
cd /mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X4_hem_novelty/scheme/code
L=../eform/logs; mkdir -p $L
while read -r G PK CAP MS; do
  [ -z "$G" ] && continue
  need=$((PK + 1536))
  while [ "$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo)" -lt "$need" ]; do sleep 120; done
  bash x4_eform_run.sh $G $PK $CAP $MS > $L/x4_eform_g${G}.log 2>&1
  echo "$(date +%T) grid $G rc=$? $(grep 'Maximum resident' $L/x4_eform_g${G}.log)"
done <<'Q'
32 300 900 2600
128 1700 2400 2600 1000 450
Q
echo ALLDONE
