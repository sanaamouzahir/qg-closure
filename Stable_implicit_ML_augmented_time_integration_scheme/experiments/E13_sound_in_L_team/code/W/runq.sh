#!/usr/bin/env bash
# PART_W queue runner: repeatedly takes ONE heavy3 slot (tag W_batch) and runs batch_inner.sh until every queue line is done.
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
Q=$E13/code/W/queue.txt; D=$E13/results/W/queue_done.txt
touch "$D"
while true; do
  n=0; left=0
  while IFS= read -r line; do n=$((n+1)); [ -z "$line" ] && continue; grep -qxF "$n:$line" "$D" || left=$((left+1)); done < "$Q"
  if [ $left -eq 0 ]; then sleep 60; [ -f $E13/code/W/STOP ] && exit 0; continue; fi
  bash $E13/code/tools/heavy3.sh W_batch bash $E13/code/W/batch_inner.sh
  sleep 5
done
