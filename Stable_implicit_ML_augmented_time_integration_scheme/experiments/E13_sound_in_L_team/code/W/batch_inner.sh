#!/usr/bin/env bash
# PART_W batch: runs undone items of code/W/queue.txt (keyed "<lineno>:<line>" in results/W/queue_done.txt) inside ONE
# heavy3 slot, until BATCH_S seconds have elapsed (checked between items).  Per-item timeout = TMAX_S.
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
Q=$E13/code/W/queue.txt; D=$E13/results/W/queue_done.txt; LOGQ=$E13/results/W/queue.log
BATCH_S=${BATCH_S:-2700}; TMAX_S=${TMAX_S:-2000}
touch "$D"; t0=$(date +%s)
cd $E13/code/W
n=0
while IFS= read -r line; do
  n=$((n+1)); [ -z "$line" ] && continue
  grep -qxF "$n:$line" "$D" && continue
  [ $(( $(date +%s) - t0 )) -gt $BATCH_S ] && break
  tag=${line%% *}; cmd=${line#* }
  echo "$(date +%FT%T) start $n $line" >> "$LOGQ"
  if [ "${cmd%% *}" = "env" ]; then timeout $TMAX_S $cmd > $E13/results/W/log_$tag.txt 2>&1; else timeout $TMAX_S /c/Users/mouza/u1venv/Scripts/python.exe $cmd > $E13/results/W/log_$tag.txt 2>&1; fi
  rc=$?
  echo "$(date +%FT%T) end $n rc=$rc $tag" >> "$LOGQ"
  echo "$n:$line" >> "$D"
done < "$Q"
