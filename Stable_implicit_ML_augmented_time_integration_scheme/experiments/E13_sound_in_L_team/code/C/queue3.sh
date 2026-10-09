#!/usr/bin/env bash
# PART_C job queue: runs the lines of results/C/queue.txt one at a time through the team semaphore (one slot max).
# Line format: <tag> <script.py> <args...>   (script path relative to code/C).  Done lines -> results/C/queue_done.txt.
# Stops when results/C/queue.STOP exists, or after 20 min with nothing pending.
E13="$(cd "$(dirname "$0")/../.." && pwd)"
Q="$E13/results/C/queue.txt"; D="$E13/results/C/queue_done.txt"; touch "$Q" "$D"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
idle=0
while [ ! -e "$E13/results/C/queue.STOP" ]; do
  line=""
  n=0
  while IFS= read -r l; do
    n=$((n+1)); [ -z "$l" ] && continue
    if ! grep -qxF "$n:$l" "$D"; then line="$l"; break; fi
  done < "$Q"
  if [ -z "$line" ]; then idle=$((idle+1)); [ $idle -gt 40 ] && break; sleep 30; continue; fi
  idle=0
  tag=$(echo "$line" | cut -d' ' -f1); rest=$(echo "$line" | cut -d' ' -f2-)
  echo "$(date +%FT%T) start $n $line" >> "$E13/results/C/queue.log"
  ( cd "$E13/code/C" && bash "$E13/code/tools/heavy3.sh" "C_$tag" $PY $rest > "$E13/results/C/log_$tag.txt" 2>&1 )
  echo "$(date +%FT%T) end $n rc=$? $line" >> "$E13/results/C/queue.log"
  echo "$n:$line" >> "$D"
done
echo "$(date +%FT%T) queue exit" >> "$E13/results/C/queue.log"
