#!/usr/bin/env bash
# PART_A batch: runs queue items directly (caller holds the heavy3 slot) until the queue is empty or BATCH_S elapsed.
E13="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$E13/code/A"
t0=$(date +%s); BATCH_S=${BATCH_S:-9000}
while [ $(( $(date +%s) - t0 )) -lt $BATCH_S ]; do
  line=$(grep -vxF -f queue.done queue.txt | grep -v '^#' | grep -v '^$' | head -1)
  [ -z "$line" ] && break
  set -- $line; tag=$1; shift
  echo "$(date +%FT%T) start $line" >> "$E13/logs/A_queue.log"
  /c/Users/mouza/u1venv/Scripts/python.exe "$@" > "$E13/logs/A_$tag.log" 2>&1
  echo "$(date +%FT%T) end rc=$? $line" >> "$E13/logs/A_queue.log"
  echo "$line" >> queue.done
done
