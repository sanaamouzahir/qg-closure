#!/bin/bash
# L1 laptop queue: runs code/queue.txt lines (python args) one at a time; done lines go to queue.done.  Own PIDs only.
cd "$(dirname "$0")"
export PYTHONPATH="C:\Users\mouza\u1reg\stock\src"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
touch queue.done
while true; do
  line=$(grep -vxF -f queue.done queue.txt | grep -v '^#' | grep -v '^$' | head -1)
  [ -z "$line" ] && break
  tag=$(echo "$line" | tr ' ' '_')
  echo "$(date +%FT%T) start $line" >> ../results/queue.log
  $PY -W ignore $line > ../results/logs/$tag.out 2>&1
  echo "$(date +%FT%T) end rc=$? $line" >> ../results/queue.log
  echo "$line" >> queue.done
done
echo "$(date +%FT%T) queue empty" >> ../results/queue.log
