#!/bin/bash
# L1 laptop queue v2 (incident 2026-10-12 17:15): records its own PID and every child's PID in results/queue.log at
# launch; stop it ONLY by those PIDs.  Runs code/queue.txt lines one at a time; done lines -> queue.done.
cd "$(dirname "$0")"
export PYTHONPATH="C:\Users\mouza\u1reg\stock\src"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
touch queue.done
echo "$(date +%FT%T) queue2 start bash_pid=$$ winpid=$(cat /proc/$$/winpid 2>/dev/null)" >> ../results/queue.log
while true; do
  [ -e STOP ] && { echo "$(date +%FT%T) STOP file: queue2 exits" >> ../results/queue.log; break; }
  line=$(grep -vxF -f queue.done queue.txt | grep -v '^#' | grep -v '^$' | head -1)
  [ -z "$line" ] && break
  tag=$(echo "$line" | tr ' ' '_')
  $PY -W ignore $line > ../results/logs/$tag.out 2>&1 &
  cpid=$!
  echo "$(date +%FT%T) start $line child_bash_pid=$cpid winpid=$(cat /proc/$cpid/winpid 2>/dev/null)" >> ../results/queue.log
  wait $cpid; rc=$?
  echo "$(date +%FT%T) end rc=$rc $line" >> ../results/queue.log
  echo "$line" >> queue.done
done
echo "$(date +%FT%T) queue empty" >> ../results/queue.log
