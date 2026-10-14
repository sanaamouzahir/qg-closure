#!/bin/bash
# L-O1 laptop queue runner (for the Sonnet launcher).  Items: code/queue_LO1.txt ('<est_gb> <tag> <script> <args>').
# Gate before an item STARTS: no other study's python running (L1 / L-A / X1 / E-lane scripts, matched by script-name
# prefix in the command line; L-O1's own lo1_* never counts) AND free RAM >= max(1.5 GB, the item's estimate).  While
# the gate is closed the runner waits (polls every 5 min).  It NEVER stops or kills any process, its own included: once
# an item has started it runs to the end.
# Skip-if-done: a line '<tag> rc=0' in code/queue_LO1.done; rc != 0 -> queue_LO1.failed (not retried); a failed chk_*
# item stops the queue (report to the code lane).  Every script is also resumable per M inside its result json.
# Stop the queue between items: create code/STOP_LO1.
# Start DETACHED (parent PID 1), from experiments/LO1_AM2_origin:
#   (nohup bash code/lo1_queue.sh >> logs/queue.log 2>&1 &)
cd "$(dirname "$0")"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
export PYTHONPATH='C:\Users\mouza\u1reg\stock\src'
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
unset LO1_RES
others() {
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { (\$_.CommandLine -notmatch 'lo1_') -and (\$_.CommandLine -match '(?<![A-Za-z0-9])(l1_|a1_|a2_|a5_|x1_|e\d\d?_|o1_|o2_|p_hermite|p_quartic|p_real|t\d_|c1_|m9_|u1_|s_stage|k_comp|gm_)[A-Za-z0-9_]*\.py') }).Count" | tr -d '\r'
}
freemb() {
  powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'
}
mkdir -p ../logs
echo "$(date +%FT%T) QUEUE START pid=$$ ppid=$PPID"
while true; do
  [ -e STOP_LO1 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  next=""
  while read -r est tag args; do
    case "$est" in ''|\#*) continue;; esac
    grep -q "^$tag rc=0" queue_LO1.done 2>/dev/null && continue
    grep -qx "$tag" queue_LO1.failed 2>/dev/null && continue
    next="$tag"; nest="$est"; nargs="$args"; break
  done < queue_LO1.txt
  [ -z "$next" ] && { echo "$(date +%FT%T) QUEUE EMPTY"; exit 0; }
  need=$(awk -v e="$nest" 'BEGIN{x=e*1024; if (x<1536) x=1536; printf "%d", x}')
  while true; do
    o=$(others); f=$(freemb)
    [ "$o" = "0" ] && [ "$f" -ge "$need" ] && break
    echo "$(date +%FT%T) WAIT $next (other studies' python procs: $o, free RAM: $f MB, need $need MB)"
    sleep 300
    [ -e STOP_LO1 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  done
  echo "$(date +%FT%T) RUN $next ($nargs)"
  $PY -u -W ignore $nargs --lo1tag "$next" > "../logs/$next.out" 2>&1
  rc=$?
  echo "$(date +%FT%T) END $next rc=$rc"
  echo "$next rc=$rc" >> queue_LO1.done
  if [ $rc -ne 0 ]; then
    echo "$next" >> queue_LO1.failed
    case "$next" in chk_*) echo "$(date +%FT%T) STOP: gate check $next failed (rc=$rc) - report to the code lane, run nothing else"; exit 2;; esac
  fi
done
