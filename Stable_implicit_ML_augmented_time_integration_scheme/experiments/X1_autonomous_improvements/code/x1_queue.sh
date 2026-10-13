#!/bin/bash
# X1 laptop queue (gated, coordinator orders 2026-10-12 ~21:40 and 2026-10-13: 1.5 GB start / 0.75 GB yield): an entry STARTS only when no L1 or L-A python process
# is running AND free RAM >= 1.5 GB; while an entry runs, if an L1 / L-A python process appears or free RAM drops below
# 0.75 GB, the X1 cell is killed (only its own PIDs) and stays queued (it restarts from scratch later).  Skips recorded
# entries and '#' lines; re-reads code/queue.txt after every entry.  Below-normal priority, cores 10-13 (x1_run.py).
cd "$(dirname "$0")"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
others() {   # number of L1 / L-A python processes (by command line: their code folders / script names)
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -match 'l1_|L1_continuous|LA_acoustic|a1_arnoldi|a1_states|a1_symbols|a1_smoke|a2_march|a5_' }).Count" | tr -d '\r'
}
freemb() {
  powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'
}
while true; do
  next=""
  while read -r line; do
    e=$(echo "$line" | sed 's/#.*//' | tr -d '[:space:]')
    [ -z "$e" ] && continue
    [ -e "../results/entries/$e.json" ] && continue
    grep -qx "$e" queue.failed 2>/dev/null && continue
    next=$e; break
  done < queue.txt
  [ -z "$next" ] && { echo "$(date +%FT%T) QUEUE EMPTY"; exit 0; }
  while true; do
    o=$(others); f=$(freemb)
    [ "$o" = "0" ] && [ "$f" -ge 1536 ] && break
    echo "$(date +%FT%T) WAIT (L1/L-A python procs: $o, free RAM: $f MB)"
    sleep 300
  done
  echo "$(date +%FT%T) RUN $next"
  $PY -W ignore x1_run.py "$next" > "../logs/$next.out" 2>&1 &
  pid=$!
  yielded=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    o=$(others); f=$(freemb)
    if [ "$o" != "0" ] || [ "$f" -lt 768 ]; then
      wp=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*x1_run.py $next*' }).ProcessId" | tr -d '\r')
      for p in $wp; do powershell -NoProfile -Command "Stop-Process -Id $p -Force" 2>/dev/null; done
      kill $pid 2>/dev/null
      echo "$(date +%FT%T) YIELD $next (L1/L-A procs: $o, free RAM: $f MB): killed own PIDs $wp; stays queued"
      yielded=1
      break
    fi
  done
  wait $pid 2>/dev/null
  rc=$?
  [ $yielded -eq 1 ] && continue
  echo "$(date +%FT%T) END $next rc=$rc"
  [ $rc -ne 0 ] && echo "$next" >> queue.failed
done
