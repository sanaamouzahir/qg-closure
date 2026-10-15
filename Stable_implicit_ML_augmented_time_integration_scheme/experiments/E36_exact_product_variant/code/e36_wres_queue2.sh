#!/bin/bash
# WRES laptop queue (Opus code lane).  Items: code/queue_lap_WRES.txt ('<est_gb> <tag> <script> <args>').
# An item STARTS only when free RAM >= max(2 GB, its estimate) AND no other e36_wres_lap.py process is alive
# (checked every 5 min; the estimate is re-read at every check).  v2: no longer waits for the E36 1b laptop queue.  It NEVER stops or kills any process.
# Done = '<tag> rc=<rc>' in code/queue_lap_WRES.done; rc != 0 -> code/queue_lap_WRES.failed (not retried; the queue
# continues, eval reports).  Stop between items: touch code/STOP_WRESLAP2.
cd "$(dirname "$0")"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
export PYTHONPATH='C:\Users\mouza\u1reg\stock\src'
others() {
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -match 'e36_wres_lap\.py' }).Count" | tr -d '\r'
}
freemb() {
  powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'
}
mkdir -p ../logs/wres ../results/checks/wres
while true; do
  [ -e STOP_WRESLAP2 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  next=""
  while read -r est tag args; do
    case "$est" in ''|\#*) continue;; esac
    grep -q "^$tag rc=" queue_lap_WRES.done 2>/dev/null && continue
    next="$tag"; nest="$est"; nargs="$args"; break
  done < queue_lap_WRES.txt
  [ -z "$next" ] && { echo "$(date +%FT%T) QUEUE EMPTY"; exit 0; }
  need=$(awk -v e="$nest" 'BEGIN{x=e*1024; if (x<2048) x=2048; printf "%d", x}')
  while true; do
    nest=$(awk -v t="$next" '$2==t{print $1}' queue_lap_WRES.txt); need=$(awk -v e="$nest" 'BEGIN{x=e*1024; if (x<2048) x=2048; printf "%d", x}')
    o=$(others); f=$(freemb)
    [ "$o" = "0" ] && [ "$f" -ge "$need" ] && break
    echo "$(date +%FT%T) WAIT $next (WRES python procs: $o, free RAM: $f MB, need $need MB)"
    sleep 300
    [ -e STOP_WRESLAP2 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  done
  echo "$(date +%FT%T) RUN $next ($nargs)"
  $PY -u -W ignore $nargs --wrestag "$next" > "../logs/wres/$next.out" 2>&1
  rc=$?
  echo "$(date +%FT%T) END $next rc=$rc"
  echo "$next rc=$rc" >> queue_lap_WRES.done
  [ $rc -ne 0 ] && echo "$next" >> queue_lap_WRES.failed
done
