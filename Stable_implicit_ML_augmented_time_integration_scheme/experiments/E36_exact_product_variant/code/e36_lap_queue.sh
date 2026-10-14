#!/bin/bash
# E36 batch 1b laptop queue (for the Sonnet launcher).  Items: code/queue_lap_E36.txt ('<est_gb> <tag> <args>').
# Waits behind the running laptop queues: an item STARTS only when no L1 / L-A / X1 python process runs AND free RAM
# >= max(2 GB, the item's estimate) (checked every 5 min).  It NEVER stops or kills any process (its own or others').
# Done = '<tag> rc=<rc>' in code/queue_lap_E36.done; rc != 0 -> code/queue_lap_E36.failed (not retried); a failed
# 'chk_*' item or a failed base replay stops the queue (exit 2: report to the code lane).  Stop: touch code/STOP_E36LAP.
cd "$(dirname "$0")"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
export PYTHONPATH='C:\Users\mouza\u1reg\stock\src'
others() {
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { (\$_.CommandLine -notmatch 'e36_lap') -and (\$_.CommandLine -match 'l1_rep|l1_checks|l1_smoke|a1_arnoldi|a1_states|a1_symbols|a1_smoke|a2_march|a2_check|a5_modeprobe|a5_sweep|a5_checks|x1_run|x1_gcro') }).Count" | tr -d '\r'
}
freemb() {
  powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'
}
mkdir -p ../logs ../results/checks/id
while true; do
  [ -e STOP_E36LAP ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  next=""
  while read -r est tag args; do
    case "$est" in ''|\#*) continue;; esac
    grep -q "^$tag rc=0" queue_lap_E36.done 2>/dev/null && continue
    grep -qx "$tag" queue_lap_E36.failed 2>/dev/null && continue
    next="$tag"; nest="$est"; nargs="$args"; break
  done < queue_lap_E36.txt
  [ -z "$next" ] && { echo "$(date +%FT%T) QUEUE EMPTY"; exit 0; }
  need=$(awk -v e="$nest" 'BEGIN{x=e*1024; if (x<2048) x=2048; printf "%d", x}')
  while true; do
    o=$(others); f=$(freemb)
    [ "$o" = "0" ] && [ "$f" -ge "$need" ] && break
    echo "$(date +%FT%T) WAIT $next (L1/L-A/X1 python procs: $o, free RAM: $f MB, need $need MB)"
    sleep 300
    [ -e STOP_E36LAP ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  done
  echo "$(date +%FT%T) RUN $next ($nargs)"
  $PY -u -W ignore $nargs --e36tag "$next" > "../logs/$next.out" 2>&1
  rc=$?
  echo "$(date +%FT%T) END $next rc=$rc"
  echo "$next rc=$rc" >> queue_lap_E36.done
  if [ $rc -ne 0 ]; then
    echo "$next" >> queue_lap_E36.failed
    case "$next" in chk_*|rep_*_base) echo "$(date +%FT%T) STOP: $next failed (rc=$rc) - report to the code lane"; exit 2;; esac
  fi
done
