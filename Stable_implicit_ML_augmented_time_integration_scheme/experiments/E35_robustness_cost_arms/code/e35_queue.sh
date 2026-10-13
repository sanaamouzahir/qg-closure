#!/bin/bash
# E35 laptop queue runner (for the Sonnet launcher).  Items: code/queue_E35.txt ('<est_gb> <tag> <args>').
# Priority (Sanaa / SPEC_INDEX v3 row 6b): L-A2 section 2b and the X1 improvement queue go BEFORE E35.  An item STARTS only
# when no L1 / L-A / X1 python process is running AND free RAM >= max(1.5 GB, the item's estimate); while it runs, if an
# L1 / L-A / X1 python process appears or free RAM drops below 0.75 GB, the item is stopped (own PIDs only, found by the
# item's unique tag in the command line, stopped by numeric PID) and stays queued (it restarts from scratch later).
# Done = a marker line in code/queue_E35.done ('<tag> rc=<rc>'); rc != 0 -> queue_E35.failed (not retried).  Re-reads the
# queue after every item.  Below-normal priority is set inside every E35 process (e35_common.set_cpu_policy).
# Stop the queue: touch code/STOP_E35 (checked between items).
cd "$(dirname "$0")"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
export PYTHONPATH='C:\Users\mouza\u1reg\stock\src'
others() {
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { (\$_.CommandLine -notmatch 'e35_') -and (\$_.CommandLine -match 'l1_rep|l1_checks|l1_smoke|a1_arnoldi|a1_states|a1_symbols|a1_smoke|a2_march|a2_check|a5_modeprobe|a5_sweep|a5_checks|x1_run|x1_gcro') }).Count" | tr -d '\r'
}
freemb() {
  powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'
}
mkdir -p ../logs
while true; do
  [ -e STOP_E35 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  next=""
  while read -r est tag args; do
    case "$est" in ''|\#*) continue;; esac
    grep -q "^$tag rc=0" queue_E35.done 2>/dev/null && continue
    grep -qx "$tag" queue_E35.failed 2>/dev/null && continue
    next="$tag"; nest="$est"; nargs="$args"; break
  done < queue_E35.txt
  [ -z "$next" ] && { echo "$(date +%FT%T) QUEUE EMPTY"; exit 0; }
  need=$(awk -v e="$nest" 'BEGIN{x=e*1024; if (x<1536) x=1536; printf "%d", x}')
  while true; do
    o=$(others); f=$(freemb)
    [ "$o" = "0" ] && [ "$f" -ge "$need" ] && break
    echo "$(date +%FT%T) WAIT $next (L1/L-A/X1 python procs: $o, free RAM: $f MB, need $need MB)"
    sleep 300
    [ -e STOP_E35 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  done
  echo "$(date +%FT%T) RUN $next ($nargs)"
  E35_TAG="$next" $PY -u -W ignore $nargs --e35tag "$next" > "../logs/$next.out" 2>&1 &
  pid=$!
  yielded=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    o=$(others); f=$(freemb)
    if [ "$o" != "0" ] || [ "$f" -lt 768 ]; then
      wp=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*--e35tag $next*' }).ProcessId" | tr -d '\r')
      for p in $wp; do powershell -NoProfile -Command "Stop-Process -Id $p -Force" 2>/dev/null; done
      kill $pid 2>/dev/null
      echo "$(date +%FT%T) YIELD $next (L1/L-A/X1 procs: $o, free RAM: $f MB): stopped own PIDs $wp; stays queued"
      yielded=1
      break
    fi
  done
  wait $pid 2>/dev/null
  rc=$?
  [ $yielded -eq 1 ] && continue
  echo "$(date +%FT%T) END $next rc=$rc"
  echo "$next rc=$rc" >> queue_E35.done
  [ $rc -ne 0 ] && echo "$next" >> queue_E35.failed
  case "$next" in chk_*) [ $rc -ne 0 ] && { echo "$(date +%FT%T) STOP: gate check $next failed (rc=$rc) - report to the code lane, run nothing else"; exit 2; };; esac
done
