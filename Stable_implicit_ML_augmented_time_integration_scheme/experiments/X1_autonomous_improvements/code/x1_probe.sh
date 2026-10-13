#!/bin/bash
# One memory probe cell (2 intervals, entry to data/probe), guarded like the queue: refuse if an L1/L-A python process
# runs or free RAM < 1.5 GB; kill own PIDs if one appears or free RAM < 0.75 GB.  Logs the min free RAM seen.
cd "$(dirname "$0")"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
others() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -match 'l1_|L1_continuous|LA_acoustic|a1_arnoldi|a1_states|a1_symbols|a1_smoke|a2_march|a5_' }).Count" | tr -d '\r'; }
freemb() { powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r'; }
e=$1
o=$(others); f=$(freemb)
[ "$o" != "0" ] || [ "$f" -lt 1536 ] && { echo "REFUSE probe (L1/L-A: $o, free $f MB)"; exit 2; }
$PY -W ignore x1_run.py "$e" --nint 2 --probe > "../logs/probe_$e.out" 2>&1 &
pid=$!; minf=$f
while kill -0 $pid 2>/dev/null; do
  sleep 15; o=$(others); f=$(freemb); [ "$f" -lt "$minf" ] && minf=$f
  if [ "$o" != "0" ] || [ "$f" -lt 768 ]; then
    wp=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*x1_run.py $e*' }).ProcessId" | tr -d '\r')
    for p in $wp; do powershell -NoProfile -Command "Stop-Process -Id $p -Force"; done
    echo "KILLED probe (L1/L-A: $o, free $f MB) own PIDs $wp"; exit 3
  fi
done
echo "PROBE DONE $e min_free_MB=$minf"; grep "peak RSS\|X1 done" "../logs/probe_$e.out"
