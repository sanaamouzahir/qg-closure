#!/bin/bash
# One-off rerun of the real-state FD test after the L016 NaN fix (2026-10-15). Gated: starts only at free RAM >= 3.5 GB.
# Never kills anything.
cd "$(dirname "$0")"
PY=/c/Users/mouza/u1venv/Scripts/python.exe
export PYTHONPATH='C:\Users\mouza\u1reg\stock\src'
while true; do
  f=$(powershell -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)" | tr -d '\r')
  [ "$f" -ge 3584 ] && break
  echo "$(date +%FT%T) WAIT free $f MB"; sleep 120
done
echo "$(date +%FT%T) RUN fdreal"
$PY -u -W ignore e36_wres_lap.py fdreal SLABprm_64 ../results/checks/wres/fdreal_SLABprm_64.json --wrestag w_fdreal_nanfix
echo "$(date +%FT%T) END fdreal rc=$?"
$PY -u -W ignore e36_wres_lap.py eval
echo "$(date +%FT%T) END eval rc=$?"
