#!/usr/bin/env bash
# PART_E chain: runs everything sequentially inside ONE heavy.sh slot. Log: results/E/chain.log
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd "$(dirname "$0")"
[ -s ../../results/E/e5_u3.json ] || $PY e5_u3.py > ../../results/E/e5_u3.log 2>&1
[ -f ../../results/E/timing_N128.json ] || $PY e4_timing.py 128
$PY e2_precvar.py wave 128 8,16,24,32,48,64,96,128,192,256,384
$PY e2_precvar.py spot 128 8,16,24,32,48,64,96,128,192,256,384
$PY e2_precvar.py pulse 128 8,16,24,32,48,64,96,128,192,256,384
$PY e2_precvar.py heater 128 512,1024,2048,4096,8192,16384,32768
for p in wave spot pulse heater; do
  for a in rk3 split H Hx S Sx Hxfz SxB Hxfl; do
    if [ "$a" = "SxB" ] && [ "$p" = "spot" ]; then continue; fi
    echo "=== $p $a $(date +%T)"
    $PY e4_march.py $p $a
  done
done
echo "=== chain done $(date +%T)"
