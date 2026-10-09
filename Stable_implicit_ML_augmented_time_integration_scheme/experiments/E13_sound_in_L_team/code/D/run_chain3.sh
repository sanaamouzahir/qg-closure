#!/usr/bin/env bash
# E13 PART_D chain 3 (one heavy slot, FIFO heavy3): prioritised.  Ruling stop rule throughout; all scripts resumable.
set -u
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd "$(dirname "$0")"
echo "== d3b marches $(date +%T)"; $PY d3b_jxf.py --cells rest_y2,rest_y3.5,cf_y2,tgv_M20,rest_y1 --arms V4f,V2f,V1f,V0 --nsteps 8
echo "== d_toy16 core $(date +%T)"; $PY d_toy.py --cells rest_y2,rest_y3.5,cf_y2,drv_M20,rest_y1 --arms V4f,V2f,V1f,V0f,V0
echo "== d_truth jxf $(date +%T)"; $PY d_truth.py --toy jxf --cells rest_y1,rest_y2,rest_y3.5,cf_y2,tgv_M20
echo "== d_truth 16 $(date +%T)"; $PY d_truth.py --toy 16 --cells rest_y1,rest_y2,rest_y3.5,cf_y2,drv_M20
echo "== d_truth g (move fields) $(date +%T)"; $PY d_truth.py --toy g --tag _v2
echo "== d_toy16 rest $(date +%T)"; $PY d_toy.py --cells rest_y2,rest_y3.5,cf_y2,drv_M20,rest_y1,cf_y1,rest_y7,cf_y3.5,drv_M60 --arms V4f,V2f,V1f,V0f,V4,V2,V1,V0
echo "== chain3 done $(date +%T)"
