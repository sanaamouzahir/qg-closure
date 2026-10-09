#!/usr/bin/env bash
# E13 PART_D chain 4 (after the 2026-10-08 restart): each item acquires/releases ONE heavy3 slot (FIFO; holds <= ~45 min).
set -u
PY=/c/Users/mouza/u1venv/Scripts/python.exe
H=../tools/heavy3.sh
cd "$(dirname "$0")"
export MINFREE_MB=1200
run() { echo "== $1 $(date +%T)"; shift; bash $H "$@"; echo "== exit $? $(date +%T)"; }
run truth_jxf_a D_truthjxfA $PY d_truth.py --toy jxf --cells rest_y1,rest_y2
run truth_jxf_b D_truthjxfB $PY d_truth.py --toy jxf --cells cf_y2,rest_y3.5
run jxf_tgv5    D_jxftgv5   $PY d3b_jxf.py --cells tgv_M5 --arms V4f,V2f,V1f,V0 --nsteps 6
run truth_jxf_c D_truthjxfC $PY d_truth.py --toy jxf --cells tgv_M5
run truth_g_v2  D_truthg2   $PY d_truth.py --toy g --tag _v2
run toy16_more  D_toy16more $PY d_toy.py --cells cf_y1,rest_y7,cf_y3.5,drv_M60 --arms V4f,V2f
run truth_16    D_truth16   $PY d_truth.py --toy 16 --cells rest_y3.5
echo "== chain4 done $(date +%T)"
