#!/usr/bin/env bash
# E13 PART_D chain 2 (one heavy slot): true-G roots on the 1D-equivalent toy, real JAX-Fluids marches (16^3) + roots,
# then the 16^3 toy (resumes) + roots.  Ruling stop rule throughout.
set -u
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd "$(dirname "$0")"
echo "== d_truth g $(date +%T)"; $PY d_truth.py --toy g
echo "== d3b marches $(date +%T)"; $PY d3b_jxf.py
echo "== d_truth jxf $(date +%T)"; $PY d_truth.py --toy jxf
echo "== d_toy16 $(date +%T)"; $PY d_toy.py --cells rest_y2,rest_y3.5,cf_y2,drv_M20,rest_y1,cf_y1,rest_y7,cf_y3.5,drv_M60
echo "== d_truth 16 $(date +%T)"; $PY d_truth.py --toy 16
echo "== chain2 done $(date +%T)"
