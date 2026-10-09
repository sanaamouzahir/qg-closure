#!/usr/bin/env bash
# E13 PART_D chain 1 (holds ONE heavy slot): U10 instrumentation, 1D-equivalent toy, JAX-Fluids smoke.
set -u
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd "$(dirname "$0")"
echo "== d_u10 $(date +%T)"; $PY d_u10.py --y 2.0
echo "== d3b smoke $(date +%T)"; $PY d3b_jxf.py --smoke
echo "== d_toy_g $(date +%T)"; $PY d_toy_g.py
echo "== chain1 done $(date +%T)"
