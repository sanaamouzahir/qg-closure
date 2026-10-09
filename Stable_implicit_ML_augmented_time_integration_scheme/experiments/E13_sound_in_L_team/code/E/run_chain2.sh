#!/usr/bin/env bash
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd "$(dirname "$0")"
$PY dbg_fail.py wave Sx 8
$PY dbg_fail.py wave S 8
echo "=== chain2 done $(date +%T)"
