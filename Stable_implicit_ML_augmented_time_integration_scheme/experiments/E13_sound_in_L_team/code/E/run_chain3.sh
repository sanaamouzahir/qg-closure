#!/usr/bin/env bash
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd "$(dirname "$0")"
$PY e2_dense.py wave 4,8,16 heatonly:B,heatonly:relaxed,sil:relaxed,sil:B 128
echo "=== chain3 dense done $(date +%T)"
{ echo 'PY=/c/Users/mouza/u1venv/Scripts/python.exe'; sed -n '/^for p in/,$p' run_chain.sh; } > run_chain_marches.sh
bash run_chain_marches.sh
echo "=== chain3 done $(date +%T)"
