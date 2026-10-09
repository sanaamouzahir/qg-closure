#!/usr/bin/env bash
# PART_C C7 chain (after the C6 chain): short-wave limit confirmations by broadband marches.
E13="$(cd "$(dirname "$0")/../.." && pwd)"; PY=/c/Users/mouza/u1venv/Scripts/python.exe; cd "$E13/code/C"
until grep -q "vtx0 rc" "$E13/results/C/c6_chain.log" 2>/dev/null; do sleep 60; done
echo "$(date +%FT%T) c7 chain start" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_bb_m07 $PY c1_broadband.py relaxed relaxed_m07 0.7:0.7,0.7:1.0,0.7:1.5 lin5 40 > "$E13/results/C/log_bb_m07.txt" 2>&1
echo "$(date +%FT%T) bb_m07 rc=$?" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_bb_eulerB $PY c1_broadband.py B euler_B 0.3:2,0.3:3.5,0.7:1.5,0.7:3,0.9:1.5 lin5 30 euler_sne > "$E13/results/C/log_bb_eulerB.txt" 2>&1
echo "$(date +%FT%T) bb_eulerB rc=$?" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_bb_eulerR $PY c1_broadband.py relaxed euler_relaxed 0.3:4,0.9:3 lin5 30 euler_sne > "$E13/results/C/log_bb_eulerR.txt" 2>&1
echo "$(date +%FT%T) bb_eulerR rc=$?" >> "$E13/results/C/c6_chain.log"
bash "$E13/code/tools/heavy3.sh" C_spot_lin $PY c8_spot.py B eulerB euler_sne 1,1.5,2 > "$E13/results/C/log_spot_lin.txt" 2>&1
echo "$(date +%FT%T) spot_lin rc=$?" >> "$E13/results/C/c6_chain.log"
