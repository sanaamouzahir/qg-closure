#!/usr/bin/env bash
# PART_E Q4/Q5 driver (2026-10-08 ~17:20): coupled-elimination factors (factorN.py), pulse anomaly follow-ups.
# One heavy3 call per job (~45 min bound each); slot released between jobs. Log results/E/q4.log.
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
H=$E13/code/tools/heavy3.sh; D=$E13/code/E; PY=/c/Users/mouza/u1venv/Scripts/python.exe; L=$E13/results/E/q4.log
export E13_CELL_WALL=600
run() { tag=$1; shift; echo "=== $tag start $(date +%T)" >> $L; bash $H $tag bash -c "cd $D && $*" >> $L 2>&1; echo "=== $tag end $(date +%T)" >> $L; }
run E_n1 "timeout 120 $PY -c 'import e6_march_n'; for p in wave spot pulse; do timeout 400 $PY e6_qdense.py \$p 128 16,24,64,96,384; done; timeout 400 $PY e6_qdense.py heater 128 512,8192,16384,32768; timeout 300 $PY e4_march.py pulse H 2; timeout 600 $PY e4_march.py pulse Hxfz"
run E_n2 "for a in SB SxnB SxhB SxjB; do timeout 700 $PY e6_march_n.py wave \$a; done"
run E_n3 "for a in SB SxnB SxhB; do timeout 900 $PY e6_march_n.py spot \$a; done"
run E_n4 "for a in SB SxnB SxhB; do timeout 900 $PY e6_march_n.py pulse \$a; done"
while [ ! -f $E13/results/E/ref_heater.npz ]; do sleep 60; done
run E_n5 "for a in SB SxnB SxhB; do timeout 900 $PY e6_march_n.py heater \$a; done"
echo "=== all done $(date +%T)" >> $L
