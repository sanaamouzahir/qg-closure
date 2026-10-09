#!/usr/bin/env bash
# PART_E resume driver (2026-10-08): one heavy3 call per job, each job bounded to ~45 min; slot released between jobs.
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
H=$E13/code/tools/heavy3.sh; D=$E13/code/E; PY=/c/Users/mouza/u1venv/Scripts/python.exe; L=$E13/results/E/resume.log
export E13_CELL_WALL=600
run() { tag=$1; shift; echo "=== $tag start $(date +%T)" >> $L; bash $H $tag bash -c "cd $D && $*" >> $L 2>&1; echo "=== $tag end $(date +%T)" >> $L; }
run E_r1 "$PY e2_dense.py wave 4,8,16 heatonly:B,heatonly:relaxed,sil:relaxed,sil:B 128; for a in Hxfz SxB Hxfl; do timeout 900 $PY e4_march.py wave \$a; done; timeout 600 $PY e4_march.py wave Hx 48"
for a in rk3 split H Hx; do :; done
run E_r2 "for a in rk3 split H Hx; do timeout 650 $PY e4_march.py spot \$a; done"
run E_r3 "for a in S Sx Hxfz Hxfl; do timeout 650 $PY e4_march.py spot \$a; done"
run E_r4 "for a in rk3 split H Hx; do timeout 650 $PY e4_march.py pulse \$a; done"
run E_r5 "for a in S Sx SxB; do timeout 850 $PY e4_march.py pulse \$a; done"
run E_r6 "$PY -c 'import problems as PB, e4_march as E; E.reference(PB.build(\"heater\",128))'"
run E_r7 "for a in rk3 split H Hx; do timeout 650 $PY e4_march.py heater \$a; done"
run E_r8 "for a in S Sx SxB; do timeout 850 $PY e4_march.py heater \$a; done"
echo "=== all done $(date +%T)" >> $L
