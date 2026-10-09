#!/usr/bin/env bash
# PART_B follow-up runs inside ONE heavy3 slot (after the order batch): (1) per-step records of order marches where the
# ruled rule and old S0 differ; (2) threshold sensitivity probe of the ruled 1e-3 floor threshold on PART_E's marginal
# failures (diagnostic only; the rule is not changed), with a 1e-3 control that must reproduce PART_E.
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd $E13/code/B
L=$E13/logs/B_probe.log
timeout 900 $PY order_detail.py wave full floor 4 >> $L 2>&1
timeout 900 $PY order_detail.py spot full floor 4 8 >> $L 2>&1
for spec in "wave SxB 64 1e-3" "wave SxB 64 1e-2" "wave Sxq0 64 1e-2" "wave H 32 1e-2" "wave S 8 1e-2" "wave Sx 8 1e-2"; do
  E13_CELL_WALL=900 timeout 1000 $PY threshold_probe_E.py $spec >> $L 2>&1
done
echo PROBE_DONE >> $L
