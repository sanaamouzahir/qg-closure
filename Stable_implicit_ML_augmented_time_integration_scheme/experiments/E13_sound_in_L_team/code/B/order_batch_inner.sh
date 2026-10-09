#!/usr/bin/env bash
# PART_B: all order-problem baselines inside ONE heavy3 slot (avoids 12 queue waits). Skips finished files.
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd $E13/code/B
export RULESET=R,S0 TAG=_base
for norm in floor prod; do
  for form in frozen_un lin_uP full; do
    for prob in wave spot; do
      f=$E13/results/B/order_${prob}_${form}_${norm}_base.json
      if [ -f $f ] && $PY -c "import json,sys;sys.exit(0 if len(json.load(open(sys.argv[1]))['rows'])==4 else 1)" $f; then continue; fi
      $PY march_rules.py order $prob $form $norm >> $E13/logs/B_base_order_${prob}_${form}_${norm}.log 2>&1
    done
  done
done
echo ORDER_DONE >> $E13/logs/B_base_order.done
