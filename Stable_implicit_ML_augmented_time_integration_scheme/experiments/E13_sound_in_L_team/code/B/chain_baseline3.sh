#!/usr/bin/env bash
# PART_B baseline chain v3 (replaces chain_baseline.sh / chain_baseline2.sh after the coordinator's switch to heavy3.sh;
# those two chains were stopped while lin_uP/floor was running under heavy.sh, which completes on its own).
# Runs every remaining (form, norm) cell set and the order problems; skips a cell set whose results file holds 12 cells.
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd $E13/code/B
export RULESET=R,S0 TAG=_base CELL_WALL=1200
ncells() { $PY -c "import json,sys;print(len(json.load(open(sys.argv[1]))['cells']))" "$1" 2>/dev/null || echo 0; }
for fn in "full floor" "frozen_un floor" "frozen_un prod" "lin_uP prod" "full prod" "lin_uP floor"; do
  set -- $fn; form=$1; norm=$2
  [ "$(ncells $E13/results/B/cells_${form}_${norm}_base.json)" -ge 12 ] && continue
  bash ../tools/heavy3.sh B_base_${form}_${norm} $PY march_rules.py cells $form $norm --no-tight >> $E13/logs/B_base_cells_${form}_${norm}.log 2>&1
done
for norm in floor prod; do
  for form in frozen_un lin_uP full; do
    for prob in wave spot; do
      bash ../tools/heavy3.sh B_ord_${prob}_${form}_${norm} $PY march_rules.py order $prob $form $norm >> $E13/logs/B_base_order_${prob}_${form}_${norm}.log 2>&1
    done
  done
done
echo CHAIN3_DONE >> $E13/logs/B_base_chain3.done
