#!/usr/bin/env bash
# PART_B baseline chain: ruled rule (R) alongside production S0 (same histories while they agree), no tight solves.
# One heavy.sh slot per run, sequential.  Logs: logs/B_base_<tag>.log
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
PY=/c/Users/mouza/u1venv/Scripts/python.exe
cd $E13/code/B
export RULESET=R,S0 TAG=_base CELL_WALL=1200
for norm in floor prod; do
  for form in frozen_un lin_uP full; do
    bash ../tools/heavy.sh B_base_${form}_${norm} $PY march_rules.py cells $form $norm --no-tight > $E13/logs/B_base_cells_${form}_${norm}.log 2>&1
  done
done
for norm in floor prod; do
  for form in frozen_un lin_uP full; do
    for prob in wave spot; do
      bash ../tools/heavy.sh B_ord_${prob}_${form}_${norm} $PY march_rules.py order $prob $form $norm > $E13/logs/B_base_order_${prob}_${form}_${norm}.log 2>&1
    done
  done
done
echo CHAIN_DONE >> $E13/logs/B_base_chain.done
