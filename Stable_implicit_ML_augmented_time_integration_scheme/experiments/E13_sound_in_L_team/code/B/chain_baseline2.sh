#!/usr/bin/env bash
# rerun of the frozen_un/floor baseline lost to the heavy.sh edit (see INCIDENT_LOG); waits for chain 1
E13=/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E13_sound_in_L_team
PY=/c/Users/mouza/u1venv/Scripts/python.exe
until [ -f $E13/logs/B_base_chain.done ]; do sleep 30; done
cd $E13/code/B
export RULESET=R,S0 TAG=_base CELL_WALL=1200
bash ../tools/heavy.sh B_base_frozen_un_floor $PY march_rules.py cells frozen_un floor --no-tight > $E13/logs/B_base_cells_frozen_un_floor.log 2>&1
echo CHAIN2_DONE >> $E13/logs/B_base_chain2.done
