#!/bin/bash
# laptop-side poll: one short ssh; prints status summary lines only
wsl.exe -e bash -c 'ssh orcdw "cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/code && ../../../env/bin/python status.py --failures | sed -n \"13,200p\" | grep -v \"^== progress\" | head -60"' 2>&1 | tr -d '\r'
