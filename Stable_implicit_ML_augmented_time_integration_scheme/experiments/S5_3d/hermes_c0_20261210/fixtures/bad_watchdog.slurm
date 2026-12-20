#!/bin/bash
# DELIBERATELY BAD slurm for test_no_watchdog.py's negative test (the 20 Dec incident shape): il2_env.sh sourced with
# the 600 s faulthandler watchdog left ON, no `ulimit -c 0`, no cd to the RUN (cores land in the /home submit dir).
set -u
: "${RUN:?}" "${LAB_ROOT:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
R2=$LAB_ROOT/experiments/S5_3d/nn2_inloop1/round2
. $R2/il2_env.sh
export PYTHONFAULTHANDLER=1
$PY -B pool.py --out $RUN
