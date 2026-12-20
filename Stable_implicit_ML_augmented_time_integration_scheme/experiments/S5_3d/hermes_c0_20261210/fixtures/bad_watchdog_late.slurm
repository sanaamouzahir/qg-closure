#!/bin/bash
# DELIBERATELY BAD slurm for test_no_watchdog.py's negative test: the unset comes only after a python launch, the
# watchdog is re-exported later, and `ulimit -c 0` comes after the first python launch.
set -u
: "${RUN:?}" "${LAB_ROOT:?}"
cd "$RUN"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
R2=$LAB_ROOT/experiments/S5_3d/nn2_inloop1/round2
. $R2/il2_env.sh
$PY -B gate.py --out $RUN
unset IL_FAULT_LOG IL_FAULT_EVERY
ulimit -c 0
export JAX_ENABLE_X64=1 IL_FAULT_EVERY=600
$PY -B pool.py --out $RUN
