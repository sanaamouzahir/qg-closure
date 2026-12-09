#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --open-mode=append
# pa_fig8.slurm -- CPU: Lecoanet Fig. 8-layout dye figures (pa_fig8_fields.py) of the 2-D campaign RUNs, from saved states.
# Env: RUNS (space-separated RUN folders), OUT (new folder), S5_CODE_ROOT (a deployed tree with pa_fig8_fields.py).
set -u
: "${RUNS:?}" "${OUT:?}" "${S5_CODE_ROOT:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
P=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206/pa_fig8_fields.py
echo "== pa_fig8 START $(date) $(hostname) job ${SLURM_JOB_ID:-x} tree $(head -1 $S5_CODE_ROOT/COMMIT.txt)"
JAX_PLATFORMS=cpu $PY -B $P --run $RUNS --out $OUT
rc=$?
echo "== pa_fig8 END rc $rc $(date)"
exit $rc
