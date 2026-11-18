#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
# r4_rerep.slurm -- the rules4 report stage again on a CPU node (no jax, no GPU): r4_rerep.py (r4_report5d.py per tree,
# then r4_report.py).  Env: RUN, S5_CODE_ROOT.  Code sha checked against RUN/rules4/CODE_SHA256_r4b.txt.
set -u
: "${RUN:?}" "${S5_CODE_ROOT:?}"
R4=$RUN/rules4
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
echo "== r4_rerep START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
( cd $S5_CODE_ROOT && sha256sum -c --quiet $R4/CODE_SHA256_r4b.txt ) || { echo "== STOP: code sha"; exit 2; }
export JAX_PLATFORMS=cpu
cd $S5_CODE_ROOT
$PY -B $C/r4_rerep.py --run $RUN --r4 $R4 >> $R4/log/r4_rerep.log 2>&1; rc=$?
echo "== r4_rerep END rc $rc $(date)"; exit $rc
