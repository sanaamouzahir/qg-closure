#!/bin/bash
#SBATCH -J gm3fix
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v3/logs/%x_%j.out
# group_meeting_plots_v3 video fixes (CPU only, off-screen VTK, no JAX): TG Q-vorticity with a percentile colour limit,
# KH slices with an XZ slice that follows the shear layer. The two cases run in parallel. No arguments.
set -u
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PYTHONPATH=${PYTHONPATH:-}
source $BASE/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
GM=$BASE/experiments/group_meeting_plots_v3
CODE=$GM/code
LOGS=$GM/logs
mkdir -p $LOGS
echo "host $(hostname) start $(date -Is) job ${SLURM_JOB_ID:-none}"
sha256sum $CODE/gm3_fix.py $CODE/gmv3/*.py
python $CODE/gm3_fix.py selftest || exit 2
declare -A P
for c in tg kh; do
  python $CODE/gm3_fix.py $c > $LOGS/gm3fix_${c}_${SLURM_JOB_ID:-x}.log 2>&1 &
  P[$c]=$!
done
rc=0
for c in tg kh; do
  wait ${P[$c]}; r=$?; echo "case $c exit $r $(date -Is)"; [ $r -ne 0 ] && rc=1
done
ls -la $GM/taylor_green/*_pct* $GM/kelvin_helmholtz/*tracking* 2>/dev/null
echo "exit $rc end $(date -Is)"
exit $rc
