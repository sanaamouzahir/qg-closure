#!/bin/bash
#SBATCH -J gmv3
#SBATCH -p mit_normal
#SBATCH -c 12
#SBATCH --mem=60G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v3/logs/%x_%j.out
# group_meeting_plots_v3: all v3 videos + stills of the three cases (CPU only, off-screen VTK), the cases in parallel.
#   sbatch gm3.slurm            (no arguments)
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
sha256sum $CODE/gm3_run.py $CODE/gmv3/*.py
declare -A P
for c in clouds kh tg; do
  python $CODE/gm3_run.py $c > $LOGS/gm3_${c}_${SLURM_JOB_ID:-x}.log 2>&1 &
  P[$c]=$!
done
rc=0
for c in clouds kh tg; do
  wait ${P[$c]}; r=$?; echo "case $c exit $r $(date -Is)"; [ $r -ne 0 ] && rc=1
done
ls -la $GM/*/ $GM/*/stills/ 2>/dev/null
echo "exit $rc end $(date -Is)"
exit $rc
