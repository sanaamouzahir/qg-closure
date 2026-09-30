#!/bin/bash
#SBATCH -J gmv2_py
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v2/logs/%x_%j.out
# run one python script of group_meeting_plots_v2/code with the plot env (CPU).  usage: sbatch gm_py.slurm <script.py> [args]
set -u
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PYTHONPATH=${PYTHONPATH:-}
source $BASE/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1
cd $BASE/experiments/group_meeting_plots_v2/code
echo "host $(hostname) start $(date -Is) $*"
python "$@"; rc=$?
echo "exit $rc end $(date -Is)"; exit $rc
