#!/bin/bash
#SBATCH -J gmv2_plots
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v2/logs/%x_%j.out
# group_meeting_plots_v2: all animations of one run (CPU, off-screen VTK).  usage: sbatch -J <name> gm_plots.slurm <data_run_dir> <gm_name> [gm_run.py options]
set -u
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PYTHONPATH=${PYTHONPATH:-}
source $BASE/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1
CODE=$BASE/experiments/group_meeting_plots_v2/code
echo "host $(hostname) start $(date -Is) args $*"
sha256sum $CODE/gm_run.py $CODE/animplots/*.py
python $CODE/gm_run.py "$@"
rc=$?
echo "exit $rc end $(date -Is)"
exit $rc
