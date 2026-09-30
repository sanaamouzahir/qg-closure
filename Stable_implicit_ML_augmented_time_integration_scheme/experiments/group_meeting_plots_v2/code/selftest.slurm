#!/bin/bash
#SBATCH -J gmv2_selftest
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v2/logs/%x_%j.out
# animplots self-tests (instructions sec. 2) + off-screen pyvista probe.  Writes only below group_meeting_plots_v2/selftest/.
set -u
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
export PYTHONPATH=${PYTHONPATH:-}
source $BASE/tools/runplots/tools/plotenv.sh
export PYTHONDONTWRITEBYTECODE=1
CODE=$BASE/experiments/group_meeting_plots_v2/code
cd $CODE
python -c "import pyvista as pv; pv.OFF_SCREEN=True; im=pv.Plotter(off_screen=True).screenshot(return_img=True); print('pyvista offscreen ok', im.shape)"
python -m animplots.sedov
echo "exit $? end $(date -Is)"
