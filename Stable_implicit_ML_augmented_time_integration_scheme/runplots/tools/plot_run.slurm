#!/bin/bash
#SBATCH -J rp_plot
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/runplots/logs/%x_%j.out
# usage: sbatch plot_run.slurm <results_dir> [make_plots options, e.g. --sedov]      (one run)
#        sbatch plot_run.slurm --family <experiment_dir> <run_dir_1> ...           (family figures)
source $HOME/Stable_implicit_ML_augmented_time_integration_scheme/runplots/tools/plotenv.sh
[ -n "$RP_VTK_WINDOW" ] && export VTK_DEFAULT_OPENGL_WINDOW=$RP_VTK_WINDOW
echo "host $(hostname)  start $(date -Is)  args: $*"
sha256sum $HOME/Stable_implicit_ML_augmented_time_integration_scheme/runplots/runplots/*.py
python -m runplots.make_plots "$@"
rc=$?
echo "exit $rc  end $(date -Is)"
exit $rc
