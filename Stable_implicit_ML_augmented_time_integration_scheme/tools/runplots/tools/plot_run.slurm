#!/bin/bash
#SBATCH -J rp_plot
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/logs/runplots/slurm/%x_%j.out
# usage: sbatch plot_run.slurm <run_dir> [make_plots options, e.g. --sedov]            (one run)
#        sbatch plot_run.slurm --family <experiment_dir> <run_dir_1> ...               (family -> <experiment_dir>/family_plots/)
#        sbatch plot_run.slurm --grids <plots_root> <run_dir_N64> <run_dir_N128> [--times ...]   (P1/P2 grid comparison)
# <run_dir> = experiments/<family>/cases/<case>/runs/<run> (restructure 2026-09-25); pass absolute paths.
# Slurm does not create the -o directory: mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/logs/runplots/slurm
# first (or pass -o <run_dir>/logs/rp_<lane>_%j.out to keep the log with its run).
BASE=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
source $BASE/tools/runplots/tools/plotenv.sh
[ -n "$RP_VTK_WINDOW" ] && export VTK_DEFAULT_OPENGL_WINDOW=$RP_VTK_WINDOW
echo "host $(hostname)  start $(date -Is)  args: $*"
sha256sum $BASE/tools/runplots/*.py
python -m runplots.make_plots "$@"
rc=$?
echo "exit $rc  end $(date -Is)"
exit $rc
