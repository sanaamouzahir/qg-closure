#!/bin/bash
#SBATCH -J e3_py_cpu
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution/logs/slurm/%x.%j.log
# Generic E3 CPU runner: sbatch [-J name] e3_cpu.slurm <script.py> [args...]   (FROM code/)
# PLOT=1 in the environment uses env_plots (matplotlib) instead of env.  Log dir: ../logs/slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/E3_step_size_resolution/code
export MPLBACKEND=Agg
export JAX_PLATFORMS=cpu
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cmd: $*"
echo "== provenance (L017)"; cat PROVENANCE.txt; sha256sum *.py *.slurm *.sh 2>/dev/null
PY=$D/env/bin/python
[ "${PLOT:-0}" = 1 ] && PY=$D/env_plots/bin/python
$PY "$@"
r=$?
echo "== exit $r  $(date)"
exit $r
