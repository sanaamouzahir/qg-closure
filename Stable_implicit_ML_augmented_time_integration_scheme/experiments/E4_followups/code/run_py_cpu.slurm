#!/bin/bash
#SBATCH -J e4_py_cpu
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E4_followups/logs/slurm/%x.%j.log
# Generic E4 CPU runner: sbatch [-J name] [-t hh:mm:ss] run_py_cpu.slurm <script.py> [args...]   (FROM code/)
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/E4_followups/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cmd: $*"
echo "== provenance (L017)"; sha256sum *.py *.slurm *.sh 2>/dev/null
$D/env/bin/python "$@"
r=$?
echo "== exit $r  $(date)"
exit $r
