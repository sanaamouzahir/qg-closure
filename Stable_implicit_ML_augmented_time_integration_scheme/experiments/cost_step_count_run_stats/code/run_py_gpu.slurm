#!/bin/bash
#SBATCH -J e2_py_gpu
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/logs/slurm/%x.%j.log
# Generic E2 GPU runner: sbatch [-J name] [-t hh:mm:ss] run_py_gpu.slurm <script.py> [args...]   (FROM code/)
# The payload is always a .py file in code/ (L017: no inline python).  Log dir: mkdir -p ../logs/slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/cost_step_count_run_stats/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # default cap 0.75 of 46 GB OOMed linapply(C) at 128^3 (dev job 23960229; 0.95 ok in 23961914)
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cmd: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.slurm *.sh 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$D/env/bin/python "$@"
r=$?
echo "== exit $r  $(date)"
exit $r
