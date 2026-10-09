#!/bin/bash
#SBATCH -J e5_py_gpu
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E5_scheme_cost/logs/slurm/%x.%j.log
# Generic E5 GPU runner: sbatch [-J name] run_py_gpu.slurm <script.py> [args...]   (e.g. e5_driver.py --checks)
set -u
export E5_JOB_T0=$(date +%s)
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/E5_scheme_cost/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cmd: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$D/env/bin/python "$@"
r=$?
echo "== exit $r  $(date)"
exit $r
