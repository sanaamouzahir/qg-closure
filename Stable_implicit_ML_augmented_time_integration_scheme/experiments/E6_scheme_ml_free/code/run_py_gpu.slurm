#!/bin/bash
#SBATCH -J e6_py_gpu
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E6_scheme_ml_free/logs/slurm/%x.%j.log
# Generic E6 GPU runner (copy of E5): sbatch [-J name] run_py_gpu.slurm <script.py> [args...]
set -u
export E6_JOB_T0=$(date +%s)
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/E6_scheme_ml_free/code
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
