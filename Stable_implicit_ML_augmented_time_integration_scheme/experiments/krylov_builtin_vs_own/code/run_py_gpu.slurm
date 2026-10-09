#!/bin/bash
#SBATCH -J kb_py_gpu
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/krylov_builtin_vs_own/logs/slurm/%x.%j.log
# Generic KB GPU runner (copy of E4's run_py_gpu.slurm): sbatch [-J name] [-t hh:mm:ss] run_py_gpu.slurm <script.py> [args...]
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/krylov_builtin_vs_own/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export KB_JOB_T0=$(date +%s)
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  results ${KB_RESULTS_DIR:-results}  cmd: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$D/env/bin/python "$@"
r=$?
echo "== exit $r  $(date)"
exit $r
