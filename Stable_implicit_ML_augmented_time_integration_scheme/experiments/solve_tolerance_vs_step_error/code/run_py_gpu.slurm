#!/bin/bash
#SBATCH -J stv_py_gpu
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/solve_tolerance_vs_step_error/logs/slurm/%x.%j.log
# Generic STV GPU runner (copy of KB's run_py_gpu.slurm): sbatch [-J name] [--export=ALL,STV_RESULTS_NAME=results_smoke] run_py_gpu.slurm <script.py> [args...]
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/solve_tolerance_vs_step_error/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  results ${STV_RESULTS_NAME:-results}  cmd: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$D/env/bin/python "$@"
r=$?
echo "== exit $r  $(date)"
exit $r
