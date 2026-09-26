#!/bin/bash
#SBATCH -J e3_py_gpu
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution/logs/slurm/%x.%j.log
# Generic E3 GPU runner: sbatch [-J name] [-t hh:mm:ss] e3_gpu.slurm <script.py> [args...]   (FROM code/)
# Payload is always a .py file in code/ (L017).  Log dir (mkdir -p before sbatch): ../logs/slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/E3_step_size_resolution/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cmd: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; cat PROVENANCE.txt; sha256sum *.py *.slurm *.sh 2>/dev/null
sha256sum ../../E1_ad_rung_cost/code/e1_wrapper.py ../../cost_step_count_run_stats/code/e2_wrapper.py ../../cost_step_count_run_stats/code/e2_paths.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$D/env/bin/python "$@"
r=$?
echo "== exit $r  $(date)"
exit $r
