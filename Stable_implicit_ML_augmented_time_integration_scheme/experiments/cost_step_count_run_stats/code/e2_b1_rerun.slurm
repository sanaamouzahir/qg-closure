#!/bin/bash
#SBATCH -J e2_b1_rerun
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/logs/slurm/%x.%j.log
# B1 rerun (decision 2): sbatch e2_b1_rerun.slurm <N> [<N> ...]   (FROM code/)
# Per N: e2_b1_prepare.py copies the baseline run's code/ + setup/ into states/B1_<N>/ and edits end_time/save_dt
# -> 0.02; then the COPIED run_pilot.py runs from states/B1_<N>/code (RUN_ROOT = states/B1_<N>).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E2=$D/experiments/cost_step_count_run_stats
cd $E2/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  N: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum e2_b1_prepare.py e2_paths.py e2_b1_rerun.slurm
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py
rc=0
for N in "$@"; do
  cd $E2/code
  $PY e2_b1_prepare.py --N $N || { echo "== prepare N=$N failed"; rc=5; continue; }
  cd $E2/states/B1_$N/code
  echo "== rerun N=$N in $(pwd)"; cat PROVENANCE.txt | head -2
  sha256sum *.py ../setup/case_C3_mu1em6_$N.json ../setup/numerical_setup.json
  $PY run_pilot.py --N $N --ntimed 10 --tf-time 0.5
  r=$?
  echo "== run_pilot N=$N exit $r  $(date)"
  [ $r -ne 0 ] && rc=$r
done
echo "== exit $rc  $(date)"
exit $rc
