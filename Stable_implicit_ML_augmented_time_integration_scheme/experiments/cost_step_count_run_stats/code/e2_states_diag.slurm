#!/bin/bash
#SBATCH -J e2_states_diag
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/logs/slurm/%x.%j.log
# E2 stepper-check diagnosis: sbatch e2_states_diag.slurm <S:N> [<S:N> ...]   (FROM code/)
# One fresh python process per target (e2_states_diag.py --state S --grid N, all term sets).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/cost_step_count_run_stats/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  targets: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.slurm *.sh 2>/dev/null
sha256sum $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py $D/experiments/E1_ad_rung_cost/code/e1_checks.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
rc=0
for T in "$@"; do
  S=${T%%:*}; N=${T##*:}
  echo "== diag $S grid $N start $(date)"
  $D/env/bin/python e2_states_diag.py --state $S --grid $N
  r=$?
  echo "== diag $S grid $N exit $r  $(date)"
  [ $r -ne 0 ] && rc=$r
done
echo "== exit $rc  $(date)"
exit $rc
