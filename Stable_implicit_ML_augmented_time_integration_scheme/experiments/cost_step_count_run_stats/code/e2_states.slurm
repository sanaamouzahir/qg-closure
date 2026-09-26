#!/bin/bash
#SBATCH -J e2_states
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/logs/slurm/%x.%j.log
# E2 state builder: sbatch [-J name] [-t hh:mm:ss] e2_states.slurm <grid> <state> [<state> ...]   (FROM code/)
# One fresh python process per state (e2_states.py --state S --grid N); a failed state does not stop the others.
# Extra flags via the environment: sbatch --export=ALL,E2_STATES_FLAGS=--accept-scaled-dt e2_states.slurm ...
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/cost_step_count_run_stats/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
N=$1; shift
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  grid $N  states: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.slurm *.sh 2>/dev/null
sha256sum $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py $D/experiments/E1_ad_rung_cost/code/e1_checks.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
rc=0
for S in "$@"; do
  echo "== state $S grid $N start $(date)"
  $D/env/bin/python e2_states.py --state $S --grid $N ${E2_STATES_FLAGS:-}
  r=$?
  echo "== state $S grid $N exit $r  $(date)"
  [ $r -ne 0 ] && rc=$r
done
echo "== exit $rc  $(date)"
exit $rc
