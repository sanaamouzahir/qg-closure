#!/bin/bash
#SBATCH -J e3_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E3_step_size_resolution/logs/slurm/%x.%j.log
# E3 ladder chain (ONE GPU job at a time): sbatch e3_chain.slurm <case> [<case> ...]   (FROM code/)
# Runs e3_ladder.py then e3_ad.py per case with the remaining wall budget (5.5 h guard of the 6 h slot).  Case done (exit 0) ->
# submits the CPU post job (e3_post.py) and goes on with the next case; wall budget (exit 4) -> resubmits itself
# with the remaining cases and exits; abort (exit 3) or any other failure -> writes logs/CHAIN_STOPPED and stops.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E3_step_size_resolution
cd $E/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T0=$(date +%s)
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  cases: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; cat PROVENANCE.txt; sha256sum *.py *.slurm *.sh 2>/dev/null
sha256sum ../../E1_ad_rung_cost/code/e1_wrapper.py ../../cost_step_count_run_stats/code/e2_wrapper.py ../../cost_step_count_run_stats/code/e2_paths.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
[ -f $E/logs/CHAIN_STOPPED ] && { echo "== CHAIN_STOPPED present; not running"; exit 2; }
CASES=("$@")
while [ ${#CASES[@]} -gt 0 ]; do
  c=${CASES[0]}
  REM=$(( 19800 - ($(date +%s) - T0) ))
  if [ $REM -lt 900 ]; then
    echo "== less than 15 min left; resubmitting with ${CASES[*]}"
    sbatch e3_chain.slurm "${CASES[@]}"; exit 0
  fi
  if [ ! -f ../setup/$c/plan.json ]; then      # no archived adaptive run (T1): own adaptive log + plan first
    echo "== adaptive $c  $(date)"
    $D/env/bin/python e3_adaptive.py --case $c || { echo "job ${SLURM_JOB_ID} case $c adaptive failed $(date)" > $E/logs/CHAIN_STOPPED; exit 3; }
  fi
  echo "== ladder $c  budget ${REM}s  $(date)"
  $D/env/bin/python e3_ladder.py --case $c --wall-budget-s $REM
  r=$?
  echo "== ladder $c exit $r  $(date)"
  if [ $r -eq 0 ]; then
    REM=$(( 19800 - ($(date +%s) - T0) ))
    $D/env/bin/python e3_ad.py --case $c --wall-budget-s $REM
    r=$?
    echo "== AD $c exit $r  $(date)"
  fi
  if [ $r -eq 0 ]; then
    sbatch -J e3_post_$c e3_cpu.slurm e3_post.py --case $c
    CASES=("${CASES[@]:1}")
  elif [ $r -eq 4 ]; then
    echo "== wall budget; resubmitting with ${CASES[*]}"
    sbatch e3_chain.slurm "${CASES[@]}"; exit 0
  else
    echo "job ${SLURM_JOB_ID} case $c exit $r $(date)" > $E/logs/CHAIN_STOPPED; exit $r
  fi
done
echo "== chain finished  $(date)"
