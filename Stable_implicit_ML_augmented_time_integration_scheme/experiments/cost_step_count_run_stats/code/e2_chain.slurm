#!/bin/bash
#SBATCH -J e2_chain_A
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/logs/slurm/%x.%j.log
# E2 measurement chain (decision 10).  Submit FROM code/:   sbatch -J e2_chain_A e2_chain.slurm A
#   (second chain: sbatch -J e2_chain_B e2_chain.slurm B; at most 2 GPU jobs at once = the two chains).
# Log dir (Slurm does not create it):  mkdir -p ../logs/slurm/workers
# Optional env: E2_ONLY="<gid prefix> ..." restricts the groups; E2_RESULTS_DIR redirects the store (pilot).
# At START the job submits its own successor (afterany) when work remains and no successor of this chain is
# queued -- so the chain survives a kill by the 6 h limit and needs no supervising agent.  The driver's own
# guard is 5.5 h (19800 s).  Stop the chain: touch ../results/STOP.
set -u
export E2_JOB_T0=$(date +%s)
CHAIN=${1:-A}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/cost_step_count_run_stats/code
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # default cap 0.75 of 46 GB OOMed linapply(C) at 128^3 (dev job 23960229; 0.95 ok in 23961914)
PY=$D/env/bin/python
ONLY=${E2_ONLY:-}
ONLYARG=""; [ -n "$ONLY" ] && ONLYARG="--only $ONLY"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID} chain ${CHAIN} results ${E2_RESULTS_DIR:-results} only '${ONLY}'"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017): sha256 of every deployed payload file"
sha256sum *.py *.slurm *.sh 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py
RSTOP=$D/experiments/cost_step_count_run_stats/${E2_RESULTS_DIR:-results}/STOP
if [ ! -e "$RSTOP" ]; then
  N=$($PY e2_driver.py --device gpu --remaining $ONLYARG)
  Q=$(squeue -u $USER -h -n "e2_chain_${CHAIN}" -t PD | wc -l)
  echo "== remaining groups: $N   queued successors of chain $CHAIN: $Q"
  if [ "${N:-0}" -gt 0 ] && [ "$Q" -eq 0 ]; then
    sbatch --parsable -J "e2_chain_${CHAIN}" --dependency=afterany:${SLURM_JOB_ID} --export=ALL e2_chain.slurm "$CHAIN" \
      && echo "== successor submitted"
  fi
fi
$PY e2_driver.py --chain "$CHAIN" --device gpu --guard-s 19800 $ONLYARG
r=$?
echo "== driver exit $r  $(date)"
exit $r
