#!/bin/bash
#SBATCH -J e4_chain_A
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E4_followups/logs/slurm/%x.%j.log
# E4 measurement chain (decision 2).  Submit FROM code/:   sbatch -J e4_chain_A e4_chain.slurm A
#   (second chain: sbatch -J e4_chain_B e4_chain.slurm B; at most 2 GPU jobs at once = the two chains).
# At START the job submits its own successor (afterany) when ready work remains and no successor of this chain is
# queued -- the chain survives a kill by the 6 h limit and needs no supervising agent.  Driver guard 5.5 h (19800 s).
# At the END it refreshes the CPU-only L5 assembly from the results files (e4_l5.py, no jax).
# Stop the chain: touch ../results/STOP.   Hold gid prefixes: ../results/HOLD (one per line).
set -u
export E4_JOB_T0=$(date +%s)
CHAIN=${1:-A}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E4_followups/code
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # E2 deviation 2: the default 0.75 OOMed linapply(C) at 128^3
PY=$D/env/bin/python
ONLY=${E4_ONLY:-}
ONLYARG=""; [ -n "$ONLY" ] && ONLYARG="--only $ONLY"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID} chain ${CHAIN} results ${E4_RESULTS_DIR:-results} only '${ONLY}'"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017): sha256 of every deployed payload file + the read-only E1/E2/E3 imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/cost_step_count_run_stats/code/{e2_common,e2_krylov,e2_wrapper,e2_weno_tangent,e2_paths,m_linalg,e2_states}.py
sha256sum $D/experiments/E1_ad_rung_cost/code/{e1_wrapper,e1_checks}.py $D/experiments/E3_step_size_resolution/code/e3_common.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
RSTOP=$D/experiments/E4_followups/${E4_RESULTS_DIR:-results}/STOP
if [ ! -e "$RSTOP" ]; then
  N=$($PY e4_driver.py --device gpu --remaining $ONLYARG)
  Q=$(squeue -u $USER -h -n "e4_chain_${CHAIN}" -t PD | wc -l)
  echo "== remaining ready groups: $N   queued successors of chain $CHAIN: $Q"
  if [ "${N:-0}" -gt 0 ] && [ "$Q" -eq 0 ]; then
    sbatch --parsable -J "e4_chain_${CHAIN}" --dependency=afterany:${SLURM_JOB_ID} --export=ALL e4_chain.slurm "$CHAIN" \
      && echo "== successor submitted"
  fi
fi
$PY e4_driver.py --chain "$CHAIN" --device gpu --guard-s 19800 $ONLYARG
r=$?
echo "== driver exit $r  $(date)"
if [ -f e4_l5.py ]; then $PY e4_l5.py >> ../logs/l5_refresh.log 2>&1 && echo "== L5 refreshed" || echo "== L5 refresh failed (see ../logs/l5_refresh.log)"; fi
exit $r
