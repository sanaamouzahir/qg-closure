#!/bin/bash
#SBATCH -J kb_chain_A
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/krylov_builtin_vs_own/logs/slurm/%x.%j.log
# KB measurement chain (copy of E4's e4_chain.slurm, sha a590a099..., adapted).  Submit FROM code/:
#   sbatch -J kb_chain_A kb_chain.slurm A
# At START the job submits its own successor (afterany) when ready work remains and no successor of this chain is
# queued -- the chain survives a kill by the 6 h limit and needs no supervising agent.  Driver guard 5.5 h (19800 s).
# Stop the chain: touch ../results/STOP.   Hold gid prefixes: ../results/HOLD (one per line).
set -u
export KB_JOB_T0=$(date +%s)
CHAIN=${1:-A}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
K=$D/experiments/krylov_builtin_vs_own/code
cd $K
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95   # E2 deviation 2 (as E4)
PY=$D/env/bin/python
ONLY=${KB_ONLY:-}
ONLYARG=""; [ -n "$ONLY" ] && ONLYARG="--only $ONLY"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID} chain ${CHAIN} results ${KB_RESULTS_DIR:-results} only '${ONLY}'"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017): sha256 of every deployed payload file + the read-only E1/E2/E4 imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/cost_step_count_run_stats/code/{e2_common,e2_krylov,e2_wrapper,e2_weno_tangent,e2_paths,m_linalg}.py
sha256sum $D/experiments/E4_followups/code/e4_krylov.py $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
RSTOP=$D/experiments/krylov_builtin_vs_own/${KB_RESULTS_DIR:-results}/STOP
if [ ! -e "$RSTOP" ]; then
  N=$($PY kb_driver.py --device gpu --remaining $ONLYARG)
  Q=$(squeue -u $USER -h -n "kb_chain_${CHAIN}" -t PD | wc -l)
  echo "== remaining ready groups: $N   queued successors of chain $CHAIN: $Q"
  if [ "${N:-0}" -gt 0 ] && [ "$Q" -eq 0 ]; then
    sbatch --parsable -J "kb_chain_${CHAIN}" --dependency=afterany:${SLURM_JOB_ID} --export=ALL kb_chain.slurm "$CHAIN" \
      && echo "== successor submitted"
  fi
fi
$PY kb_driver.py --chain "$CHAIN" --device gpu --guard-s 19800 $ONLYARG
r=$?
echo "== driver exit $r  $(date)"
$PY kb_report.py >> ../logs/report_refresh.log 2>&1 && echo "== report refreshed" || echo "== report refresh failed (see ../logs/report_refresh.log)"
exit $r
