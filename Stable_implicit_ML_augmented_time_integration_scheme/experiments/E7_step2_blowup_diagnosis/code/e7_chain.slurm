#!/bin/bash
#SBATCH -J e7_chain_A
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E7_step2_blowup_diagnosis/logs/slurm/%x.%j.log
# E7 chain (copy of E6b e6b_chain.slurm; names changed only).  Submit FROM code/:  sbatch [-J e7_chain_B] e7_chain.slurm
# At START the job submits its own successor (same job name, afterany) when unfinished groups remain and no successor
# with this name is queued.  Driver guard 5.5 h (19800 s).  Two chains (A, B) share the plan via claim files.
# Stop: touch ../results/STOP.  Smoke: sbatch --export=ALL,E7_SMOKE=1,E7_RESULTS_SUB=smoke -J e7_smoke e7_chain.slurm
set -u
export E7_JOB_T0=$(date +%s)
D=~/Stable_implicit_ML_augmented_time_integration_scheme
K=$D/experiments/E7_step2_blowup_diagnosis/code
cd $K
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e7_chain_A}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  smoke=${E7_SMOKE:-0} sub=${E7_RESULTS_SUB:-}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017): sha256 of every deployed payload file + the read-only imports"
sha256sum *.py *.json *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/krylov_builtin_vs_own/code/{m_tarm,kb_common,kb_paths}.py
sha256sum $D/experiments/cost_step_count_run_stats/code/{e2_common,e2_krylov,e2_wrapper,e2_paths,e2_weno_tangent}.py
sha256sum $D/experiments/E4_followups/code/e4_krylov.py $D/experiments/E1_ad_rung_cost/code/{e1_wrapper,e1_ad}.py
sha256sum $D/experiments/E3_step_size_resolution/code/e3_common.py
sha256sum $D/experiments/E6b_stabilised_step/code/{e6_core,e6_state,e6_m7,e6_weights,e6b_scheme,e6b_worker}.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
RSTOP=$D/experiments/E7_step2_blowup_diagnosis/results/STOP
if [ ! -e "$RSTOP" ] && [ "${E7_SMOKE:-0}" != "1" ]; then
  N=$($PY e7_driver.py --remaining)
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  echo "== unfinished groups: $N   queued successors ($NAME): $Q"
  if [ "${N:-0}" -gt 0 ] && [ "$Q" -eq 0 ]; then
    sbatch --parsable -J $NAME --dependency=afterany:${SLURM_JOB_ID} e7_chain.slurm && echo "== successor submitted"
  fi
fi
$PY e7_driver.py --guard-s ${E7_GUARD_S:-19800}
r=$?
echo "== driver exit $r  $(date)"
$PY e7_report.py || true
$PY e7_zreport.py >/dev/null || true
if [ "${E7_SMOKE:-0}" != "1" ]; then
  N=$($PY e7_driver.py --remaining)
  if [ "${N:-0}" -eq 0 ]; then
    echo "== all groups done: cancelling queued successor (if any)"
    for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j; done
  fi
fi
exit $r
