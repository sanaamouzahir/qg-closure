#!/bin/bash
#SBATCH -J e6b_chain_A
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E6b_stabilised_step/logs/slurm/%x.%j.log
# E6b production chain (copy of E6 e6_chain.slurm); started by e6b_keeper only after the gate PASS and E6 exhausted (J3).  Submit FROM code/:  sbatch [-J e6b_chain_B] e6b_chain.slurm
# At START the job submits its own successor (same job name, afterany) when unfinished or dependent groups remain and
# no successor with this name is queued.  Driver guard 5.5 h (19800 s; E6B_GUARD_S overrides THIS job only, successors get 19800).  Stop: touch ../results/STOP.
set -u
export E6B_JOB_T0=$(date +%s)
D=~/Stable_implicit_ML_augmented_time_integration_scheme
K=$D/experiments/E6b_stabilised_step/code
cd $K
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e6b_chain_A}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017): sha256 of every deployed payload file + the read-only imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/krylov_builtin_vs_own/code/{m_tarm,kb_common,kb_paths}.py
sha256sum $D/experiments/cost_step_count_run_stats/code/{e2_common,e2_krylov,e2_wrapper,e2_paths,e2_weno_tangent}.py
sha256sum $D/experiments/E4_followups/code/e4_krylov.py $D/experiments/E1_ad_rung_cost/code/{e1_wrapper,e1_ad}.py
sha256sum $D/experiments/E3_step_size_resolution/code/e3_common.py
sha256sum $D/experiments/E6_scheme_ml_free/code/{e6_core,e6_state,e6_m7,e6_weights,e6_scheme,e6_worker}.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
RSTOP=$D/experiments/E6b_stabilised_step/results/STOP
if [ ! -e "$RSTOP" ]; then
  N=$($PY e6b_driver.py --remaining)
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  echo "== unfinished+dependent groups: $N   queued successors ($NAME): $Q"
  if [ "${N:-0}" -gt 0 ] && [ "$Q" -eq 0 ]; then
    sbatch --parsable -J $NAME --dependency=afterany:${SLURM_JOB_ID} --export=ALL,E6B_GUARD_S=19800 e6b_chain.slurm \
      && echo "== successor submitted"
  fi
fi
$PY e6b_driver.py --guard-s ${E6B_GUARD_S:-19800}
r=$?
echo "== driver exit $r  $(date)"
echo "== reports and STATUS (pure python, H8d)"
$PY e6b_status.py || true
$PY e6b_report.py || true
N=$($PY e6b_driver.py --remaining)
if [ "${N:-0}" -eq 0 ]; then
  echo "== all groups done: cancelling queued successor (if any)"
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j; done
fi
exit $r
