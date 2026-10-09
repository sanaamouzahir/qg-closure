#!/bin/bash
#SBATCH -J stv_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/solve_tolerance_vs_step_error/logs/slurm/%x.%j.log
# STV measurement chain (adapted from KB's kb_chain.slurm, sha 0f7546d7...).  Log dir: logs/slurm (mkdir before sbatch).
# Submit FROM code/:   sbatch stv_chain.slurm
# At START the job submits its own successor (afterany) when unfinished groups remain and no successor is queued.
# Driver guard 5.5 h (19800 s).  Stop the chain: touch ../results/STOP.
set -u
export STV_JOB_T0=$(date +%s)
D=~/Stable_implicit_ML_augmented_time_integration_scheme
K=$D/experiments/solve_tolerance_vs_step_error/code
cd $K
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017): sha256 of every deployed payload file + the read-only imports"
sha256sum *.py *.slurm *.sh PROVENANCE.txt 2>/dev/null
sha256sum $D/experiments/krylov_builtin_vs_own/code/{m_tarm,kb_common,kb_paths,m_kb,kb_results}.py
sha256sum $D/experiments/cost_step_count_run_stats/code/{e2_common,e2_krylov,e2_wrapper,e2_paths,e2_weno_tangent}.py
sha256sum $D/experiments/E4_followups/code/e4_krylov.py $D/experiments/E1_ad_rung_cost/code/e1_wrapper.py
sha256sum $D/experiments/E3_step_size_resolution/code/e3_common.py
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
RSTOP=$D/experiments/solve_tolerance_vs_step_error/results/STOP
if [ ! -e "$RSTOP" ]; then
  N=$($PY stv_driver.py --remaining)
  Q=$(squeue -u $USER -h -n stv_chain -t PD | wc -l)
  echo "== unfinished groups: $N   queued successors: $Q"
  if [ "${N:-0}" -gt 0 ] && [ "$Q" -eq 0 ]; then
    sbatch --parsable -J stv_chain --dependency=afterany:${SLURM_JOB_ID} --export=ALL stv_chain.slurm \
      && echo "== successor submitted"
  fi
fi
$PY stv_driver.py --guard-s 19800
r=$?
echo "== driver exit $r  $(date)"
N=$($PY stv_driver.py --remaining)
if [ "${N:-0}" -eq 0 ]; then
  echo "== all groups done: cancelling queued successor (if any)"
  for j in $(squeue -u $USER -h -n stv_chain -t PD -o %i); do scancel $j; done
fi
exit $r
