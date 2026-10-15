#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/DH/%x.%j.log
# E31 DXA lane DH driver chain (spatial-convergence checks, 2026-10-14): refs-only entries of the cases named in
# E31DH_CASES (H1_64, Q1a_64, HOT_128; code/DXA/dxa_state.py).  Copy of dh_job_B.slurm with: job name / partition
# inherited by the successor (${SLURM_JOB_NAME} / ${SLURM_JOB_PARTITION}), E31DH_CASES required, no DH_CHAIN.
# Submit FROM code/DH:
#   sbatch -J e31_DXAdhref --export=ALL,E31DH_CASES=H1_64:Q1a_64:HOT_128 dh_job_dxa.slurm
# Every entry is skip-if-done and resumable (reference states are their own checkpoints; timed marches checkpoint
# every 10 min), attempts capped at 10.  ONE FRESH PYTHON PROCESS PER ENTRY.  Work left -> ONE successor (afterany)
# while none is pending, generation cap 12.  GPU visibility asserted before any entry.  No scancel/scontrol.
set -u
[ -n "${E31DH_CASES:-}" ] || { echo "== E31DH_CASES unset: refusing (this chain runs the DXA cases only)"; exit 2; }
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-19800}
GEN=${DH_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
R=$E31/results/DH
mkdir -p $R $E31/logs/DH
cd $E31/code/DH
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  gen $GEN  restart ${SLURM_RESTART_COUNT:-0}  cases $E31DH_CASES"
N=$($PY e31_dh.py --remaining); NX=$($PY e31_dh.py --next); echo "== remaining before: $N (next: ${NX:-none})"
if [ -n "$NX" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 12 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable -J ${SLURM_JOB_NAME} -p ${SLURM_JOB_PARTITION} --export=ALL,DH_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} dh_job_dxa.slurm) \
    && echo "== successor $j" && echo "$j ${SLURM_JOB_NAME} gen $((GEN+1)) $(date)" >> $R/JOBS
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_dh.py dh_job_dxa.slurm ../DXA/dxa_state.py $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e31_dh.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e31_dh.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
N=$($PY e31_dh.py --remaining); echo "== remaining after: $N  $(date)"
exit 0
