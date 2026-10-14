#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# E31 lane DS chain (references + comparators, S family).  Submit FROM code/DS:  sbatch -J e31_DS ds_job.slurm
# A second chain (CDX, 2026-10-14) uses its own job name and partition, inherited by its successors:
#   sbatch -J e31_CDXref -p mit_normal_gpu --export=ALL,E31DS_CASES=BLOBcm_128:BLOBcm_128_wz ds_job.slurm
# mit_preemptable, ONE DS job at a time.  Preemption REQUEUES this job: entries are atomic and skip-if-done; REF resumes
# from its last saved state; attempts capped at 4 per entry.  ONE FRESH PYTHON PROCESS PER ENTRY.
# Work left -> ONE successor (afterany), generation cap 12.  GPU visibility asserted before any entry.  No scancel/scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-19800}
GEN=${E31DS_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
R=$E31/results/DS
mkdir -p $R
cd $E31/code/DS
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  gen $GEN  restart ${SLURM_RESTART_COUNT:-0}"
N=$($PY e31_ds.py --remaining); NX=$($PY e31_ds.py --next); echo "== remaining before: $N (next: ${NX:-none})"
if [ -n "$NX" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 12 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable -J ${SLURM_JOB_NAME} -p ${SLURM_JOB_PARTITION} --export=ALL,E31DS_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} ds_job.slurm) \
    && echo "== successor $j" && echo "$j ${SLURM_JOB_NAME} gen $((GEN+1)) $(date)" >> $R/JOBS
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_ds.py ds_job.slurm $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e31_ds.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e31_ds.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
N=$($PY e31_ds.py --remaining); echo "== remaining after: $N  $(date)"
exit 0
