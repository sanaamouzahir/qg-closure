#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# E31 lane DS, E36 batch 1 (spec E36 v1 2.1): slab WENO5-Z references + comparators (SLABprm_64_wz), SELF-CHAINING.
# Submit FROM code/DS:  sbatch -J e31_DS36c --export=ALL,E31DS_CASES=SLABprm_64_wz ds_chain_E36.slurm
# Modelled on code/DH/dh_job_E36.slurm.  Work left -> ONE successor (afterany) while none of this name is pending,
# generation cap 40; when every remaining entry is claimed by another RUNNING job (e.g. ds_normal 25748826) the successor
# waits 20 min (--begin).  Entries: skip-if-done + live-job claims (e31_ds.py), one fresh python process per entry,
# REF resumes from its last saved state, attempts capped at 4.  GPU visibility asserted.  No scancel/scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-19800}
export E31DS_CASES=${E31DS_CASES:-SLABprm_64_wz}
GEN=${E31DS_GEN:-1}
NAME=${SLURM_JOB_NAME:-e31_DS36c}
D=${E31DS_ROOT:-~/Stable_implicit_ML_augmented_time_integration_scheme}
E31=$D/experiments/E31_lock_scheme
PY=${E31DS_PY:-$D/env/bin/python}
R=${E31DS_RES:-$E31/results/DS}
mkdir -p $R
cd $E31/code/DS
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  partition ${SLURM_JOB_PARTITION:-none}  gen $GEN  cases $E31DS_CASES"
N=$($PY e31_ds.py --remaining); NX=$($PY e31_ds.py --next); echo "== remaining before: $N (next: ${NX:-none})"
if [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 40 ] && [ -z "$(squeue -u $USER -h -n $NAME -t PD)" ]; then
  j=$(sbatch --parsable -J $NAME --export=ALL,E31DS_GEN=$((GEN+1)),E31DS_CASES=$E31DS_CASES --dependency=afterany:${SLURM_JOB_ID} $( [ -z "$NX" ] && echo --begin=now+20minutes ) ds_chain_E36.slurm) \
    && echo "== successor $j" && echo "$j $NAME gen $((GEN+1)) $(date)" >> $R/JOBS
fi
[ -n "${E31DS_DRY:-}" ] && { echo "== DRY: stop before GPU work"; exit 0; }
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_ds.py ds_chain_E36.slurm ../K/k_comp.py $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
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
