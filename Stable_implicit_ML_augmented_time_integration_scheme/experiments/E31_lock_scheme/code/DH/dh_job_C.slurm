#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/DH/%x.%j.log
# E31 lane DH chain C (mit_normal_gpu, coordinator 2026-10-13 02:00): DH_CHAIN=C order (RK3 h, h/2 + REFCHK per case, then split ladders + own max, then RK3 ladders + one-step cells). Submit FROM code/DH: sbatch -J e31dhC dh_job_C.slurm
# ONE preemptable L40S slot (ORDERS v2).  Preemption REQUEUES this job: every entry is skip-if-done and resumable
# (reference states are their own checkpoints; timed marches checkpoint every 10 min), attempts capped at 10.
# ONE FRESH PYTHON PROCESS PER ENTRY.  Work left -> ONE successor (afterany) while none is pending, generation cap 40.
# GPU visibility asserted before any entry.  No scancel/scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-19800}
GEN=${DH_GEN:-1}
export DH_CHAIN=C
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
R=$E31/results/DH
mkdir -p $R
cd $E31/code/DH
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  gen $GEN  restart ${SLURM_RESTART_COUNT:-0}"
N=$($PY e31_dh.py --remaining); NX=$($PY e31_dh.py --next); echo "== remaining before: $N (next: ${NX:-none})"
if [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 40 ] && [ -z "$(squeue -u $USER -h -n e31dhC -t PD)" ]; then
  j=$(sbatch --parsable -J e31dhC --export=ALL,DH_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} $( [ -z "$NX" ] && echo --begin=now+20minutes ) dh_job_C.slurm) \
    && echo "== successor $j" && echo "$j e31dhC gen $((GEN+1)) $(date)" >> $R/JOBS
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_dh.py dh_job.slurm $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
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
