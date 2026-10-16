#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# V2 VERSIONED CHAIN (2026-10-16, built from e31_job.slurm sha e96b6686 by sed): e31_run.py -> e31_run_v2.py (WRES fix-record repair) and itself as
# successor script, so chains on e31_run.py@dfcedb81 are never touched.  Lane RV2 (results/RV2).
# E31 Stage-0 runner chain (shared: lanes R, S, K).  Submit FROM code/:
#   sbatch -J e31_R --export=ALL,E31_LANE=R e31_job_v2.slurm            (mit_normal_gpu, as above)
#   sbatch -J e31_K -p mit_preemptable --requeue --export=ALL,E31_LANE=K e31_job_v2.slurm
# Runs the lane's queue (code/queue_<lane>.txt or E31_QUEUE) one FRESH python process per entry, skip-if-done, live-job
# claims (two chains of one lane never run the same entry).  Work left -> ONE successor (afterany, same partition and
# job name), generation cap 400 (whole chained queue, ~5.5 h per job).  GPU visibility asserted before any entry.  No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-19800}
export E31_LANE=${E31_LANE:-R}
GEN=${E31_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
mkdir -p $E31/results/$E31_LANE $E31/logs
cd $E31/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  lane $E31_LANE  gen $GEN  queue ${E31_QUEUE:-queue_$E31_LANE.txt}"
N=$($PY e31_run_v2.py --remaining); NX=$($PY e31_run_v2.py --next); echo "== remaining before: $N (next: ${NX:-none})"
[ -z "$NX" ] && exit 0
if [ "${N:-0}" -gt 1 ] && [ "$GEN" -lt 400 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable -J ${SLURM_JOB_NAME} -p ${SLURM_JOB_PARTITION} --nice=${E31_NICE:-0} --export=ALL,E31_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e31_job_v2.slurm) \
    && echo "== successor $j" && echo "$j ${SLURM_JOB_NAME} gen $((GEN+1)) $(date)" >> $E31/results/$E31_LANE/JOBS
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e31_run_v2.py e31_job_v2.slurm gatecfg/config.json
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e31_run_v2.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e31_run_v2.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
echo "== remaining after: $($PY e31_run_v2.py --remaining)  $(date)"
exit 0
