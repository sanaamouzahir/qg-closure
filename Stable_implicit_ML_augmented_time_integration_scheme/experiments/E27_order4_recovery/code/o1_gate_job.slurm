#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=100
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/logs/%x.%j.log
# E27 lane O1 GATE chain (submit FROM code/: sbatch -J e27_GATE o1_gate_job.slurm). Gate cells of the adopted set
# (results/GATE/config.json): determinism pair, ladders, answer checks (o1_gate.py).
# ONE FRESH PYTHON PROCESS PER ENTRY.
# work left -> ONE successor (afterany), generation cap 12; an entry that ends without a record stops
# the job (successor retries; <= 3 attempts per entry); tables are built on the laptop from the fetched entries.
# nice 100 (Sanaa 2026-10-09: order-4 recovery first).  No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
GEN=${GATE_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E27=$D/experiments/E27_order4_recovery
PY=$D/env/bin/python
R=${GATE_RES:-$E27/results/GATE}
mkdir -p $R
cd $E27/code
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== GATE_CASES=${GATE_CASES:-all}"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  gen $GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh ../results/O1/sets/*.json ../results/GATE/config.json $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
N=$($PY o1_gate.py --remaining); NX=$($PY o1_gate.py --next); echo "== remaining before: $N (next: ${NX:-none})"
if [ -n "$NX" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 12 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable --nice=100 -J ${SLURM_JOB_NAME} --export=ALL,GATE_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} o1_gate_job.slurm) \
    && echo "== successor $j" && echo "$j GATE gen $((GEN+1)) $(date)" >> $R/JOBS
fi
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY o1_gate.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY o1_gate.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
N=$($PY o1_gate.py --remaining); echo "== remaining after: $N"
if { [ "${N:-0}" -eq 0 ] || [ "$GEN" -ge 12 ]; } && mkdir $R/END_SUBMITTED_${SLURM_JOB_NAME} 2>/dev/null; then
  rmdir $R/END_SUBMITTED_${SLURM_JOB_NAME}; echo "== chain done (tables are built on the laptop)"
fi
exit 0
