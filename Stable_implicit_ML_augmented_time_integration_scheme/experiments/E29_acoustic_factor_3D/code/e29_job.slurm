#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=0
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E29_acoustic_factor_3D/logs/%x.%j.log
# E29 lane A1 chain (submit FROM code/: sbatch -J e29_A1 e29_job.slurm).  Base = gate set pe_pfloor + T-form 6c
# (coordinator 2026-10-10: E29 proceeds on the FAIL-BEST base, E29_PROCEED=1); entries of e29_gpu.py in order.
# ONE FRESH PYTHON PROCESS PER ENTRY; work left -> ONE successor (afterany), generation cap 12; an entry that ends
# without a record stops the job (<= 1 retry by the successor).  1 GPU; nice 0 (PHASE 2: A1 = GPU priority 1).  No scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
export E29_PROCEED=1
GEN=${E29_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E29=$D/experiments/E29_acoustic_factor_3D
PY=$D/env/bin/python
cd $E29/code
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  gen $GEN  partition ${SLURM_JOB_PARTITION:-?}  E29_CASES=${E29_CASES:-all}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm ../../E28_acoustic_factor_F123/code/e28_weights.py ../../E27_order4_recovery/results/O1/sets/pe_pfloor.json ../../E27_order4_recovery/code/o1_gate.py ../../E27_order4_recovery/code/o1_gpu.py
N=$($PY e29_gpu.py --remaining); NX=$($PY e29_gpu.py --next); echo "== remaining before: $N (next: ${NX:-none})"
if [ -n "$NX" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 12 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable --nice=${E29_NICE:-0} -p ${SLURM_JOB_PARTITION} -J ${SLURM_JOB_NAME} --export=ALL,E29_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e29_job.slurm) \
    && echo "== successor $j" && echo "$j E29 gen $((GEN+1)) $(date)" >> $E29/results/JOBS
fi
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e29_gpu.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run: stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e29_gpu.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
echo "== remaining after: $($PY e29_gpu.py --remaining)"
exit 0
