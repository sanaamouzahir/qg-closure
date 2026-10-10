#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=100
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/logs/%x.%j.log
# E27 lane C1 cheap-starter chain (submit FROM code/: sbatch -J e27_C1 c1_job.slurm).  ONE GPU, nice 100 (modest vs A1; was 1000 behind
# lane O1's gate jobs).  Runs results/C1_pf_ts1, C1_pf_ts2 (pe_pfloor = phase-2 base), C1_ts1, C1_ts2 (pe_run) (c1_gate.py; entry dispatch = o1_gate.py's), one fresh
# python process per entry; one successor (afterany) while work is left, generation cap 6.  No scancel / scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
GEN=${C1_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E27=$D/experiments/E27_order4_recovery
PY=$D/env/bin/python
cd $E27/code
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  gen $GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum c1_gate.py o1_gate.py o1_gpu.py e27_gpu.py c1_job.slurm ../results/O1/sets/pe_run.json ../results/C1_*/config.json ../results/O1/sets/pe_pfloor.json $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
left=0
for S in ${C1_DIRS:-C1_pf_ts1 C1_pf_ts2 C1_ts1 C1_ts2}; do
  export GATE_RES=$E27/results/$S
  last=""
  while true; do
    el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break 2; }
    e=$($PY c1_gate.py --next)
    [ -z "$e" ] && break
    if [ "$e" = "$last" ]; then echo "== $S $e not recorded after its run: next starter"; break; fi
    echo "== $S entry $e  $(date)"; $PY c1_gate.py --entry "$e"; echo "== $S entry $e exit $?  $(date)"
    last=$e
  done
done
for S in ${C1_DIRS:-C1_pf_ts1 C1_pf_ts2 C1_ts1 C1_ts2}; do n=$(GATE_RES=$E27/results/$S $PY c1_gate.py --remaining); left=$((left + n)); echo "== $S remaining $n"; done
if [ "$left" -gt 0 ] && [ "$GEN" -lt 6 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable --nice=100 -J ${SLURM_JOB_NAME} --export=ALL,C1_GEN=$((GEN+1)) c1_job.slurm) && echo "== successor $j" \
    && echo "$j C1 gen $((GEN+1)) $(date)" >> $E27/results/C1_ts1/JOBS
fi
exit 0
