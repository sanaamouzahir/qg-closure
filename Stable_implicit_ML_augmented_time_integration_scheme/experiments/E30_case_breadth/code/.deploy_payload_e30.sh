set -e; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E30_case_breadth; [ -L results ] || { echo results-not-a-symlink >&2; exit 4; }
mkdir -p code; cat > code/e30_job.slurm.deploytmp <<'__EOF_E30__'
#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --nice=1100
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E30_case_breadth/logs/%x.%j.log
# E30 case-breadth chain (lane R1).  Submit FROM code/:  sbatch -J e30_<tag> --export=ALL,E30_CASES=<c1:c2> e30_job.slurm
# mit_preemptable (coordinator 2026-10-10: R1 <= 2 GPUs there, L40S pinned; nice 1100 = behind O2 1000, R1 lowest priority).  Preemption REQUEUES this job: entries are
# atomic per process and skip-if-done (e30_gpu.py), attempts capped at 4.  ONE FRESH PYTHON PROCESS PER ENTRY.
# Work left -> ONE successor (afterany), generation cap 12.  GPU visibility asserted before any entry.  No scancel/scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
GEN=${E30_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E30=$D/experiments/E30_case_breadth
PY=$D/env/bin/python
R=$E30/results
cd $E30/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  gen $GEN  restart ${SLURM_RESTART_COUNT:-0}  E30_CASES=${E30_CASES:-all}"
N=$($PY e30_gpu.py --remaining); NX=$($PY e30_gpu.py --next); echo "== remaining before: $N (next: ${NX:-none})"
if [ -n "$NX" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 12 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable --nice=1100 -J ${SLURM_JOB_NAME} --export=ALL,E30_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e30_job.slurm) \
    && echo "== successor $j" && echo "$j ${SLURM_JOB_NAME} gen $((GEN+1)) $(date)" >> $R/JOBS
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e30_gpu.py e30_job.slurm ../results/OURS/config.json ../../E27_order4_recovery/code/{o1_gate.py,o1_gpu.py,e27_gpu.py,e25_guard_band_copy.py} ../../E27_order4_recovery/results/O1/sets/pe_pfloor.json $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e30_gpu.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e30_gpu.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
N=$($PY e30_gpu.py --remaining); echo "== remaining after: $N  $(date)"
exit 0
__EOF_E30__
mv -f code/e30_job.slurm.deploytmp code/e30_job.slurm
chmod +x code/*.sh code/*.slurm 2>/dev/null || true
sha256sum code/e30_job.slurm
