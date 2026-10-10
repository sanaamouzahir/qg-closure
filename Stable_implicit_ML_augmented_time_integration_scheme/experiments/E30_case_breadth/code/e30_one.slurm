#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 00:45:00
#SBATCH --nice=800
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E30_case_breadth/logs/%x.%j.log
# E30 ONE-ENTRY job on mit_normal_gpu (coordinator 2026-10-10 15:10: preemptable starved; R1 at nice 800, behind A1 0,
# C1 <= 100, O2 500).  Each job runs exactly ONE entry (the first unrecorded one of E30_CASES, skip-if-done), after
# submitting ONE successor (afterany) while work remains -> at most one R1 job pending per chain.  The case subsets of
# these chains are disjoint from the mit_preemptable chains, so no entry can run twice.  Gen cap 300.  No scancel/scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-2400}
GEN=${E30_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E30=$D/experiments/E30_case_breadth
PY=$D/env/bin/python
R=$E30/results
cd $E30/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  gen $GEN  E30_CASES=${E30_CASES:-all}"
N=$($PY e30_gpu.py --remaining); e=$($PY e30_gpu.py --next); echo "== remaining: $N (this job: ${e:-none})"
[ -z "$e" ] && exit 0
if [ "${N:-0}" -gt 1 ] && [ "$GEN" -lt 300 ] && [ -z "$(squeue -u $USER -h -n ${SLURM_JOB_NAME} -t PD)" ]; then
  j=$(sbatch --parsable -J ${SLURM_JOB_NAME} --export=ALL,E30_GEN=$((GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e30_one.slurm) \
    && echo "== successor $j" && echo "$j ${SLURM_JOB_NAME} gen $((GEN+1)) $(date)" >> $R/JOBS
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e30_gpu.py e30_one.slurm ../results/OURS/config.json
echo "== entry $e  $(date)"; $PY e30_gpu.py --entry "$e"; echo "== entry $e exit $?  $(date)"
exit 0
