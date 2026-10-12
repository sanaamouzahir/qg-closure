#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH -J e31P_cost
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/logs/%x.%j.log
# E31 lane P item 3: complex-vs-real factor-solve cost cells (p_cost_gpu.py).  Restartable: every entry is one fresh
# process that writes its JSON atomically at the end; a requeued job skips recorded entries.  No scancel/scontrol.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E31=$D/experiments/E31_lock_scheme
PY=$D/env/bin/python
cd $E31/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  restarts ${SLURM_RESTART_COUNT:-0}"
export XLA_FLAGS="--xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
sha256sum p_cost_gpu.py p_realforms.py p_cost.slurm
for i in 1 2 3 4 5 6; do
  e=$($PY p_cost_gpu.py --next); [ -z "$e" ] && break
  echo "== entry $e  $(date)"; $PY p_cost_gpu.py --entry "$e"; rc=$?; echo "== entry $e exit $rc  $(date)"
  [ $rc -ne 0 ] && break
done
exit 0
