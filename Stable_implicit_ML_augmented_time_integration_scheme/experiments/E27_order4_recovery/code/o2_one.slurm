#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH --nice=500
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/logs/%x.%j.log
# E27 O2 single-entry job (coordinator 2026-10-10 15:30: fill normal-partition gaps behind A1 (nice 0) and C1 (nice <= 100)
# at nice 500; ONE entry per job so it never holds a GPU long).  Submit FROM code/:
#   sbatch -J o2_1 --export=ALL,O2_PROG=o2_stall.py,O2_ENTRY=MARCH__Q1a_128__x20__s2gfz o2_one.slurm
# No GPU visible -> nothing run, exit 3.  The entry's own skip-if-done / first-record-wins rules handle duplicates.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E27=$D/experiments/E27_order4_recovery
PY=$D/env/bin/python
cd $E27/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION:-?}  $O2_PROG $O2_ENTRY"
sha256sum $O2_PROG o2_stall.py o2_cg.py o2_one.slurm
if ! $PY -c "import jax, sys; sys.exit(0 if jax.devices()[0].platform != 'cpu' else 1)"; then
  echo "== JAX sees no GPU on $(hostname): nothing run"; exit 3
fi
$PY $O2_PROG --entry "$O2_ENTRY"; echo "== exit $?  $(date)"
