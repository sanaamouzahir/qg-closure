#!/bin/bash
#SBATCH -J e6b_gate
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E6b_stabilised_step/logs/slurm/%x.%j.log
# E6b GPU gate job (J2: preemptable L40S, never takes E6's slots): SPEC, W1b, P0, W2b.  Submitted by e6b_keeper while
# GATE_GPU entries are pending; resumable (recorded entries skipped), requeued on preemption.
set -u
export E6B_JOB_T0=$(date +%s)
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/E6b_stabilised_step/code
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.json *.slurm *.sh PROVENANCE.txt 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$PY e6b_driver.py --gate-only --guard-s 19800
r=$?
$PY e6b_cpu.py || true
$PY e6b_status.py || true
$PY e6b_report.py || true
echo "== exit $r  $(date)"
exit $r
