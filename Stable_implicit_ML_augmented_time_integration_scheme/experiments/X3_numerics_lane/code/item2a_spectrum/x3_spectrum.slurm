#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X3_numerics_lane/logs/%x.%j.log
# X3 item 2(a): spectrum of dt L from the PRODUCTION heat jvp on H1_128, Q1a_128, HOT_64 (PREPARED, NOT LAUNCHED).
# Submit FROM experiments/X3_numerics_lane/code/item2a_spectrum/ (coordinator, after deploying this folder + the runner):
#   sbatch -J x3_spec --nice=200 x3_spectrum.slurm
# Order: (0) provenance stamp; (1) identity cell SMOKE|TGVm_64|x10|n34 through the runner (FRESH id, lead registry) + x3_idcheck.py gate (STOP unless the
# three errors match to all digits); (2) x3_spectrum_gpu.py: per case a JAX-vs-numpy self-check FIRST (exit 5 = stop),
# then ARPACK.  Payloads are .py files (L017: no heredoc python).  No scancel / scontrol.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
X3=$D/experiments/X3_numerics_lane
E31C=$D/experiments/E31_lock_scheme/code
PY=$D/env/bin/python
mkdir -p $X3/logs $X3/results/item2a
cd $X3/code/item2a_spectrum
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU:\", d.device_kind)" || { echo "== NO GPU: refuse"; exit 3; }
( cd $D && git rev-parse HEAD ) > $X3/results/item2a/provenance_${SLURM_JOB_ID}.txt
sha256sum x3_spectrum.py x3_spectrum_gpu.py x3_idcheck.py x3_spectrum.slurm $E31C/e31_run.py >> $X3/results/item2a/provenance_${SLURM_JOB_ID}.txt
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export E31_LANE=R
( cd $E31C && $PY e31_run.py --entry "SMOKE__TGVm_64__x10__n34" )
$PY x3_idcheck.py n34 || { echo "== identity cell not bit-identical: STOP"; exit 4; }
$PY x3_spectrum_gpu.py H1_128 Q1a_128 HOT_64
rc=$?
echo "== x3_spectrum_gpu exit $rc  $(date)"
exit $rc
