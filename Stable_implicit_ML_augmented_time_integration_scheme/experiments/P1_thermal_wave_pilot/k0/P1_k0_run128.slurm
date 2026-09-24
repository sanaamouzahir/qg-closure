#!/bin/bash
#SBATCH -J p1k0r128
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x.%j.log
# P1 lane k0 production run at 128^3 (spec section 7): simulate + snapshot conversion + t_f, then section-8 diagnostics.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P1_thermal_wave_pilot/k0
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"; cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"; sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
sha256sum ../../E1_ad_rung_cost/e1_wrapper.py
$PY run_pilot.py --N 128 --ntimed 10
r=$?
echo "== run_pilot exit $r  $(date)"
if [ $r -ne 0 ]; then exit $r; fi
$PY diagnostics.py --run-dir results_128
r=$?
echo "== diagnostics exit $r  $(date)"
exit $r
