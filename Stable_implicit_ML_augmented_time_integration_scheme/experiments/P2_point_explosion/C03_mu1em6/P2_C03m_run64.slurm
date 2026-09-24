#!/bin/bash
#SBATCH -J p2_C03m_run64
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane C03_mu1em6 (C03 with mu = 1.0e-6) production (P2_SPEC.md sec. 7.2): 64^3 simulate() to t=1.2, h5 -> conservative .npy,
# t_f on the t=0.5 snapshot, then sec.-8 diagnostics in the same job.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/C03_mu1em6
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"
cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"
sha256sum *.py *.slurm *.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
$PY run_pilot.py --n 64 --tf-time 0.5 --ntimed 10
r=$?
echo "== run_pilot exit $r  $(date)"
[ $r -eq 0 ] || exit $r
$PY diagnostics.py --results results_64 --case case_C03_mu1em6_64.json --numerical numerical_setup.json
r=$?
echo "== diagnostics exit $r  $(date)"
exit $r
