#!/bin/bash
#SBATCH -J p1_10k0_run64
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P1 lane 10k0 production (P1_SPEC.md sec. 7): 64^3 simulate() to t=2, h5 -> conservative .npy,
# t_f on the t=1.0 snapshot, then sec.-8 diagnostics in the same job.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/code
cd $E
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017: local git commit of the deployed source)"
cat PROVENANCE.txt
echo "== provenance (L017: sha of every deployed payload file)"
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
$PY build_case.py --tgv $D/JAXFLUIDS/examples/examples_3D/01_tgv/numerical_setup.json --check || { echo "== FATAL build_case mismatch"; exit 3; }
$PY run_pilot.py --n 64 --tf-time 1.0 --ntimed 10
r=$?
echo "== run_pilot exit $r  $(date)"
[ $r -eq 0 ] || exit $r
$PY diagnostics.py --run-dir .. --case ../setup/case_10k0_64.json --numerical ../setup/numerical_setup.json
r=$?
echo "== diagnostics exit $r  $(date)"
exit $r
