#!/bin/bash
#SBATCH -J p1_10k0_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P1 lane 10k0: re-run the sec.-8 diagnostics alone (CPU) on this run's existing outputs (run root = ..; layout v2).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P1_hotspots_thermal_wave/cases/hotspots3_Tmax10_sigma0.08_uniformP0.6_g1.667_kappa4.5e-6T3_mu2.1e-7/runs/N64_t2.0/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
$D/env/bin/python diagnostics.py --run-dir .. --case ../setup/case_10k0_64.json --numerical ../setup/numerical_setup.json
r=$?
echo "== exit $r  $(date)"
exit $r
