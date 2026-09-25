#!/bin/bash
#SBATCH -J p2_C3g125b3_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane C3_g125_b3 (C3_mu1em6 rerun, gamma = 1.25, R = 0.8, kappa0 = 0.768 = beta 3 held): re-run the sec.-8 diagnostics alone (CPU) on this run (run root = ..).  From code/: sbatch P2_C3_g125_b3_diag.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/cases/blast_g1.25_kappa0.768T3_mu1e-6_T01e-3/runs/N64_t1.2/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
$D/env/bin/python diagnostics.py --run-dir ..
r=$?
echo "== exit $r  $(date)"
exit $r
