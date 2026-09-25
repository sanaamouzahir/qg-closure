#!/bin/bash
#SBATCH -J p2_C03m_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o ../logs/%x.%j.log
# layout v2 (2026-09-25): sbatch this file FROM its code/ folder (the -o path resolves against the submit
# dir) -> Slurm logs land in <run>/logs/.
# P2 lane C03_mu1em6 (C03 with mu = 1.0e-6): re-run the sec.-8 diagnostics alone (CPU) on this run's existing outputs (run root = ..; layout v2).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/cases/blast_g1.667_kappa0.0216T3_mu1e-6_T01e-3/runs/N64_t1.2/code
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm ../setup/case_*.json ../setup/numerical_setup.json
$D/env/bin/python diagnostics.py --run-dir .. --case ../setup/case_C03_mu1em6_64.json --numerical ../setup/numerical_setup.json
r=$?
echo "== exit $r  $(date)"
exit $r
