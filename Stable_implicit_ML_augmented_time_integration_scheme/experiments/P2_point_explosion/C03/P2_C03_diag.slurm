#!/bin/bash
#SBATCH -J p2_C03_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x.%j.log
# P2 lane C03: re-run the sec.-8 diagnostics alone (CPU) on an existing results_64/.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/C03
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm *.json
$D/env/bin/python diagnostics.py --results results_64 --case case_C03_64.json --numerical numerical_setup.json
r=$?
echo "== exit $r  $(date)"
exit $r
