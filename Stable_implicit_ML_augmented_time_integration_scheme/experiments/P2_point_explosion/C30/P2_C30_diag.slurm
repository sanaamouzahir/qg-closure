#!/bin/bash
#SBATCH -J p2_C30_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane C30 (C3_mu1em6 rerun, kappa0 = 2.16, beta = 30): re-run the sec.-8 diagnostics alone (CPU) on an existing results_<N>/.  sbatch P2_C30_diag.slurm [64]
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/C30
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
NN=${1:-64}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm *.json
$D/env/bin/python diagnostics.py --run-dir results_$NN
r=$?
echo "== exit $r  $(date)"
exit $r
