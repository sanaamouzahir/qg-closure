#!/bin/bash
#SBATCH -J p2_K1_30_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane K1_30 (kappa = 2.16*T; else = C3_mu1em6): re-run the sec.-8 diagnostics alone (CPU) on an existing results_<N>/.  sbatch P2_K1_30_diag.slurm [64]
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/K1_30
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
