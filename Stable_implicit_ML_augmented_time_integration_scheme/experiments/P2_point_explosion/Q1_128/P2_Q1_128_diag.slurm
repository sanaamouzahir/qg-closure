#!/bin/bash
#SBATCH -J p2_Q1_128_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane Q1_128: sec.-8 diagnostics + compare_centre.py (CPU) on results_<N>/ (default 128).  sbatch P2_Q1_128_diag.slurm [128]
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/Q1_128
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
NN=${1:-128}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm *.json
$D/env/bin/python diagnostics.py --run-dir results_$NN
r=$?
echo "== diagnostics exit $r  $(date)"
# lane Q1_128: centre/cavity comparison vs ../Q1/results_64 (read-only), same physical shell bins on both grids
$D/env/bin/python compare_centre.py --r128 results_$NN
r2=$?
echo "== compare_centre exit $r2  $(date)"
[ $r -ne 0 ] && exit $r
exit $r2
