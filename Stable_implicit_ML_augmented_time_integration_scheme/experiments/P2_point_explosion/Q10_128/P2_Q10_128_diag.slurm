#!/bin/bash
#SBATCH -J p2_Q10_128_diag
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x.%j.log
# P2 lane Q10_128: move the bitwise-equal forced restart outputs out of the h5 set (dedupe_restart_h5.py), then the
# sec.-8 diagnostics (CPU) on results_<N>/ (default 128).  sbatch P2_Q10_128_diag.slurm [128]
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/P2_point_explosion/Q10_128
cd $E
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
NN=${1:-128}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
cat PROVENANCE.txt
sha256sum *.py *.slurm *.json
$D/env/bin/python dedupe_restart_h5.py results_$NN || { echo "== FATAL dedupe"; exit 4; }
$D/env/bin/python diagnostics.py --run-dir results_$NN
r=$?
echo "== exit $r  $(date)"
exit $r
