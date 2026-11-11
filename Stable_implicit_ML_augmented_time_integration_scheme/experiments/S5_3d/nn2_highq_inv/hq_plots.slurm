#!/bin/bash
#SBATCH -J hq_plots
#SBATCH -p mit_preemptable
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:40:00
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv/log/hq_plots.%j.log
# High-q failure investigation (11 Nov): mid-plane / target-peak-plane slices of t, net p, t - p, d_k/max|d_k| (CPU JAX).
set -u
B=/orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv
export S5_CODE_ROOT=/home/sanaamz/s5_trees/e1823c11/Stable_implicit_ML_augmented_time_integration_scheme
export N2V2_PRESET=g10p
export JAX_PLATFORMS=cpu
PY=/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
M=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v22_out/pool/models/n2v2_out
echo "host $(hostname) start $(date -u) code sha $(sha256sum $B/code/hq_scan.py)"
$PY $B/code/hq_scan.py plots --model $M --out $B/out_plots --list $B/code/plot_list.txt
echo "end $(date -u) rc $?"
