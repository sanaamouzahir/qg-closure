#!/bin/bash
#SBATCH -J e17_final
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --nice=300
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E17_tgv_linear_weights/logs/slurm/%x.%j.log
# E17 final job (CPU, no jax): tables, cross-reference difference and plots from every recorded entry.  Submitted once
# by the chain that finds the case done.  Re-runnable by hand (sbatch e17_final.slurm) to refresh the WENO-Z columns.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E17=$D/experiments/E17_tgv_linear_weights
cd $E17/code
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum *.py
$PY e17_tables.py $E17/results $E17/report/E17_tables.md $D/experiments/E12_cheap_variant_decisive/results $D/experiments/E15_final_config_validation/results /orcd/pool/005/sanaamz/E17/ref /orcd/pool/005/sanaamz/E12/ref && echo "== tables built" || echo "== tables FAILED"
$PY e17_plots.py $E17/results $E17/report/plots && echo "== plots built" || echo "== plots FAILED"
date > $E17/results/FINAL_DONE
exit 0
