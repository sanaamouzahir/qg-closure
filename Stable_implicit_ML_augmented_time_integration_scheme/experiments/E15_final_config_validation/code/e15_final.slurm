#!/bin/bash
#SBATCH -J e15_final
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E15_final_config_validation/logs/slurm/%x.%j.log
# E15 final job (CPU, no jax): tables and plots from every recorded entry.  Submitted once by the last case chain.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E15=$D/experiments/E15_final_config_validation
cd $E15/code
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum *.py
$PY e15_tables.py $E15/results $D/experiments/E12_cheap_variant_decisive/results $E15/report/E15_tables.md && echo "== tables built" || echo "== tables FAILED"
$PY e15_plots.py $E15/results $D/experiments/E12_cheap_variant_decisive/results $E15/report/plots $E15/report/E15_curves.json && echo "== plots built" || echo "== plots FAILED"
date > $E15/results/FINAL_DONE
exit 0
