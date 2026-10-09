#!/bin/bash
#SBATCH -J e16_final
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E16_positivity_and_heat_limit/logs/slurm/%x.%j.log
# E16 final job (CPU, no jax): tables and plots from every recorded entry.  Submitted once by the last case chain.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E16=$D/experiments/E16_positivity_and_heat_limit
cd $E16/code
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum *.py
OLD=$D/experiments/E11_overnight_autonomy/results/trackD/d6c/entries/D__D2__H1_128__M1000__n20__pc-l6c.json
$PY e16_tables.py $E16/results $E16/report/E16_tables.md $OLD && echo "== tables built" || echo "== tables FAILED"
$PY e16_plots.py $E16/results $E16/report/plots && echo "== plots built" || echo "== plots FAILED"
date > $E16/results/FINAL_DONE
exit 0
