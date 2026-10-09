#!/bin/bash
#SBATCH -J e27_end
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/logs/%x.%j.log
# E27 CPU end-of-chain job: A4 tables -> report/A4_tables.md, then results/A4/FINAL_DONE.  No jax.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E27=$D/experiments/E27_order4_recovery
PY=$D/env/bin/python
cd $E27/code
$PY e27_a4_tables.py $E27/results/A4 $E27/report/A4_tables.md && echo "== tables built" || echo "== tables FAILED"
date > $E27/results/A4/FINAL_DONE
exit 0
