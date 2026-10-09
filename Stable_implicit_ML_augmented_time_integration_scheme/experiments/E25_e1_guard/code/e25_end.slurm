#!/bin/bash
#SBATCH -J e25_end
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E25_e1_guard/logs/%x.%j.log
# E25 CPU end-of-chain job: tables (guard vs E15 / E16 / E21, cell by cell), STATUS.md, run rows, then FINAL_DONE.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E25=$D/experiments/E25_e1_guard
PY=$D/env/bin/python
cd $E25/code
$PY e25_tables.py $E25/results $D/experiments/E15_final_config_validation/results $D/experiments/E16_positivity_and_heat_limit/results \
  $E25/report/E25_tables.md $E25/results/STATUS.md && echo "== tables built" || { echo "== tables FAILED"; echo "# E25 status: tables FAILED (job ${SLURM_JOB_ID}, $(date))" > $E25/results/STATUS.md; }
date > $E25/results/FINAL_DONE
exit 0
