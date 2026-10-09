#!/bin/bash
#SBATCH -J e26_end
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E26_linear_weights_fair/logs/%x.%j.log
# E26 CPU end-of-chain job: tables (per case: scheme vs RK3 vs corrected split vs reference, order, largest guarded step,
# equal-error / equal-cost, answer checks, diagnostic arms, consistency checks), STATUS.md, then FINAL_DONE.  No jax.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E26=$D/experiments/E26_linear_weights_fair
PY=$D/env/bin/python
cd $E26/code
$PY e26_tables.py $E26/results $E26/report/E26_tables.md $E26/results/STATUS.md && echo "== tables built" \
  || { echo "== tables FAILED"; echo "# E26 status: tables FAILED (job ${SLURM_JOB_ID}, $(date))" > $E26/results/STATUS.md; }
date > $E26/results/FINAL_DONE
exit 0
