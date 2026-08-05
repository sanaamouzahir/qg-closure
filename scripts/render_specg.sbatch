#!/bin/bash
#SBATCH -J render_specg
#SBATCH -p mit_normal
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/render_specg.%j.out
#SBATCH --mail-user=sanaamz@mit.edu --mail-type=FAIL
# ORCD-side certification-plot rendering (Sanaa rule 2026-08-05: plots on
# ORCD). Payload render_plots_specg.py deployed by scp (L017), self-contained
# numpy/matplotlib, pilot plots_specg layout under each synced member dir.
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
D=~/qg-data/SGS_closure_ensemble_noreflection
python -u render_plots_specg.py \
  $D/FPC-const $D/FPC-ou $D/FPC-ramp $D/FPC-sine $D/FPC-telS-A \
  $D/FPCape-const $D/FPCape-ou $D/FPCape-ramp $D/FPCape-sine \
  $D/FPCape-sine_Phalf $D/FPCape-tel $D/FPSub-sail $D/FPSub_3900 \
  $D/FPSub-sail_3900
