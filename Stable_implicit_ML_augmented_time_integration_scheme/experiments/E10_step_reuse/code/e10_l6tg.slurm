#!/bin/bash
#SBATCH -J e10_l6tg
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E10_step_reuse/logs/slurm/%x.%j.log
# E10 Lever 6, Taylor-Green 128^3 M=20 base vs 6c (5 steps).  Submit FROM code/:  sbatch e10_l6tg.slurm
#   sbatch -J e10_lev1 --export=ALL,E10_STAGE=L1 e10_lev.slurm        (tau_in arms)
#   sbatch -J e10_lev3 --export=ALL,E10_STAGE=L3[,E10_PREC=<arm>] e10_lev.slurm   (cheaper chord-matrix products)
# One fresh python process per cell; entries recorded atomically in results/levers/entries; no successor.
# Stop: touch ../results/levers/STOP.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E10=$D/experiments/E10_step_reuse
cd $E10/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
ST=L6TG
mkdir -p $E10/results/levers/entries
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  stage $ST  prec ${E10_PREC:-cg1e-3}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm PROVENANCE.txt
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
for g in $($PY e10_lev6.py --set tg --entries); do
  [ -e $E10/results/levers/STOP ] && { echo "== STOP present"; break; }
  echo "== entry $g  $(date)"
  $PY e10_lev6.py --set tg --entry $g
  echo "== entry $g exit $?  $(date)"
done
R=$($PY e10_lev6.py --set tg --remaining); echo "== remaining $ST: $R"
[ "$R" = "0" ] && date > $E10/results/levers/${ST}_DONE
exit 0
