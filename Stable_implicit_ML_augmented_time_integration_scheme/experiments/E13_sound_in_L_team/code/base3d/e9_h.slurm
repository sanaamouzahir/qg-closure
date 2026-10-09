#!/bin/bash
#SBATCH -J e9_h
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/slurm/%x.%j.log
# E9 Part H: GPU diagnostic only (frozen-at-u_n primal residual vs production G on the Taylor-Green 128^3 M = 20
# deciding-run start; blast 64^3 M = 5 conditional).  Not the sound-in-L pilot; no production rule changed.
# Submit FROM code/partH/:   sbatch e9_h.slurm      One fresh python process per entry; atomic entries; no successor.
# Stop: touch ../../results/partH/STOP.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E9=$D/experiments/E9_sound_in_L
cd $E9/code/partH
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
mkdir -p $E9/results/partH/entries $E9/logs/slurm
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm PROVENANCE.txt
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $D/experiments/E10_step_reuse/code/e10_gpu.py $D/experiments/E10_step_reuse/code/e10_lev.py
for g in $($PY e9_h.py --entries); do
  [ -e $E9/results/partH/STOP ] && { echo "== STOP present"; break; }
  echo "== entry $g  $(date)"
  $PY e9_h.py --entry $g
  echo "== entry $g exit $?  $(date)"
done
R=$($PY e9_h.py --remaining); echo "== remaining: $R"
[ "$R" = "0" ] && date > $E9/results/partH/DONE
exit 0
