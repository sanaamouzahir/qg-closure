#!/bin/bash
#SBATCH -J e9_pilot
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/slurm/%x.%j.log
# E9 Part D GPU pilot (sound in L).  PREPARED, NOT SUBMITTED (coordinator: submit only when the user's sequence
# reaches the sound-in-L step).  Submit FROM code/partD_pilot/:   sbatch e9_pilot.slurm
# One fresh python process per entry; entries recorded atomically in results/partD/entries; no successor.
# Stop: touch ../../results/partD/STOP.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E9=$D/experiments/E9_sound_in_L
cd $E9/code/partD_pilot
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
mkdir -p $E9/results/partD/entries $E9/logs/slurm
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.json *.slurm
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $D/experiments/E10_step_reuse/code/e10_lev.py $D/experiments/E10_step_reuse/code/e10_gpu.py
for g in $($PY e9_pilot.py --entries); do
  [ -e $E9/results/partD/STOP ] && { echo "== STOP present"; break; }
  echo "== entry $g  $(date)"
  $PY e9_pilot.py --entry "$g"
  echo "== entry $g exit $?  $(date)"
done
R=$($PY e9_pilot.py --remaining); echo "== remaining: $R"
[ "$R" = "0" ] && date > $E9/results/partD/DONE
exit 0
