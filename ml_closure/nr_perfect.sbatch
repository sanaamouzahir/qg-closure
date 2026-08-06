#!/bin/bash
#SBATCH -J nr_perfect
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 06:00:00
#SBATCH --mem=48G
#SBATCH -o slurm_logs/nr_perfect.%j.out
#SBATCH --mail-user=sanaamz@mit.edu --mail-type=FAIL
set -e
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
export NR_CODE_SHA=${NR_CODE_SHA:-unset}
python nr_perfect_run.py ~/qg-data/SGS_closure_ensemble_noreflection/FPC-const \
  ~/qg-data/SGS_closure_ensemble_noreflection/FPC-const/fine_ic_t45p09.npz \
  DNS_LES_s8_specg_jac32_dl15.npz 21
