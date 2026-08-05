#!/bin/bash
#SBATCH -J nr_decorr
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 06:00:00
#SBATCH --mem=24G
#SBATCH -o slurm_logs/nr_decorr.%j.out
#SBATCH --mail-user=sanaamz@mit.edu --mail-type=FAIL
set -e
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
python nr_decorr_coarse.py ~/qg-data/SGS_closure_ensemble_noreflection/FPC-const \
  DNS_LES_s8_specg_jac32_dl15.npz 45.0 15.0 100
