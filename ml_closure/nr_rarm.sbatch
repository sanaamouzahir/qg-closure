#!/bin/bash
#SBATCH -J nr_rarm
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH --mem=32G
#SBATCH -o slurm_logs/nr_rarm.%j.out
#SBATCH --mail-user=sanaamz@mit.edu --mail-type=FAIL
set -e
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
python nr_rarm_lockstep.py ~/qg-data/SGS_closure_ensemble_noreflection/FPC-const \
  ~/qg-data/SGS_closure_ensemble_noreflection/FPC-const/fine_ic_t45p09.npz \
  DNS_LES_s8_specg_jac32_dl15.npz 500
