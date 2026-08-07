#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 04:00:00
#SBATCH --mem=48G
#SBATCH -o slurm_logs/nr_hybrid.%j.out
#SBATCH --mail-user=sanaamz@mit.edu --mail-type=FAIL
set -e
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
# NOT 'hybrid': that string is also an NR_SGS closure-mode name, so
# meta code_sha read like a physics label (Sanaa 2026-08-07).
export NR_CODE_SHA=${NR_CODE_SHA:-nr_hybrid_sbatch}
echo "[job] $SLURM_JOB_ID $(date -Is) MEMBER=$MEMBER NR_SGS=$NR_SGS OUT=$NR_SGS_OUT PER=$PER"
python nr_perfect_run.py "$MEMBER" "$IC" DNS_LES_s8_specg_jac32_dl15.npz "$PER"
