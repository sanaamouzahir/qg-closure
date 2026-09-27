#!/bin/bash
#SBATCH -J e3_move
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o /orcd/pool/005/sanaamz/E3/logs/%x.%j.log
# Move E3 runs/ from HOME to POOL (e3_move.py, sha-verified copy, then symlink).  Submit from /orcd/pool/005/sanaamz/E3/code.
# Log directory (mkdir -p before sbatch): /orcd/pool/005/sanaamz/E3/logs
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd /orcd/pool/005/sanaamz/E3/code
echo "== host $(hostname) $(date) job ${SLURM_JOB_ID}"; sha256sum e3_move.py e3_move.slurm
$D/env/bin/python e3_move.py "$@"
r=$?; echo "== exit $r $(date)"; exit $r
