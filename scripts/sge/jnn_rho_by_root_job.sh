#!/bin/bash
#$ -S /bin/bash
#$ -q all.q
#$ -j y
#$ -cwd
#$ -V
#$ -t 1-8
# per-(member,dT) rho table (Sanaa 2026-07-27): array job, 8 chunks over the
# 41 sweep roots. $1 = ckpt, $2 = roots-from config.json, $3 = out dir.
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
QG=/gdata/projects/ml_scope/Closure_modeling/QG-closure
source $QG/qg-env/bin/activate
cd $QG/qg-wiener-conditioning/training
python -u ../diagnostics/jnn_rho_by_root.py --ckpt "$1" --roots-from "$2" \
    --out-dir "$3" --chunk-id "$SGE_TASK_ID" --n-chunks 8 --n-iter 40
