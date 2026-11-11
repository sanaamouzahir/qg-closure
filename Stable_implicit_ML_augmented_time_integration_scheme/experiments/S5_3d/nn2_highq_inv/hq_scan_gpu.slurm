#!/bin/bash
#SBATCH -J hq_scan
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=node3006,node4207,node4203
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv/log/hq_scan_gpu.%j.log
# High-q failure investigation (11 Nov): per-record diagnostics + net forward (GPU JAX, 8 processes share one GPU) over every out-of-loop record.
# Resumable: each shard appends to rows_<i>.jsonl and skips records already written.
set -u
B=/orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv
export S5_CODE_ROOT=/home/sanaamz/s5_trees/e1823c11/Stable_implicit_ML_augmented_time_integration_scheme
export N2V2_PRESET=g10p
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
R=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced
M=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v22_out/pool/models/n2v2_out
O=$B/out_scan
echo "host $(hostname) start $(date -u) code sha $(sha256sum $B/code/hq_scan.py)"
NS=8
for i in $(seq 0 $((NS-1))); do
  $PY $B/code/hq_scan.py scan --root $R/trainer_root --steps $R/steps --model $M --out $O --shard $i --nshard $NS \
     > $B/log/hq_scan_shard${i}.${SLURM_JOB_ID}.log 2>&1 &
done
wait
$PY $B/code/hq_scan.py merge --out $O
echo "end $(date -u)"
