#!/bin/bash
#SBATCH -J hq_explain
#SBATCH -p mit_preemptable
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv/log/hq_explain.%j.log
# Task B (11 Nov): per-record high-wavenumber energy shares + worked examples (numpy only; resumable).
set -u
B=/orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv
PY=/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
T=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced/trainer_root/out
echo "host $(hostname) start $(date -u)"; sha256sum $B/code/hq_explain_job.py
$PY $B/code/hq_explain_job.py example --pred $B/out_scheme/pred --out $B/out_explain \
  --manifest /orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v22_out/pool/models/n2v2_out/manifest.json \
  --rec weak1=$T/test_rung/TGVL_64/N0065/r_157.npz good1=$T/test_rung/TGVL_64/N0065/r_147.npz; echo "example rc $?"
for i in 0 1 2 3 4 5 6 7; do
  $PY $B/code/hq_explain_job.py spectra --list $B/out_scan/per_record.csv --pred $B/out_scheme/pred --out $B/out_explain \
    --shard $i --nshard 8 > $B/log/hq_explain_shard$i.$SLURM_JOB_ID.log 2>&1 &
done; wait
cat $B/out_explain/spectra_*.jsonl | wc -l
echo "end $(date -u)"
