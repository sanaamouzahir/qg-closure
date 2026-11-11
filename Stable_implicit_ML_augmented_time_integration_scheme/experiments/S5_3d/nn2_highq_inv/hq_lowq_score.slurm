#!/bin/bash
#SBATCH -J hq_lowqsc
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=node3006,node4207,node4203,node4106
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv/log/hq_lowqsc.%j.log
# Addition 1 scoring: the low-q (0.2-0.4) records -> hq_scan scan + pred (trainer tree e1823c11) -> scheme norm (data tree).
set -u
B=/orcd/pool/005/sanaamz/S5_3d/nn2_highq_inv
PY=/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
R=$B/run_lowq/trainer_root
M=/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/run_v22_out/pool/models/n2v2_out
O=$B/out_lowq
echo "host $(hostname) start $(date -u)"; sha256sum $B/code/hq_scan.py $B/code/hq_scheme.py
( export S5_CODE_ROOT=/home/sanaamz/s5_trees/e1823c11/Stable_implicit_ML_augmented_time_integration_scheme
  export N2V2_PRESET=g10p XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.1
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for i in 0 1 2 3; do
    $PY $B/code/hq_scan.py scan --root $R --steps $B/run_lowq/steps --model $M --out $O --shard $i --nshard 4 \
      > $B/log/hq_lowq_scan$i.$SLURM_JOB_ID.log 2>&1 &
    $PY $B/code/hq_scan.py pred --root $R --model $M --out $O --shard $i --nshard 4 \
      > $B/log/hq_lowq_pred$i.$SLURM_JOB_ID.log 2>&1 &
  done; wait
  $PY $B/code/hq_scan.py merge --out $O )
export S5_CODE_ROOT=/home/sanaamz/s5_trees/de0630ca/Stable_implicit_ML_augmented_time_integration_scheme
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$S5_CODE_ROOT/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$S5_CODE_ROOT/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1 LTJ_JOB=2
export G10P_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2
export G10P_SRC_WORK=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/work/run_ltj2
cd $S5_CODE_ROOT
rc=0
for C in KHr_64 TGVL_64; do
  $PY -B $B/code/hq_scheme.py --list $O/per_record.csv --pred $O/pred --out $O --lsq $B/code/lsq_weights.json --case $C
  r=$?; echo "case $C rc $r"; [ $r -gt $rc ] && rc=$r
done
echo "end $(date -u) rc $rc"; exit $rc
