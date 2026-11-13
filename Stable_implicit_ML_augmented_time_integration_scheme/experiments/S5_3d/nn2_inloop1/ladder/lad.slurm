#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 16
#SBATCH --mem=150G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J il_ladder
#SBATCH --open-mode=append
# HERM vs HERMES dt ladder (Sanaa 13 Nov, plan accepted). Phases: 1 price table (alone), 2 the ladder (packed), 3 the
# per-pass record, then table A + check.  Every phase resumable (done markers); USR1 -> requeue; final check fails the
# job (rc 1) when any planned item lacks its marker.
set -u
DATA=/orcd/scratch/orcd/010/sanaamz/inloop1/run_1
OUT=$DATA/ladder; WORK=$OUT/work
export IL_DATA_ROOT=$DATA S5_CODE_ROOT=/home/sanaamz/s5_trees/${LAD_TREE:?LAD_TREE}/Stable_implicit_ML_augmented_time_integration_scheme
. /orcd/pool/005/sanaamz/S5_3d/nn2_inloop1/job_e1084680/il_env.sh
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
L=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/ladder/lad.py
mkdir -p $OUT/log
CH=""
trap 'echo "== USR1 $(date): requeue"; [ -n "$CH" ] && kill -TERM $CH 2>/dev/null; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
run() { "$@" & CH=$!; wait $CH; local rc=$?; CH=""; return $rc; }
cd $S5_CODE_ROOT
echo "== ladder $(date) $(hostname) tree $(head -1 COMMIT.txt) segment ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
for c in KHr_64 TGVL_64; do
  run $PY -B $L table --out $OUT --work $WORK --case $c || { echo "== STOP: table $c"; exit 1; }
done
run $PY -B $L runs --out $OUT --nproc ${LAD_NPROC:-10} --mem-fraction ${LAD_MF:-0.085} || { echo "== STOP: runs"; exit 1; }
for c in KHr_64 TGVL_64; do for arm in HERM HERMES; do
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 run $PY -B $L perpass --out $OUT --case $c --arm $arm > $OUT/log/perpass_${c}_${arm}.log 2>&1 \
    || echo "== perpass $c $arm rc $? (see log; the final check counts it)"
done; done
run $PY -B $L report --out $OUT || echo "== report rc $?"
run $PY -B $L check --out $OUT; rc=$?
echo "== ladder end rc $rc $(date)"
exit $rc
