#!/bin/bash
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
# pa_vtable.slurm -- the V2 price tables of family A (pa_vtable.py), ONE process ALONE on the card, cases in sequence
# (each finished table is skipped on a requeue), then the CPU pricing of every A run (pa_price.py) from the runs' own
# ledgers.  Env: RUN (campaign_3d_2, read only), OUT (new folder), S5_CODE_ROOT, PA_TREE.
set -u
: "${RUN:?}" "${OUT:?}" "${S5_CODE_ROOT:?}" "${PA_TREE:?}"
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
K=$S5_CODE_ROOT/experiments/S5_3d/paper_anchored_herm_20261206
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
mkdir -p $OUT/log
echo "== pa_vtable START $(date) $(hostname) job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0}"
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $PA_TREE" ] || { echo "== STOP: tree != PA_TREE"; exit 2; }
CH=""
trap 'echo "== USR1/TERM $(date): requeue"; [ -n "$CH" ] && kill -TERM $CH; scontrol requeue $SLURM_JOB_ID; exit 0' USR1 TERM
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2 IL_DATA_ROOT=$OUT/il_data
. $R2/il2_env.sh
export JAX_ENABLE_X64=1 JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee -a $OUT/log/gpu.txt
XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $K/pa_gpu_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
cd $S5_CODE_ROOT
for C in A1 A2 A3 A4 A5; do
  $PY -B $K/pa_vtable.py --run $RUN --case $C --out $OUT >> $OUT/log/vtable_$C.log 2>&1 &
  CH=$!; wait $CH; rc=$?; CH=""
  echo "== table $C rc $rc $(date)"; [ $rc = 0 ] || { echo "== STOP: table $C"; exit 4; }
done
JAX_PLATFORMS=cpu $PY -B $K/pa_price.py --run $RUN --wp $OUT --out $OUT/price_A.csv > $OUT/log/price.log 2>&1
echo "== price rc $? $(date)"; tail -22 $OUT/log/price.log
echo "== pa_vtable END $(date)"
