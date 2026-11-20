#!/bin/bash
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# hl9_diag.slurm -- DIAGNOSTIC ONLY (Sanaa 20 Nov "Diagnose + deliver 15"): the item-7 NaN (HERMES lock6, KHr_64, N 520, step 109,
# the first net call) rerun into a NEW folder HL with the observation hook hl_diag8.py armed (HL_DIAG_NET=1); no scheme or
# net arithmetic changed.  Stops after 111 counted steps.  Everything else (checks, environment) = hl8_gpu.slurm.
# Header / stop path / watchdog OFF / pool trace / L40S + GPU smoke = hl_gpu.slurm.  First start: the tree and the code
# sha (hl9_code_files.txt) are recorded in HL; every later segment checks them (sha256sum -c).
# Env (sbatch --export): HL (new folder), S5_CODE_ROOT, RUN1 (the conduction sweep's run_1, read only), RUN7 (the
# ruling-7 run folder, read only: its CODE_SHA256_hl.txt = the lock's file shas).
set -u
echo "== hl9 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${HL:?}" "${S5_CODE_ROOT:?}" "${RUN1:?}"
export HL_DIAG_NET=1
C=$S5_CODE_ROOT/experiments/S5_3d/hermlocked
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$HL/il_data
mkdir -p $HL/done $HL/log
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap "" USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 60); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"
  exit 0
}
trap "stop_requeue USR1" USR1
trap "stop_requeue TERM" TERM
export RUN_TREE_COMMIT=$(head -1 $S5_CODE_ROOT/COMMIT.txt | awk '{print $2}')
if [ ! -f $HL/TREE_hl.txt ]; then
  echo "$RUN_TREE_COMMIT" > $HL/TREE_hl.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $C/hl9_code_files.txt) ) > $HL/CODE_SHA256_hl.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$RUN_TREE_COMMIT" = "$(cat $HL/TREE_hl.txt)" ] || { echo "== STOP: tree $RUN_TREE_COMMIT != TREE_hl.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $HL/CODE_SHA256_hl.txt ) || { echo "== STOP: deployed code sha (hl8)"; exit 2; }
if [ -f $HL/STAGED_SHA256.txt ]; then ( cd $HL && sha256sum -c --quiet $HL/STAGED_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }; fi
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT G10P_SRC_OUT G10P_SRC_WORK   # per case in the child env (hl_job8.case_env8); in-run pricing OFF
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export JAX_COMPILATION_CACHE_DIR=$HL/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1
echo "item7 tree $RUN_TREE_COMMIT job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date)" >> $HL/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $HL/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $HL/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $HL/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
$PY -B $C/hl_diag8.py --hl $HL --run1 $RUN1 --case KHr_64 --N 520 --arm hermes_lock6 --out-root $HL/run --max-steps 111 >> $HL/log/diag.log 2>&1 &
CH=$!; wait $CH; rc=$?; CH=""
kill $MONP 2>/dev/null
echo "== hl9 END rc $rc $(date)"
exit $rc
