#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# cmp20_tab.slurm -- continuation of the comparator job after 29752695 (tables20 cap refused): cmp20_job2.py campaign2
# cmp20_job.py <MODE>: gate = stage20 -> dry20 -> smoke20; campaign = runs20 -> tables20 -> price20 (needs the gate ok
# at the same tree).  Done markers; resumable on requeue (USR1 600 s before the limit: children TERMed, requeue).
# Header / stop path / watchdog OFF / pool trace / L40S + GPU smoke = hl10_gpu.slurm.  First start: the tree and the code
# sha (cmp20_code_files.txt) are recorded in OUT; every later segment checks them (sha256sum -c).
# Env (sbatch --export): OUT (new folder on scratch, = -D), S5_CODE_ROOT (the deployed tree), MODE (gate | campaign).
set -u
echo "== cmp20 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0} mode ${MODE:-}"
: "${OUT:?}" "${S5_CODE_ROOT:?}"; MODE=campaign2
C=$S5_CODE_ROOT/experiments/S5_3d/cmp20
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
mkdir -p $OUT/done $OUT/log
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
# the folder's stamped tree (TREE_cmp20.txt) and code list are kept: every listed file must be byte-identical in THIS
# tree (sha256sum -c), the new files (cmp20b_code_files.txt) are recorded and checked in their own list; the steps run
# with RUN_TREE_COMMIT = the stamped tree (its done markers stay valid; its code is what runs, plus cmp20_job2.py)
NEW_TREE=$(head -1 $S5_CODE_ROOT/COMMIT.txt | awk '{print $2}')
[ -f $OUT/TREE_cmp20.txt ] || { echo "== STOP: no TREE_cmp20.txt (not a cmp20 folder)"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_cmp20.txt ) || { echo "== STOP: stamped code differs in this tree"; exit 2; }
if [ ! -f $OUT/TREE_cmp20b.txt ]; then
  echo "$NEW_TREE" > $OUT/TREE_cmp20b.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $C/cmp20b_code_files.txt) ) > $OUT/CODE_SHA256_cmp20b.txt || { echo "== STOP: code list b"; exit 2; }
fi
[ "$NEW_TREE" = "$(cat $OUT/TREE_cmp20b.txt)" ] || { echo "== STOP: tree $NEW_TREE != TREE_cmp20b.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_cmp20b.txt ) || { echo "== STOP: deployed code sha (b)"; exit 2; }
export RUN_TREE_COMMIT=$(cat $OUT/TREE_cmp20.txt)
if [ -f $OUT/STAGED_SHA256.txt ]; then ( cd $OUT && sha256sum -c --quiet $OUT/STAGED_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }; fi
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB      # per case in the child env (cmp20_job.case_env); in-run pricing OFF
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1
echo "cmp20 tree $RUN_TREE_COMMIT job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} mode $MODE $(date)" >> $OUT/log/provenance.txt
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUT/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $OUT/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.30
$PY -B $C/cmp20_job2.py campaign2 --out $OUT >> $OUT/log/$MODE.log 2>&1 &
CH=$!; wait $CH; rc=$?; CH=""
kill $MONP 2>/dev/null
echo "== cmp20 END mode $MODE rc $rc $(date)"
exit $rc
