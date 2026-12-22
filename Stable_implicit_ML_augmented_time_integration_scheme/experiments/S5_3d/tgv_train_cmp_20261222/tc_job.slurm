#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "HERM campaign 2-D"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=11:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
# tc_job.slurm -- the TGV training-case comparator job (22 Dec): ARK3 / ARK4 / RK3 on the 15 HERMES TGV training cases
# (tc_job.py all: stage -> smoke -> runs -> tables -> price -> report).  ONE L40S, children packed by measured memory.
# Resumable: phase markers, pool markers, run records (an existing N#####.json is read, never rerun).  USR1 600 s before
# the limit / TERM -> the driver TERMed (cs.run_dag stops its children), requeued: a second segment only if the first
# runs out (estimate: tc_plan.py / plan.json 'estimate').
# Writes ONLY under $OUT; reads the build roots named in plan.json (copied into $OUT/stage, sha-checked).
# Header / env / stop path = cmp20_gpu.slurm + sp_v2_job.slurm (code sha stamping, env block).
# Env (sbatch --export=ALL, no commas): OUT, S5_CODE_ROOT (the deployed tree), TC_TREE (its full commit).
set -u
echo "== tc_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${TC_TREE:?}"
SCR=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm
K=$S5_CODE_ROOT/experiments/S5_3d/tgv_train_cmp_20261222
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
case "$OUT" in /orcd/pool*) echo "== STOP: OUT on the pool"; exit 2 ;; esac
case "$OUT" in "$SCR"/tgv_train_cmp_?*) ;; *) echo "== STOP: OUT not $SCR/tgv_train_cmp_*"; exit 2 ;; esac
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $TC_TREE" ] || { echo "== STOP: tree != TC_TREE"; exit 2; }
mkdir -p $OUT/log $OUT/done || { echo "== STOP: mkdir $OUT"; exit 2; }
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap "" USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 90); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"
  exit 0
}
trap "stop_requeue USR1" USR1
trap "stop_requeue TERM" TERM
# ---- code stamp: the first segment records the tree + the code sha; every later segment checks them
if [ ! -f $OUT/TREE_tc.txt ]; then
  echo "$TC_TREE" > $OUT/TREE_tc.txt
  ( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/tc_code_files.txt) ) > $OUT/CODE_SHA256_tc.txt || { echo "== STOP: code list"; exit 2; }
fi
[ "$TC_TREE" = "$(cat $OUT/TREE_tc.txt)" ] || { echo "== STOP: tree $TC_TREE != TREE_tc.txt"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_tc.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
if [ -f $OUT/STAGED_SHA256.txt ]; then ( cd $OUT && sha256sum -c --quiet $OUT/STAGED_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }; fi
# ---- the pure unit tests FIRST, under env -i (no job variable, no jax)
( cd $S5_CODE_ROOT && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_tc.py ) \
    > $OUT/log/unit_tests_${SLURM_RESTART_COUNT:-0}.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests_${SLURM_RESTART_COUNT:-0}.log; exit 2; }
tail -1 $OUT/log/unit_tests_${SLURM_RESTART_COUNT:-0}.log
# >>> env block: sp_v2_job.slurm, line for line (+ SP_V2_REG / TC_TEST_PEAK unset: set per child / laptop only)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE   # per task in the child env
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
unset LK_TEST_PEAK LK_TEST_NPROC LK_TEST_CASES LK_TEST_LADDER LK_TEST_TASKS CS_CARD_MIB TG2_TEST_RUNGS TG2_TEST_MAX_STEPS
unset IL_FAULT_LOG IL_FAULT_EVERY SP_TG_FAKE_CHILD SP_V2_REG TC_TEST_PEAK   # watchdog OFF (17 Nov incident)
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export TG2_TREE=$TC_TREE LK_TREE=$TC_TREE SP_TREE=$TC_TREE TC_TREE
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm   # wp_table's net-forward key only (no comparator evaluates it)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
# <<< env block
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
echo "tc tree $TC_TREE job ${SLURM_JOB_ID:-x} seg ${SLURM_RESTART_COUNT:-0} $(date -u +%FT%TZ)" >> $OUT/log/provenance.txt
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUT/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $OUT/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
cd $S5_CODE_ROOT
$PY -B $K/tc_job.py all --out $OUT >> $OUT/log/tc_job.log 2>&1 &
CH=$!; wait $CH; rc=$?; CH=""
kill $MONP 2>/dev/null
echo "== tc_job END rc $rc $(date) ($OUT/report/errors_by_run.csv, cost_at_targets.csv, PRICE_CHECK.json)"
exit $rc
