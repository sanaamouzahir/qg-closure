#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH -J sp_v2
#SBATCH --open-mode=append
# sp_v2_job.slurm -- TRAINING_DATA_SPEC_v2 Taylor-Green cases: the D-coverage levels (each case DEVELOPED with its own law
# and coefficient, D fixed within 10 %, levels/<case>.json written at once), the cs_ltj reference, the ladder search.
# ONE GPU (any card), children packed by measured memory.  SP_V2_JOBS = A | B | C | A,C (spec v2 section 6).
# Resumable (levels, builds, run markers); USR1 at the limit / TERM -> children stopped, requeued.  Writes ONLY under
# $RUN (new folder under the scratch probe root); reads no stored run data.
# Env (sbatch --export): RUN, S5_CODE_ROOT, SP_TREE (the deployed commit), SP_V2_JOBS.  Optional SP_TG_EXTRA_CMD.
set -u
echo "== sp_v2 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${SP_TREE:?}" "${SP_V2_JOBS:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/herm_step_probe_20261208
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
SCR=/orcd/scratch/orcd/010/sanaamz/herm_step_probe
case "$RUN" in /orcd/pool*) echo "== STOP: RUN on the pool"; exit 2 ;; esac
case "$RUN" in "$SCR"/?*) ;; *) echo "== STOP: RUN not under $SCR"; exit 2 ;; esac
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $SP_TREE" ] || { echo "== STOP: tree != SP_TREE"; exit 2; }
mkdir -p $RUN/log $RUN/done || { echo "== STOP: mkdir $RUN"; exit 2; }
echo "$SP_TREE" > $RUN/TREE_sp_v2.txt
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do pkill -TERM -P $p 2>/dev/null; kill -TERM $p 2>/dev/null; done
  for i in $(seq 90); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
# the pure unit tests FIRST, under env -i (no laptop path, no job variable)
( cd $S5_CODE_ROOT && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_sp_v2.py --pure ) \
    > $RUN/log/unit_tests_${SLURM_RESTART_COUNT:-0}.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $RUN/log/unit_tests_${SLURM_RESTART_COUNT:-0}.log; exit 2; }
tail -1 $RUN/log/unit_tests_${SLURM_RESTART_COUNT:-0}.log
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt
# >>> env block: tg2_job.slurm / bn_aprime.slurm, line for line
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE   # per task in the child env
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
unset LK_TEST_PEAK LK_TEST_NPROC LK_TEST_CASES LK_TEST_LADDER LK_TEST_TASKS CS_CARD_MIB TG2_TEST_RUNGS TG2_TEST_MAX_STEPS
unset IL_FAULT_LOG IL_FAULT_EVERY SP_TG_FAKE_CHILD       # watchdog OFF (17 Nov incident); no laptop switch
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export TG2_TREE=$SP_TREE LK_TREE=$SP_TREE SP_TREE
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm   # cs_prices / cs_table keys only (never evaluated by HERM)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
# <<< env block
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
K_IC=$S5_CODE_ROOT/experiments/S5_3d/herm_step_probe_20261208
JAX_PLATFORMS=cpu $PY -B $K_IC/sp_import_check.py --tree $S5_CODE_ROOT --gate --out $RUN/log/import_check_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.json > $RUN/log/import_check_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.log 2>&1 || { echo "== STOP: import gate (every child entry through its real chain; see log/import_check_*.log)"; tail -25 $RUN/log/import_check_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.log; exit 2; }
tail -1 $RUN/log/import_check_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.log
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/herm_step_probe_20261208/*.py > $RUN/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt )
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
if [ -n "${SP_TG_EXTRA_CMD:-}" ]; then
  bash -c "$SP_TG_EXTRA_CMD" >> $RUN/log/extra.log 2>&1 &
  CH="$CH $!"; echo "== extra command started (pid $!): $SP_TG_EXTRA_CMD"
fi
cd $S5_CODE_ROOT
$PY -B $K/sp_v2_job.py all --run $RUN --code-root $S5_CODE_ROOT --jobs $SP_V2_JOBS >> $RUN/log/sp_v2_job.log 2>&1 &
J=$!; CH="$CH $J"
wait $J; rc=$?
echo "== sp_tg_job rc $rc $(date)"
$PY -B $K/sp_end_check.py v2 --run $RUN --jobs $SP_V2_JOBS > $RUN/log/end_check_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.log 2>&1; ec=$?
tail -1 $RUN/log/end_check_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.log
[ $rc = 0 ] && [ $ec != 0 ] && rc=7
for p in $CH; do [ "$p" = "$J" ] && continue; echo "== waiting for the extra command (pid $p)"; wait $p; echo "== extra rc $? $(date)"; done
kill $MONP 2>/dev/null
echo "== sp_v2 END $(date): rc $rc ($RUN/LEVELS.csv, $RUN/levels/, $RUN/LADDERS.csv, $RUN/search/, $RUN/probe_rows.csv)"
exit $rc
