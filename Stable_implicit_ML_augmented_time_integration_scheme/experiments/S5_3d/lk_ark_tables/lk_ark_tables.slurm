#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
# lk_ark_tables.slurm -- the ARK3 solve-family price tables (<case>__cmp20.json) of the 4 Lecoanet 2-D cases, ALONE on one
# L40S, one case at a time, through lk_ark_tables.py (cmp20_table.py UNCHANGED, tree f7081a36).  Writes ONLY into $NEW.
#   gates: DEPLOY_OK + driver sha -> tree commit + full tree sha (879 files) -> NEW not a RUN / not on the pool -> pool
#   trace -> L40S + GPU smoke -> net sha -> gate3d (3-D re-pricing EXACT, CPU) -> tables (GPU) -> check (CPU: same
#   states, NaN guard, own-N pricing, identity, RUN untouched)
# Header / env / GPU smoke = lk_job.slurm's (RUN -> NEW for everything written).
# Env (sbatch --export): NEW (a NEW scratch folder), S5_CODE_ROOT (the deployed f7081a36 tree), LKARK (this folder,
# deployed with DEPLOY_OK).
set -u
echo "== lk_ark_tables START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${NEW:?}" "${S5_CODE_ROOT:?}" "${LKARK:?}"
LK_TREE=f7081a36ebb5bc3bed50f131a7cbf4abe0a54c7c
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
D=$LKARK/lk_ark_tables.py
case "$NEW" in /orcd/pool*) echo "== STOP: NEW on the pool"; exit 2 ;; esac
case "$NEW" in */sweep_256_1|*/sweep_256_1/*|*/sweep_512_c1em2|*/sweep_512_c1em2/*|*/cmp20/run_2|*/cmp20/run_2/*) echo "== STOP: NEW inside a RUN"; exit 2 ;; esac
mkdir -p $NEW/log $NEW/checks
# ---- gate 1: the deployed driver (DEPLOY_OK + its own manifest) and the tree (commit + every file's sha256)
[ -f $LKARK/DEPLOY_OK ] || { echo "== STOP: no DEPLOY_OK in $LKARK"; exit 2; }
( cd $LKARK && sha256sum -c --quiet MANIFEST.sha256 ) || { echo "== STOP: driver sha"; exit 2; }
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $LK_TREE" ] || { echo "== STOP: tree != $LK_TREE"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $LKARK/TREE_SHA256_f7081a36.txt ) || { echo "== STOP: tree sha"; exit 2; }
echo "== tree $LK_TREE: $(wc -l < $LKARK/TREE_SHA256_f7081a36.txt) files sha OK; driver $(sha256sum $D | cut -c1-16)" | tee -a $NEW/log/provenance.txt
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$NEW/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE   # per task in the child env
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
export JAX_COMPILATION_CACHE_DIR=$NEW/jax_cache RCS_NO_POOL=1
export JAX_ENABLE_X64=1                                 # float64 in every child (lk_chain.force_x64 too)
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1 S5_CODE_ROOT LK_TREE
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
# ---- gate 2: the GPU
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $NEW/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm   # wp_table's net key only (lk_job.slurm's)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $NEW/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $NEW/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
A="--tree $S5_CODE_ROOT --new $NEW"
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
# ---- gate 3: the pricing path on the stored 3-D cmp20 tables (CPU, EXACT)
JAX_PLATFORMS=cpu $PY -B $D gate3d $A >> $NEW/log/gate3d.log 2>&1 || stop "gate3d: 3-D re-pricing not exact ($NEW/checks/gate3d.json)" 5
echo "== gate3d OK $(date)"
# ---- the tables (GPU, alone, one case at a time)
$PY -B $D tables $A >> $NEW/log/tables.log 2>&1; rc=$?
echo "== tables rc $rc $(date)"
[ $rc = 9 ] && stop "a RUN folder changed ($NEW/done/table_*.json)" 9
# ---- check: NaN guard, same states, own-N pricing, identity (CPU)
JAX_PLATFORMS=cpu $PY -B $D check $A >> $NEW/log/check.log 2>&1; rc2=$?
echo "== check rc $rc2 $(date)"
kill $MONP 2>/dev/null
[ $rc = 0 ] && [ $rc2 = 0 ] || { echo "== lk_ark_tables FAILED (tables rc $rc, check rc $rc2)"; exit 4; }
echo "== lk_ark_tables END OK $(date): $NEW/tables, $NEW/report/TABLES_SHA256.txt"
