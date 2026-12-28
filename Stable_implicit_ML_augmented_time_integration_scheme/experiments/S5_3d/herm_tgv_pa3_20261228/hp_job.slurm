#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=03:45:00
#SBATCH --open-mode=append
# hp_job.slurm -- ONE GPU job, two parts, each ALONE on the card, one process at a time (Sanaa 28 Dec):
#   part A (job 2): the V2 price tables of the 3-D Johnsen TGV cases A0-A5 (pa3_table.py = pp_table.py of the deployed
#     tree 4e9226de, PP_ROOT), then HERM / ARK3 / ARK4 re-priced at t 8 on them -> $OUT/A
#   part T (job 1): HERM on the 15 TGV training cases scored against the comparator's own reference, the HERM-family
#     V2 tables (alone), HERM priced -> $OUT/tgv  (hp_herm.py; the comparator OUT tgv_train_cmp_1 is READ ONLY)
# Time: A = 6 tables x (16 families x 7 states; HERM-only A1 table with 8 x 5 took 120 s) ~ 6 min each ~ 40 min + dry
#   2 min; T = 15 tables, 150 HERM rungs = 300 families (comparator tables: ~60 s base + 10-20 s / family) ~ 100 min;
#   stage copy + score + price + checks ~ 10 min.  ~ 2.5 h x 1.5 = 3:45.  Self-contained: no afterok, no requeue;
#   a rerun skips every complete table / done phase.
# Env (sbatch --export=ALL, no commas): OUT (NEW folder), S5_CODE_ROOT (this deployed tree), HP_TREE (its commit),
#   HP_PP_ROOT (deployed tree 4e9226de), HP_PP_TREE (its commit).
set -u
echo "== hp_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${HP_TREE:?}" "${HP_PP_ROOT:?}" "${HP_PP_TREE:?}"
SRC=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm
TC_OUT=$SRC/tgv_train_cmp_1
K=$S5_CODE_ROOT/experiments/S5_3d/herm_tgv_pa3_20261228
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
case "$OUT" in /orcd/pool*) echo "== STOP: OUT on the pool"; exit 2 ;; esac
case "$OUT" in $SRC/campaign_*|$SRC/paa_job2_run_*|$TC_OUT*) echo "== STOP: OUT inside a RUN"; exit 2 ;; esac
mkdir -p $OUT/log $OUT/A $OUT/tgv
# ---- gate 1: the two trees, the comparator OUT (read only)
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $HP_TREE" ] || { echo "== STOP: tree != HP_TREE"; exit 2; }
[ "$(head -1 $HP_PP_ROOT/COMMIT.txt)" = "commit $HP_PP_TREE" ] || { echo "== STOP: PP tree != HP_PP_TREE"; exit 2; }
[ "$(cat $TC_OUT/TREE_tc.txt)" = "3ab2ae40b347d773f8c2a2a9f0f81729902226bf" ] || { echo "== STOP: TC_OUT not of tree 3ab2ae40"; exit 2; }
( cd $TC_OUT && sha256sum -c --quiet STAGED_SHA256.txt ) || { echo "== STOP: comparator staged inputs sha"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/hp_code_files.txt) ) > $OUT/CODE_SHA256_hp.txt || { echo "== STOP: code list"; exit 2; }
( cd $HP_PP_ROOT && sha256sum $(grep -v "^#" $K/hp_pp_code_files.txt) ) > $OUT/CODE_SHA256_pp.txt || { echo "== STOP: pp code list"; exit 2; }
echo "hp tree $HP_TREE pp tree $HP_PP_TREE job ${SLURM_JOB_ID:-x} $(date -u +%FT%TZ)" | tee -a $OUT/log/provenance.txt
( cd $S5_CODE_ROOT && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu HP_PP_ROOT=$HP_PP_ROOT \
    S5_CODE_ROOT=$HP_PP_ROOT $PY -B $K/test_hp.py ) > $OUT/log/unit_tests.log 2>&1 \
    || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests.log; exit 2; }
tail -1 $OUT/log/unit_tests.log
# >>> env block: tcp_job.slurm / tc_job.slurm, line for line (+ pp_job.slurm's PAB_CUT PAA_JOB PA_TIGHTEN unset)
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE PAB_CUT PAA_JOB PA_TIGHTEN
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
unset LK_TEST_PEAK LK_TEST_NPROC LK_TEST_CASES LK_TEST_LADDER LK_TEST_TASKS CS_CARD_MIB TG2_TEST_RUNGS TG2_TEST_MAX_STEPS
unset IL_FAULT_LOG IL_FAULT_EVERY SP_TG_FAKE_CHILD SP_V2_REG TC_TEST_PEAK
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export TG2_TREE=$HP_TREE LK_TREE=$HP_TREE SP_TREE=$HP_TREE TC_TREE=$HP_TREE HP_TREE HP_PP_ROOT
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
# <<< env block
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $HP_PP_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
# ---- gate 2: the card (L40S, nothing else on it, GPU smoke)
nvidia-smi --query-gpu=name,uuid,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> $OUT/log/gpu_${SLURM_JOB_ID:-x}.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $OUT/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> $OUT/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
RC_A=0
# ================================================================ part A: A0-A5 tables + reprice (S5_CODE_ROOT = PP tree)
pa() { ( cd $HP_PP_ROOT && S5_CODE_ROOT=$HP_PP_ROOT PAA_SRC_ROOT=$SRC XLA_PYTHON_CLIENT_PREALLOCATE=false \
         XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 $PY -B $K/pa3_table.py "$@" ); }
A=$OUT/A
if JAX_PLATFORMS=cpu pa plan --out $A --src-root $SRC > $A/plan.log 2>&1; then
  cat $A/plan.log
  if pa table --case A1 --out $A --dry > $OUT/log/A_dry_A1.log 2>&1; then
    echo "== A dry OK $(date)"
    for C in A1 A2 A3 A4 A5 A0; do
      pa alone --out $A >> $OUT/log/A_table_$C.log 2>&1 || { echo "== STOP: card not empty before $C"; RC_A=6; break; }
      pa table --case $C --out $A >> $OUT/log/A_table_$C.log 2>&1; rc=$?
      echo "== A table $C rc $rc $(date)"
      [ $rc = 0 ] || { RC_A=4; [ $rc = 6 ] && { RC_A=6; break; }; }
    done
    JAX_PLATFORMS=cpu pa check --out $A > $OUT/log/A_check.log 2>&1 || { [ $RC_A = 0 ] && RC_A=4; }
    tail -8 $OUT/log/A_check.log
    JAX_PLATFORMS=cpu pa reprice --out $A > $OUT/log/A_reprice.log 2>&1 || { [ $RC_A = 0 ] && RC_A=4; }
    tail -3 $OUT/log/A_reprice.log
    ( cd $A && sha256sum plan.json tables/*.json checks/*.json report/* > A_SHA256.txt 2>/dev/null )
  else
    echo "== A dry FAILED ($OUT/log/A_dry_A1.log)"; tail -5 $OUT/log/A_dry_A1.log; RC_A=4
  fi
else
  cat $A/plan.log; echo "== A plan refused"; RC_A=2
fi
echo "== part A rc $RC_A $(date)"
[ $RC_A = 6 ] && { kill $MONP 2>/dev/null; echo "== STOP: another process on the card"; exit 6; }
# ================================================================ part T: HERM on the 15 TGV training cases
cd $S5_CODE_ROOT
HP_TC_OUT=$TC_OUT $PY -B $K/hp_herm.py all --out $OUT/tgv >> $OUT/log/tgv.log 2>&1
RC_T=$?
tail -12 $OUT/log/tgv.log
( cd $OUT/tgv && sha256sum done/*.json herm/* tables/*__hermfam.json > TGV_SHA256.txt 2>/dev/null )
kill $MONP 2>/dev/null
echo "== hp_job END A rc $RC_A, TGV rc $RC_T $(date) ($OUT/A/report/A_priced.csv A_cells.csv; $OUT/tgv/herm/herm_errors.csv herm_priced.csv PRICE_CHECK.json)"
[ $RC_A = 0 ] && [ $RC_T = 0 ] || exit 4
exit 0
