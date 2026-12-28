#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512,node2433
#SBATCH -J "Step probe"
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --open-mode=append
# tcp_job.slurm -- the TGV comparator PRICING FIX (28 Dec) in the finished OUT of job 34485223 (tgv_train_cmp_1):
# the 3 missing V2 price tables (alone on the card, axpy-slope fallback declared), the 12 finished tables sha-checked
# before and after, then tc_job's price + report phases.  NO comparator run is rerun.
# Time: 3 tables x ~105 s (the 12 finished ones took 80-105 s each in job 34485223) + GPU smoke / unit tests ~2 min +
# price / report < 1 min  ~ 9 min; x 1.5 margin + queue-start slack -> 30 min.  Idempotent: a rerun skips complete tables.
# Env (sbatch --export=ALL, no commas): OUT, S5_CODE_ROOT (this deployed tree), TCP_TREE (its full commit).
set -u
echo "== tcp_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${OUT:?}" "${S5_CODE_ROOT:?}" "${TCP_TREE:?}"
SCR=/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm
K=$S5_CODE_ROOT/experiments/S5_3d/tgv_price_fix_20261228
KT=$S5_CODE_ROOT/experiments/S5_3d/tgv_train_cmp_20261222
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
[ "$OUT" = "$SCR/tgv_train_cmp_1" ] || { echo "== STOP: OUT != $SCR/tgv_train_cmp_1"; exit 2; }
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $TCP_TREE" ] || { echo "== STOP: tree != TCP_TREE"; exit 2; }
[ "$(cat $OUT/TREE_tc.txt)" = "3ab2ae40b347d773f8c2a2a9f0f81729902226bf" ] || { echo "== STOP: OUT not of tree 3ab2ae40"; exit 2; }
# the code the 45 runs used (stamped by job 34485223) must be byte-identical in this tree (the fix is additive)
( cd $S5_CODE_ROOT && sha256sum -c --quiet $OUT/CODE_SHA256_tc.txt ) || { echo "== STOP: run-time code differs"; exit 2; }
( cd $OUT && sha256sum -c --quiet $OUT/STAGED_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
( cd $OUT && sha256sum -c --quiet $K/TABLES12_SHA256.txt ) || { echo "== STOP: a finished table changed"; exit 2; }
echo "$TCP_TREE" > $OUT/TREE_fix.txt
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/tcp_code_files.txt) ) > $OUT/CODE_SHA256_fix.txt || { echo "== STOP: code list"; exit 2; }
( cd $S5_CODE_ROOT && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $KT/test_tc.py \
  && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_tcp.py ) \
    > $OUT/log/unit_tests_fix.log 2>&1 || { echo "== STOP: unit tests"; tail -5 $OUT/log/unit_tests_fix.log; exit 2; }
tail -2 $OUT/log/unit_tests_fix.log
# >>> env block: tc_job.slurm, line for line
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$OUT/il_data
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
unset LK_TEST_PEAK LK_TEST_NPROC LK_TEST_CASES LK_TEST_LADDER LK_TEST_TASKS CS_CARD_MIB TG2_TEST_RUNGS TG2_TEST_MAX_STEPS
unset IL_FAULT_LOG IL_FAULT_EVERY SP_TG_FAKE_CHILD SP_V2_REG TC_TEST_PEAK
export JAX_COMPILATION_CACHE_DIR=$OUT/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export TG2_TREE=$TCP_TREE LK_TREE=$TCP_TREE SP_TREE=$TCP_TREE TC_TREE=$TCP_TREE TCP_TREE
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
# <<< env block
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: net sha"; exit 2; }
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $OUT/log/gpu_fix_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
echo "fix tree $TCP_TREE job ${SLURM_JOB_ID:-x} $(date -u +%FT%TZ)" >> $OUT/log/provenance.txt
cd $S5_CODE_ROOT
$PY -B $K/tcp_job.py all --out $OUT >> $OUT/log/tcp_job.log 2>&1
rc=$?
tail -8 $OUT/log/tcp_job.log
echo "== tcp_job END rc $rc $(date) ($OUT/report/runs_priced.csv, cost_at_targets.csv, PRICE_CHECK.json, errors_by_run.csv)"
exit $rc
