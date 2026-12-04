#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH -J tg2_smoke
# tg2_job.slurm -- the 2-D TGV march + record path of big training stage 1 (tg2_job.py all): ONE L40S, ONE job per mode.
#   TG2_MODE=smoke  kappa0 0.2, rungs 123 + 220, 12 steps each, the whole chain (build -> march -> census -> select ->
#                   size -> gen -> index -> records -> gates -> reports); the header's --time / -J are the smoke's
#   TG2_MODE=full   kappa0 0.2 0.317 0.8 (train) 0.252 0.4 (validation), 64^2, rungs 123 .. 220 + 260 520; launched
#                   with sbatch --time / -J overrides (the launch line beside the plan)
# NOT requeued: a stopped job is reported, never rerun into the same RUN (tg2_job's guard refuses a used RUN).
# Writes ONLY under $RUN, a NEW folder under /orcd/scratch/orcd/010/sanaamz (refused: an existing folder, the pool,
# anything else).  Reads no stored run data.  No watchers, no afterok chain.
# Env (sbatch --export): RUN, S5_CODE_ROOT (the deployed tree), TG2_TREE (its full commit), TG2_CONFIG_SHA256 (sha256 of
# tg2_config.json), TG2_MODE (smoke | full).
set -u
echo "== tg2 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} mode ${TG2_MODE:-?}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${TG2_TREE:?}" "${TG2_CONFIG_SHA256:?}" "${TG2_MODE:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/big1_tgv2d_20261203
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
SCR=/orcd/scratch/orcd/010/sanaamz
case "$TG2_MODE" in smoke|full) ;; *) echo "== STOP: TG2_MODE $TG2_MODE"; exit 2 ;; esac
case "$RUN" in /orcd/pool*) echo "== STOP: RUN on the pool"; exit 2 ;; esac
case "$RUN" in "$SCR"/?*) ;; *) echo "== STOP: RUN not under $SCR"; exit 2 ;; esac
[ -e "$RUN" ] && { echo "== STOP: $RUN exists (a NEW folder per job)"; exit 2; }
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $TG2_TREE" ] || { echo "== STOP: tree != TG2_TREE"; exit 2; }
[ "$(sha256sum $K/tg2_config.json | cut -c1-64)" = "$TG2_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
mkdir -p $RUN/log || { echo "== STOP: mkdir $RUN"; exit 2; }
echo "$TG2_TREE" > $RUN/TREE_tg2.txt
# >>> code list (fix of job 31519142: the deployed s5_trees hold experiments/{P*,S5_3d} only; E6 / X3 are read from the
# overlay $INTEGRATORS_EXPERIMENTS that il2_env.sh sets -> those entries are checked there, below, against tg2_exp_pins.sha256)
OVL='^experiments/' ; TRE='^experiments/(S5_3d|P[0-9][A-Za-z0-9_]*)/'     # overlay = experiments/* except S5_3d, P*
grep -v "^#" $K/tg2_code_files.txt | grep . | awk -v o="$OVL" -v t="$TRE" '!($0 ~ o) || ($0 ~ t)' > $RUN/codelist_tree.txt
grep -v "^#" $K/tg2_code_files.txt | grep . | awk -v o="$OVL" -v t="$TRE" '($0 ~ o) && !($0 ~ t)' > $RUN/codelist_exp.txt
[ "$(cut -c67- $K/tg2_exp_pins.sha256 | sort)" = "$(sort $RUN/codelist_exp.txt)" ] || { echo "== STOP: code list entries outside the tree != tg2_exp_pins.sha256"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum $(cat $RUN/codelist_tree.txt) ) > $RUN/CODE_SHA256_tg2.txt || { echo "== STOP: code list"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_tg2.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
# <<< code list
# the unit tests FIRST, under env -i (only HOME / PATH / LANG; no laptop path, no job variable): the pure tests
( cd $S5_CODE_ROOT && env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 JAX_PLATFORMS=cpu $PY -B $K/test_tg2.py --pure ) \
    > $RUN/log/unit_tests.log 2>&1 || { echo "== STOP: unit tests ($RUN/log/unit_tests.log)"; tail -5 $RUN/log/unit_tests.log; exit 2; }
tail -1 $RUN/log/unit_tests.log
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
. $R2/il2_env.sh
# >>> overlay pins
[ -n "${INTEGRATORS_EXPERIMENTS:-}" ] || { echo "== STOP: INTEGRATORS_EXPERIMENTS unset after il2_env.sh"; exit 2; }
while read -r sh p; do
  got=$(sha256sum "$INTEGRATORS_EXPERIMENTS/${p#experiments/}" 2>/dev/null | cut -c1-64)
  [ "$got" = "$sh" ] || { echo "== STOP: overlay $INTEGRATORS_EXPERIMENTS/${p#experiments/} sha ${got:-missing} != $sh"; exit 2; }
  echo "$sh  $INTEGRATORS_EXPERIMENTS/${p#experiments/}" >> $RUN/CODE_SHA256_tg2.txt
done < $K/tg2_exp_pins.sha256
# <<< overlay pins
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE   # per task in the child env
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
unset LK_TEST_PEAK LK_TEST_NPROC LK_TEST_CASES LK_TEST_LADDER LK_TEST_TASKS CS_CARD_MIB TG2_TEST_RUNGS TG2_TEST_MAX_STEPS
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1 JAX_ENABLE_X64=1 PYTHONFAULTHANDLER=1
export TG2_TREE LK_TREE=$TG2_TREE
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
echo "tg2 mode $TG2_MODE kappas ${TG2_KAPPAS:-all} tree $TG2_TREE job ${SLURM_JOB_ID:-x} $(date)" >> $RUN/log/provenance.txt
cd $S5_CODE_ROOT
$PY -B $K/tg2_job.py all --run $RUN --mode $TG2_MODE --config $K/tg2_config.json --kappas "${TG2_KAPPAS:-}" >> $RUN/log/tg2_job.log 2>&1
rc=$?
echo "== tg2 END $(date): rc $rc ($RUN/done/rc.txt, $RUN/report/)"
exit $rc
