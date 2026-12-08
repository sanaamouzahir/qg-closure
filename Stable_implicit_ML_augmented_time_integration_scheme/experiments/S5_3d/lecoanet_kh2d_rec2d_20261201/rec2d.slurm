#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH -J rec2d_smoke
# rec2d.slurm -- the 2-D record path SMOKE (TO_LANE_2D_008 section 3; rec2d.py all): at most 12 steps of LKHc2em5_256
# (N 1280: classes M, L, E; N 1810: class E), one first gate-open record each, 5.3 GB (refused above 8 GB before any
# array).  ONE job, ONE L40S, mit_preemptable, NOT requeued: a preempted job is reported, not rerun (RUN is new per
# job; rec2d.py refuses a RUN/done that exists).  No watchers, no afterok chain.
#   guard -> census (copies of the stored csvs, joined in RUN) -> select -> size -> gen (2 children on the card) ->
#   index -> prep (plan + t2_prep case) -> gates -> reports -> readonly check of SWEEP;  $RUN/done/<step>.json, rc.txt
# Reads in place, never written: $SWEEP (the stored sweep_256_1 folder), $AL1 (J4a's A-L1.npz).  Writes ONLY under $RUN.
# Header / tree + code sha / L40S check / il2_env + unset list = lk_job.slurm's.
# Env (sbatch --export): RUN (a NEW scratch folder), S5_CODE_ROOT (the deployed tree), REC2D_TREE (its full commit),
# SWEEP, AL1, REC2D_CONFIG_SHA256 (sha256 of rec2d_config.json).
set -u
echo "== rec2d START $(date) $(hostname) job ${SLURM_JOB_ID:-none}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${REC2D_TREE:?}" "${SWEEP:?}" "${AL1:?}" "${REC2D_CONFIG_SHA256:?}"
K=$S5_CODE_ROOT/experiments/S5_3d/lecoanet_kh2d_rec2d_20261201
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
case "$RUN" in /orcd/pool*) echo "== STOP: RUN on the pool"; exit 2 ;; esac
case "$SWEEP" in /orcd/pool*) echo "== STOP: SWEEP on the pool"; exit 2 ;; esac
[ -e "$RUN" ] && { echo "== STOP: $RUN exists (a NEW folder per job)"; exit 2; }
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $REC2D_TREE" ] || { echo "== STOP: tree != REC2D_TREE"; exit 2; }
[ "$(sha256sum $K/rec2d_config.json | cut -c1-64)" = "$REC2D_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/log || { echo "== STOP: mkdir $RUN"; exit 2; }
echo "$REC2D_TREE" > $RUN/TREE_rec2d.txt
( cd $S5_CODE_ROOT && sha256sum $(grep -v "^#" $K/rec2d_code_files.txt) ) > $RUN/CODE_SHA256_rec2d.txt || { echo "== STOP: code list"; exit 2; }
( cd $S5_CODE_ROOT && sha256sum -c --quiet $RUN/CODE_SHA256_rec2d.txt ) || { echo "== STOP: deployed code sha"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
. $R2/il2_env.sh
unset G10P_PRICE_ROOT LTJ_CASE_ROOT LTJ_JOB G10P_SRC_OUT G10P_SRC_WORK HL_PRICE_TABLE   # per task in the child env
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE BN_FINAL_MARK BN_KHK_FRESH_DIR
unset LK_TEST_SCALE LK_TEST_TOUT LK_TEST_NO_OPTS LK_CHAIN_TEST_GRIDS CS_DRY_T0_H CS_DRY_W LK_TASK LK_IDENTITY_DIR
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
export JAX_ENABLE_X64=1                                 # float64 in every child (lk_chain.force_x64 too)
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1 REC2D_TREE
echo "rec2d tree $REC2D_TREE sweep $SWEEP al1 $AL1 job ${SLURM_JOB_ID:-x} $(date)" >> $RUN/log/provenance.txt
cd $S5_CODE_ROOT
$PY -B $K/rec2d.py all --run $RUN --sweep $SWEEP --config $K/rec2d_config.json --al1 $AL1 >> $RUN/log/rec2d.log 2>&1
rc=$?
echo "== rec2d END $(date): rc $rc ($RUN/done/rc.txt, $RUN/report/)"
exit $rc
