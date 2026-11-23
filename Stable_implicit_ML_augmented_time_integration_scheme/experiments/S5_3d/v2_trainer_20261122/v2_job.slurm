#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J v2_arm_A
#SBATCH --open-mode=append
# v2_job.slurm -- the v2 pipeline, arm A (v2_job.py all): B_select, B_smoke, B_gen, B_index, C0, L1, C1, L2, C2, D.
# ONE job, ONE L40S, <= 9 processes (caps from each stage's smoke peak, cs9 check); every phase resumable (RUN/done);
# requeue on USR1 (600 s before the limit) / TERM.  Env (sbatch --export): RUN (= -D), S5_CODE_ROOT, V2_TREE, CENSUS
# (stage A' census/steps.csv, a scratch copy), CN_JSON (v2_scores cn output), EPOCHS (per round, default 2,1,1), UNTIL (default D).
# V2_GEN_FREE_GB (REQUIRED for any generation phase; main's confirmed scratch free space, GB) and V2_GEN_MARGIN_GB
# (default 50): the v2_budget byte cap; a task that would cross it stops cleanly (exit 8) and is redone on resume.
# V2_GEN_RETRY=<k> (optional): run generation tasks under fresh ids <id>_r<k> so tasks cs gave up on (MAX_TRIES) get new
# tries; good tasks are still skipped (stat_ok); old done/*.rc kept (job 30206483).
# Arms B-E (main D26): V2_PHASE=arms V2_ARGS="--arms E,C,D,B --data-from <arm A RUN>" (one packed job, arms in turn).
# Two cards in this ONE job (main, 22 Nov; if 7 C-workers x peak > 0.9 card): sbatch --gres=gpu:l40s:2 and V2_NGPU=2
# -> the C workers go round-robin over the two cards (CUDA_VISIBLE_DEVICES); stages B / D stay on card 0 (cs pool).
set -u
echo "== byte budget: V2_GEN_FREE_GB=${V2_GEN_FREE_GB:-unset} V2_GEN_MARGIN_GB=${V2_GEN_MARGIN_GB:-50}"
echo "== v2_job START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${V2_TREE:?}" "${CENSUS:?}" "${CN_JSON:?}"
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
V=$S5_CODE_ROOT/experiments/S5_3d/v2_trainer_20261122
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/log
CH=""
stop_requeue() { echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM; [ -n "$CH" ] && kill -TERM $CH 2>/dev/null
  sleep 60; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0; }
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
CT=$S5_CODE_ROOT/COMMIT.txt; [ -f $CT ] || CT=$S5_CODE_ROOT/DEPLOY_COMMIT.txt      # cs/deploy.sh overlay or S5 deploy.sh
[ "$(head -1 $CT)" = "commit $V2_TREE" ] || { echo "== STOP: tree != V2_TREE ($CT)"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY
export PYTHONFAULTHANDLER=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/v2_trainer_20261122/*.py integrators/scheme/hermlocked.py \
    integrators/scheme/rhem3.py integrators/rhs/jaxfluids_heat.py > $RUN/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 15; done ) &
MONP=$!
$PY -B $V/v2_job.py ${V2_PHASE:-all} ${V2_ARGS:-} --config $B/bn_config_v2.json --run $RUN --census $CENSUS --cn-json $CN_JSON     --epochs ${EPOCHS:-2,1,1} --until ${UNTIL:-D} >> $RUN/log/v2_job.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
echo "== v2_job rc $rc $(date)"
exit $rc
