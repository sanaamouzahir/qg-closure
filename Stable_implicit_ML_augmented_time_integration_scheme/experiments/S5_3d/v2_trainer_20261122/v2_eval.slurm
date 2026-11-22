#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 12
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J v2_eval
#SBATCH --open-mode=append
# v2_eval.slurm -- stage D or E of the v2 pipeline alone (v2_eval.py all --phase $PHASE): stage10, smoke (incl. the
# head-closed == HERM identity), runs packed (<= 9 processes, cs9 check, caps from the smoke peak), priced.  Stage E
# refuses without $HL/FROZEN.json (TEST sealed until a net is frozen).  Env: RUN (= HL folder, -D), S5_CODE_ROOT,
# V2_TREE, PHASE (D | E), CN_JSON, NETS (phase D: a file of checkpoint dirs).
set -u
echo "== v2_eval START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${V2_TREE:?}" "${PHASE:?}" "${CN_JSON:?}"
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
$PY -B $V/v2_eval.py all --config $B/bn_config_v2.json --hl $RUN --phase $PHASE --cn-json $CN_JSON ${NETS:+--nets $NETS} >> $RUN/log/v2_eval_$PHASE.log 2>&1 &
CH=$!; wait $CH
rc=$?
kill $MONP 2>/dev/null
echo "== v2_eval rc $rc $(date)"
exit $rc
