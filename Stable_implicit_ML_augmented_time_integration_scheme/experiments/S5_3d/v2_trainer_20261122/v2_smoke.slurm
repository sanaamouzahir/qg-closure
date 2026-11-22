#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH -J v2_smokeC
#SBATCH --open-mode=append
# v2_smoke.slurm -- the STAGE C smoke of the v2 trainer (ONE process alone on the L40S, so the device peak is the
# unroll's own): v2_smokeC.py on TGV kappa0 0.2 N 147 (SELECT case; an S-class rung: >= 10 passes per step) -- the
# twin's march to step >= 6, then C1 phi vs the scheme, C2 dot test vs pass_map_full, C3 transposed solves, C4 u*,
# C5 the K 1/2/4/8 unrolls (peak GB each), C6 one real-decision unroll.  No training, no data written beyond the json.
# Env (sbatch --export): RUN (= -D, scratch), S5_CODE_ROOT (stamped tree), V2_TREE (its full commit).
# Startup reads no /orcd/pool (il2_env.sh overrides + trace_pool --fail).  CPU -c 4 (QOS CPU-per-user limit).
set -u
echo "== v2_smokeC START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${V2_TREE:?}"
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
V=$S5_CODE_ROOT/experiments/S5_3d/v2_trainer_20261122
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/log $RUN/smokeC
[ -f $RUN/smokeC/smoke_C.json ] && { echo "== smoke_C.json exists (requeue): nothing to do"; exit 0; }
trap 'echo "== USR1/TERM $(date): requeue"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1 TERM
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
    integrators/scheme/rhem3.py integrators/rhs/jaxfluids_heat.py > $RUN/log/CODE_SHA256_smokeC.txt )
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null; sleep 15; done ) &
MONP=$!
$PY -B $V/v2_smokeC.py --config $B/bn_config_v2.json --case TGVk0p2_64 --N 147 --step 6 --max-steps 10 \
    --out $RUN/smokeC > $RUN/log/smokeC.log 2>&1
rc=$?
kill $MONP 2>/dev/null
echo "== v2_smokeC rc $rc $(date)"
exit $rc
