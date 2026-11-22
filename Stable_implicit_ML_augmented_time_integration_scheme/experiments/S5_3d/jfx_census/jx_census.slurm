#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J jx_census
#SBATCH --open-mode=append
# jx_census.slurm -- the JAX-Fluids stock-case census, J1 (decaying isotropic turbulence, 64^3, Pr 0.72 0.1 0.025 0.01
# 0.005): S0 stock check, S1 spin-up, S2 reference + RK3 bisection, S3 the lock6 HERM ladder, S4 RK3 / RK4 / ARK3 / ARK4,
# S5 tables.  ONE job, ONE L40S, <= 9 processes (cs9 packing check, caps from the smoke peaks); V2 price tables alone.
# Phases (jx_job.py, resumable: $RUN/done/phase_<p>.json; USR1 at the limit / TERM -> children stopped, requeue):
#   stage (CPU) -> gate (the positivity counter's f == the production f, bit for bit, <= 1.5x) -> s0 (STOP J1 if the stock example does not reproduce) -> build -> bisect -> plan (CPU) -> smoke (a
#   failed case is dropped, the others go on) -> runs -> vtable (alone) -> tables (CPU)
# Env (sbatch --export): RUN (= -D, scratch), S5_CODE_ROOT (the deployed tree), JX_TREE (its full commit),
# JX_CONFIG_SHA256.  Startup reads no /orcd/pool (il2_env.sh overrides + trace_pool --fail).  No afterok chains.
set -u
echo "== jx_census START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${JX_TREE:?}" "${JX_CONFIG_SHA256:?}"
X=$S5_CODE_ROOT/experiments/S5_3d/jfx_census
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
JX_CONFIG=$X/jx_config.json
export JX_CONFIG JX_TREE
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks
ok() { [ -f $RUN/done/phase_$1.json ] && grep -q '"ok": true' $RUN/done/phase_$1.json; }
CH=""
stop_requeue() {
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 90); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/DEPLOY_COMMIT.txt)" = "commit $JX_TREE" ] || { echo "== STOP: tree != JX_TREE"; exit 2; }
[ "$(sha256sum $JX_CONFIG | cut -c1-64)" = "$JX_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE LTJ_CASE_ROOT G10P_PRICE_ROOT HL_PRICE_TABLE LTJ_JOB
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY                       # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm   # cs_table keys only (never evaluated: HERMES is not run)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: zm net sha"; exit 2; }
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum $(find experiments/S5_3d/jfx_census -type f | sort) experiments/S5_3d/cmp20/*.py \
    experiments/S5_3d/nn2_inloop1/benign_v1/bn_lock_run.py experiments/S5_3d/nn2_inloop1/benign_v1/bn_herm*.py \
    integrators/scheme/hermlocked.py integrators/scheme/hermlocked_rec.py integrators/scheme/rhem3.py \
    experiments/S5_3d/hermlocked/*.py > $RUN/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
step() {
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
A="--config $JX_CONFIG --out $RUN"
J=$X/jx_job.py
if ! ok stage;  then JAX_PLATFORMS=cpu step stage $PY -B $J stage $A || stop "stage refused ($RUN/checks/stage.json): section 1 STOP" 2; fi
if ! ok gate;   then step gate $PY -B $J gate $A || stop "RHS identity gate failed ($RUN/checks/rhs_identity.json): no S0, no build" 7; fi
if ! ok s0;     then step s0 $PY -B $J s0 $A || stop "S0 ($RUN/s0/s0.json): the stock example does not reproduce or failed" 3; fi
if ! ok build;  then step build $PY -B $J build $A || stop "build: no case left ($RUN/checks/status.json)" 4; fi
if ! ok bisect; then step bisect $PY -B $J bisect $A || stop "bisect: no case left ($RUN/checks/bisect.json)" 4; fi
if ! ok plan;   then JAX_PLATFORMS=cpu step plan $PY -B $J plan $A || stop "plan" 4; fi
if ! ok smoke;  then step smoke $PY -B $J smoke $A || stop "smoke failed for every case ($RUN/done/smoke.json)" 5; fi
if ! ok runs;   then step runs $PY -B $J runs $A || echo "== runs: pool rc != 0 (failed tasks recorded)"; fi
if ! ok vtable; then step vtable $PY -B $J vtable $A || echo "== vtable FAILED ($RUN/done/vtable.json)"; fi
if ! ok tables; then JAX_PLATFORMS=cpu step tables $PY -B $J tables $A || echo "== tables: a check FAILED ($RUN/done/phase_tables.json)"; fi
kill $MONP 2>/dev/null
echo "== jx_census END $(date): deliverable $RUN/deliver/"
