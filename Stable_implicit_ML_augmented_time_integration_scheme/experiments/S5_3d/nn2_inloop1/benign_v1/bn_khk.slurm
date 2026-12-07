#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J bn_khk6
#SBATCH --open-mode=append
# bn_khk.slurm -- SIX NEW KH conductions (kappa0 0.006 0.012 0.015 0.019 0.024 0.048), each built like KH 0.0101 and run
# with LOCKED HERM only (herm_lock6, quintic, exit rule B 19, no NN1) at sweep10's KH ladder + census + eval rungs
# (28 rungs x 6 = 168 runs); census tables in the stage A' format.  ONE job, ONE L40S, <= 9 processes.
# mit_preemptable (MaxTime 2-00:00:00, PreemptMode REQUEUE): preemption requeues the job; the time limit sends USR1 600 s
# before -> children stopped, scontrol requeue.  Every phase resumes: phase markers $RUN/done/phase_<p>; inside a phase the
# pool's task markers ($RUN/done/<task>.rc, .final, run-folder done files); the spin-up and the reference resume from their
# checkpoints; an interrupted ladder run's folder is moved aside (kept) and the run restarted.
# Phases in order:
#   stage      config == build_config (v2 + khk), lock code == sweep10's manifest (56 files), ladder == hl_job10's
#   spinsmoke  per case, the guarded v2 spin-up from u(0), 100 steps: a failed case is dropped (reported), others go on
#   build      setup (cs_spinguard2) -> ref (cs_ltj, Richardson) -> samples ; prices   (cs9 pool, 8 x cap <= 0.1)
#   smoke      per built case, 1 rung (N 160, 3 steps) through bn_lock_run, lock live settings asserted; caps from peak
#   vtable     each case's V2 price table ALONE on the card
#   ladders    168 runs packed (<= 9, cs9 check), NaN guard
#   tables     joined scalars, census (alt17), lock_budget.csv, ladder.csv (errors at T, both norms)
# Pricing per solve: NOT in this job (later CPU step from hl_records/hl_rec.json + the case's V2 table).
# Env (sbatch --export): RUN (= -D, scratch), S5_CODE_ROOT (stamped tree), BN_TREE (its full commit), BN_CONFIG_SHA256.
# Watchdog OFF, PYTHONFAULTHANDLER=1.  Startup reads no /orcd/pool (il2_env.sh overrides + trace_pool --fail).  No chains.
set -u
echo "== bn_khk START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${BN_TREE:?}" "${BN_CONFIG_SHA256:?}"
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
CS16_RUN=/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1
BN_CONFIG=$B/bn_config_khk.json
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks $RUN/report
ok() { [ -f $RUN/done/phase_$1 ]; }
mark() { date > $RUN/done/phase_$1; }
CH=""
stop_requeue() {   # the named child (the pool driver TERMs its own tasks, waits 60 s); finished tasks keep their markers
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 90); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler / preemption?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $BN_TREE" ] || { echo "== STOP: tree != BN_TREE"; exit 2; }
[ "$(sha256sum $BN_CONFIG | cut -c1-64)" = "$BN_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
# this job's own case roots (il2_env.sh points G10P_SRC_* at run_ltj2: overridden, as cs16 / kh0101 did)
export LTJ_CASE_ROOT=$RUN/cases G10P_SRC_OUT=$RUN/ref_out G10P_SRC_WORK=$RUN/ref_work G10P_PRICE_ROOT=$RUN/prices
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE HL_PRICE_TABLE
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY                          # watchdog OFF (17 Nov incident)
export PYTHONFAULTHANDLER=1
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm  # cs_prices / cs_table keys only (never evaluated by HERM)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: zm net sha"; exit 2; }
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( cd $S5_CODE_ROOT && sha256sum experiments/S5_3d/nn2_inloop1/benign_v1/*.py experiments/S5_3d/nn2_inloop1/benign_v1/*.json \
    experiments/S5_3d/nn2_inloop1/cs16/*.py integrators/scheme/hermlocked.py integrators/scheme/hermlocked_rec.py \
    integrators/scheme/rhem3.py experiments/S5_3d/hermlocked/*.py > $RUN/log/CODE_SHA256_${SLURM_RESTART_COUNT:-0}.txt )
cd $S5_CODE_ROOT
( while true; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $RUN/log/gpu_mem_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $RUN/log/gpu_apps_${SLURM_JOB_ID:-x}.txt 2>/dev/null
    sleep 30; done ) &
MONP=$!
step() {   # name, then the command; waits ONLY on that named child
  local n=$1; shift
  "$@" >> $RUN/log/$n.log 2>&1 &
  CH=$!; wait $CH; local rc=$?; CH=""
  echo "== $n rc $rc $(date)"; return $rc
}
stop() { echo "== STOP: $1"; kill $MONP 2>/dev/null; exit $2; }
A="--config $BN_CONFIG --out $RUN"
if ! ok stage; then JAX_PLATFORMS=cpu step stage $PY -B $B/bn_khk.py stage $A && mark stage || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok spinsmoke; then step spinsmoke $PY -B $B/bn_khk.py spinsmoke $A && mark spinsmoke || stop "spin-up smoke failed for EVERY case ($RUN/done/spinsmoke.json)" 4; fi
if ! ok build; then step build $PY -B $B/bn_khk.py build $A && mark build || stop "no case built ($RUN/done/build.json, $RUN/report)" 4; fi
if ! ok smoke; then step smoke $PY -B $B/bn_khk.py smoke $A && mark smoke || stop "rung smoke failed for every case ($RUN/done/smoke.json): no ladder run" 5; fi
if ! ok vtable; then step vtable $PY -B $B/bn_khk.py vtable $A; mark vtable; fi
if ! ok ladders; then step ladders $PY -B $B/bn_khk.py ladders $A; mark ladders; fi
if ! ok tables; then JAX_PLATFORMS=cpu step tables $PY -B $B/bn_khk.py tables $A && mark tables || echo "== tables: a check FAILED ($RUN/census/khk_checks.json)"; fi
kill $MONP 2>/dev/null
echo "== bn_khk END $(date): STOP for review"
