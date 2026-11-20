#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205,node3505,node3512
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J bn_kh0101
#SBATCH --open-mode=append
# bn_kh0101.slurm -- the KH kappa0 0.0101 TEST case + its Stage A census, ONE job on ONE L40S (order 20 Nov).
# Phases in order (resumable, done markers in $RUN/done; USR1 at the limit / TERM -> children stopped, requeue once):
#   stage   bn_kh0101.py stage   config == census config but the flag (+ C1 gate record); census_3's 90 runs present
#   build   bn_kh0101.py build   spin-up from u(0) (cs_spinguard2) -> reference || prices   (cs9 pool, 2 x cap)
#   smoke   bn_kh0101.py smoke   ONE rung, --max-steps, guarded vs census_3 entry bit-identical, scalars finite, join ok
#                                -> FAIL STOPS THE JOB here (exit 5)
#   runs    bn_kh0101.py runs    plain HERM at the 10 KH rungs, all packed (cs9 packing check, 10 x 0.075)
#   tables  bn_kh0101.py tables  join (census_3 + this case), v2 reproduction check, census tables, cross-check
# Env (sbatch --export): RUN (= -D, on scratch), S5_CODE_ROOT (the stamped tree), BN_TREE (its full commit),
# BN_CONFIG_SHA256 (sha256 of the tree's bn_config_kh0101.json), CENSUS3_RUN (census_3 run folder, read only),
# CS16_RUN (cs16 run_1: its INPUTS_SHA256.txt pins the round-2 staged inputs, read only).
# Watchdog OFF, PYTHONFAULTHANDLER=1.  Startup reads no /orcd/pool (il2_env.sh's scratch overrides + trace_pool --fail).
# No afterok chains.
set -u
echo "== bn_kh0101 START $(date) $(hostname) job ${SLURM_JOB_ID:-none} segment ${SLURM_RESTART_COUNT:-0}"
: "${RUN:?}" "${S5_CODE_ROOT:?}" "${BN_TREE:?}" "${BN_CONFIG_SHA256:?}" "${CENSUS3_RUN:?}" "${CS16_RUN:?}"
B=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/benign_v1
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/cs16
W=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/wp16
R2=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/round2
PY=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python
BN_CONFIG=$B/bn_config_kh0101.json
BASE_CONFIG=$CENSUS3_RUN/inputs/bn_config.json
export IL2_ROOT=/orcd/scratch/orcd/010/sanaamz/inloop1/round2
export IL_DATA_ROOT=$RUN/il_data
mkdir -p $RUN/done $RUN/log $RUN/checks $RUN/report
ok() { [ -f $RUN/done/phase_$1 ]; }
mark() { date > $RUN/done/phase_$1; }
CH=""
stop_requeue() {   # the named child (the pool driver TERMs its own tasks, waits 60 s); finished tasks keep rc files;
                   # the spin-up / reference resume from their own checkpoints; requeue once
  echo "== $1 $(date): stop + requeue"; trap '' USR1 TERM
  for p in $CH; do kill -TERM $p 2>/dev/null; done
  for i in $(seq 90); do alive=0; for p in $CH; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 1; done
  echo "== stopped after ${i}s $(date)"
  scontrol requeue $SLURM_JOB_ID 2>/dev/null || echo "== requeue refused (already requeued by the scheduler?)"; exit 0
}
trap 'stop_requeue USR1' USR1
trap 'stop_requeue TERM' TERM
[ "$(head -1 $S5_CODE_ROOT/COMMIT.txt)" = "commit $BN_TREE" ] || { echo "== STOP: tree != BN_TREE"; exit 2; }
[ "$(sha256sum $BN_CONFIG | cut -c1-64)" = "$BN_CONFIG_SHA256" ] || { echo "== STOP: config sha"; exit 2; }
[ "$(sha256sum $BASE_CONFIG | cut -c1-64)" = 5276c3c8470dae4120f1e069d309ac028c401d1695e7598bd949c4a6836fb815 ] \
    || { echo "== STOP: census_3 config sha"; exit 2; }
( cd $IL2_ROOT && sha256sum -c --quiet $CS16_RUN/INPUTS_SHA256.txt ) || { echo "== STOP: staged inputs sha"; exit 2; }
. $R2/il2_env.sh
# this case's own roots (il2_env.sh points G10P_SRC_* at run_ltj2: overridden, as cs16 did)
export LTJ_CASE_ROOT=$RUN/cases G10P_SRC_OUT=$RUN/ref_out G10P_SRC_WORK=$RUN/ref_work G10P_PRICE_ROOT=$RUN/prices
unset NOF_G10_ROWS FOC_LASTFIELD LTJ_DUMP LTJ_MON CS_SPIN_OVERRIDE CS_PROBE
export JAX_COMPILATION_CACHE_DIR=$RUN/jax_cache RCS_NO_POOL=1
unset IL_FAULT_LOG IL_FAULT_EVERY                          # watchdog OFF (17 Nov incident); PYTHONFAULTHANDLER=1 below
export PYTHONFAULTHANDLER=1
export WP_NET_ZM=$IL2_ROOT/stage/champ_r5_b8x64/model_zm  # cs_prices: the feature-build key's consts (never evaluated)
export WP_NET_ZM_SHA256=6ae0b75c767a6add4cad07e85a5fa96330e4f64929b6dd5bc6b8f6f766cb4364
[ "$(sha256sum $WP_NET_ZM/weights.pkl | cut -c1-64)" = "$WP_NET_ZM_SHA256" ] || { echo "== STOP: zm net sha"; exit 2; }
$PY -B $R2/trace_pool.py --fail --tree $S5_CODE_ROOT --tree $S5_EXPERIMENTS --maxdepth 3 || { echo "== STOP: pool"; exit 2; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader | tee $RUN/log/gpu_${SLURM_JOB_ID:-x}_${SLURM_RESTART_COUNT:-0}.txt | grep -q L40S \
    || { echo "== STOP: no L40S"; exit 3; }
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.05 $PY -B $W/wp_smoke.py || { echo "== STOP: GPU smoke"; exit 3; }
( cd $B && sha256sum bn_*.py bn_config_kh0101.json > $RUN/log/CODE_SHA256_benign_${SLURM_RESTART_COUNT:-0}.txt
  cd $C && sha256sum cs.py cs9.py cs_case.py cs_spinguard.py cs_spinguard2.py cs_ltj.py cs_ref.py cs_prices.py cs_wire.py \
      cs_solver.py > $RUN/log/CODE_SHA256_cs16_${SLURM_RESTART_COUNT:-0}.txt )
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
A="--config $BN_CONFIG --base-config $BASE_CONFIG --out $RUN --census3 $CENSUS3_RUN"
if ! ok stage; then JAX_PLATFORMS=cpu step stage $PY -B $B/bn_kh0101.py stage $A && mark stage || stop "stage refused ($RUN/checks/stage.json)" 2; fi
if ! ok build; then step build $PY -B $B/bn_kh0101.py build $A && mark build || stop "case build failed ($RUN/log, $RUN/report/kh0101_case.json)" 4; fi
if ! ok smoke; then step smoke $PY -B $B/bn_kh0101.py smoke $A && mark smoke || stop "smoke failed ($RUN/checks/smoke.json): ladder NOT run" 5; fi
if ! ok runs; then step runs $PY -B $B/bn_kh0101.py runs $A; mark runs; fi
if ! ok tables; then JAX_PLATFORMS=cpu step tables $PY -B $B/bn_kh0101.py tables $A && mark tables || echo "== tables: a check FAILED ($RUN/census/kh0101_checks.json)"; fi
kill $MONP 2>/dev/null
echo "== bn_kh0101 END $(date): STOP for Sanaa's review (spec §6)"
