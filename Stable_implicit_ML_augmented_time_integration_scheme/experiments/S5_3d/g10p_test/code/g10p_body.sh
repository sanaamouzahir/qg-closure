#!/bin/bash
# g10p_body.sh -- the body of the stop-rule v3 TEST jobs (spec experiments/S5_3d/spec/G10_STOP_FIX_v3_TEST_spec.md).
# Sourced by g10p1.slurm (GPU, phase 1) and g10p_dry.slurm (CPU dry run, G10P_DRY=1) with S5_CODE_ROOT=<deployed tree>.
#   0. environment = the lean job-2 body's numerics settings (ltj_body.sh) verbatim
#   1. GPU check (an L40S visible to JAX) -- the only refusal besides the restart cap
#   2. smoke: ONE tiny sample end to end (KH N 100, c 1000, V9, one step + truth + tight tree); a failure aborts the job
#      with that rc (marker smoke/SMOKE_OK on success: a requeued job does not redo it)
#   3. two lanes in parallel on the one GPU: KHr_64 and TGVL_64, each (rung, state) task runs V4, V5, V9 before the next;
#      per-sample done markers (sample json written atomically, complete = true): a requeue resumes
#   4. summary tables (no jax)
# Exit: the WORST rc of every task (smoke, lanes, summary); 3 no L40S; 6 restart cap.  USR1 (600 s before the limit):
# lanes stopped, requeue, exit 0.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=2
POOLR=/orcd/pool/005/sanaamz/S5_3d
export G10P_SRC_OUT=$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2                     # READ ONLY
export G10P_SRC_WORK=$POOLR/lean_two_jobs/work/run_ltj2                               # READ ONLY
export G10P_PRICE_ROOT=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d
export G10P_OUT=${G10P_OUT:-$MAIN/experiments/S5_3d/g10p_test/run_g10p1}
export G10P_POOL=${G10P_POOL:-$POOLR/g10p_test}
C=$D/experiments/S5_3d/g10p_test/code
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$G10P_OUT/log" "$G10P_POOL"
echo "== g10p  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $G10P_OUT  pool $G10P_POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
( cd $D && sha256sum integrators/scheme/rhem3.py experiments/S5_3d/g10p_test/code/*.py experiments/S5_3d/g10p_test/code/*.sh ) \
  | tee "$G10P_OUT/log/code_sha_$SEG.txt"
if [ "${SLURM_RESTART_COUNT:-0}" -gt "${G10P_MAX_RESTARTS:-50}" ]; then echo "== STOP: restart cap"; exit 6; fi
cd "$D"
if [ -n "${G10P_DRY:-}" ]; then
  # ---- CPU dry run: plan; the real KH case up to the GPU check (expected stop); the 16^3 wiring case end to end; summary
  export JAX_PLATFORMS=cpu
  DRY=$G10P_OUT/dry_$SEG; mkdir -p $DRY
  $PY -B $C/g10p.py plan > $DRY/plan.txt 2>&1; echo "== plan rc $? ($(grep -c case $DRY/plan.txt) samples)"
  G10P_OUT=$DRY/kh $PY -B $C/g10p.py smoke > $DRY/kh_smoke.log 2>&1; r1=$?
  if grep -q "no GPU visible to JAX" $DRY/kh_smoke.log; then echo "== real KH path reached the GPU check (rc $r1): OK"; a=0
  else echo "== real KH path did NOT reach the GPU check (rc $r1):"; tail -30 $DRY/kh_smoke.log; a=1; fi
  G10P_OUT=$DRY/toy16 $PY -B $C/g10p.py toy16 --out $DRY/toy16 > $DRY/toy16.log 2>&1; r2=$?
  echo "== toy16 (3 schemes x 2 steps + truth + tight tree on CPU) rc $r2"; grep "TOY16\|FAILED\|Traceback" $DRY/toy16.log | head -20
  G10P_OUT=$DRY/toy16 $PY -B $C/g10p.py summary > $DRY/summary.log 2>&1; r3=$?
  echo "== summary rc $r3"; head -20 $DRY/toy16/md/G10P_PHASE1.md 2>/dev/null
  w=$(( a > r2 ? a : r2 )); w=$(( w > r3 ? w : r3 )); echo "== DRY worst rc $w"; exit $w
fi
# ---- 1. GPU check
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
  || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
# ---- 2. smoke (first task; aborts the job on failure)
if [ ! -f "$G10P_OUT/smoke/SMOKE_OK" ]; then
  $PY -B $C/g10p.py smoke > "$G10P_OUT/log/smoke_$SEG.log" 2>&1; src=$?
  tail -15 "$G10P_OUT/log/smoke_$SEG.log"
  if [ $src -ne 0 ]; then echo "== SMOKE FAILED rc $src: job aborted (log/smoke_$SEG.log)"; exit $src; fi
  date > "$G10P_OUT/smoke/SMOKE_OK"; echo "== smoke OK"
fi
# ---- 3. lanes (parallel, one GPU)
PIDS=""
on_usr1() { echo "== USR1 $(date): time limit near: stop the lanes, requeue (markers resume)"
            for p in $PIDS; do kill -TERM $p 2>/dev/null; done; wait
            [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
$PY -B $C/g10p.py lane --case KHr_64 > "$G10P_OUT/log/lane_KHr_64_$SEG.log" 2>&1 &
PK=$!
$PY -B $C/g10p.py lane --case TGVL_64 > "$G10P_OUT/log/lane_TGVL_64_$SEG.log" 2>&1 &
PT=$!
PIDS="$PK $PT"
wait $PK; rk=$?
wait $PT; rt=$?
echo "== lane rc: KHr_64 $rk, TGVL_64 $rt  $(date)"
# ---- 4. summary
$PY -B $C/g10p.py summary > "$G10P_OUT/log/summary_$SEG.log" 2>&1; rs=$?
echo "== summary rc $rs (md/G10P_PHASE1.md)"
w=$rk; [ $rt -gt $w ] && w=$rt; [ $rs -gt $w ] && w=$rs
echo "== worst rc $w"
exit $w
