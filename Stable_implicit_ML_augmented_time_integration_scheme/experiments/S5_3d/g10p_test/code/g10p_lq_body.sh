#!/bin/bash
# g10p_lq_body.sh -- OPTIONAL low-q rescale probe (g10p_lq.py; Sanaa 10 Nov).  Sourced by g10p_lq.slurm (GPU) or with
# G10P_DRY=1 (CPU: plan + the real TGC path up to the GPU check).  Phase-1 structure: GPU check, smoke (TGC N 1300, c 14500,
# V9, one step; marker smoke/SMOKE_OK), two lanes in parallel on one GPU (TGC_64, SHV_64; per-sample done markers, a
# requeue resumes), summary + the rescale table.
# JOB INPUTS (all required, read only except G10P_OUT): G10P_OUT, G10P_SRC_OUT, G10P_SRC_WORK (run_ltj1t OUT / WORK),
# LTJ_CASE_ROOT (run_ltj1t's case root), G10P_PRICE_ROOT (run_ltj1t's L40S tables).  Exit: worst rc; 3 no L40S; 4 input.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
PY=$MAIN/env/bin/python
need() { [ -n "${!1:-}" ] || { echo "== STOP: job input $1 is not set"; exit 4; }; }
for v in G10P_OUT G10P_SRC_OUT G10P_SRC_WORK LTJ_CASE_ROOT G10P_PRICE_ROOT; do need $v; done
export G10P_OUT G10P_SRC_OUT G10P_SRC_WORK LTJ_CASE_ROOT G10P_PRICE_ROOT
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=1
C=$D/experiments/S5_3d/g10p_test/code
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$G10P_OUT/log"
echo "== g10p low-q probe  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $G10P_OUT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
( cd $D && sha256sum integrators/scheme/rhem3.py experiments/S5_3d/g10p_test/code/*.py ) | tee "$G10P_OUT/log/code_sha_$SEG.txt"
if [ "${SLURM_RESTART_COUNT:-0}" -gt "${G10P_MAX_RESTARTS:-50}" ]; then echo "== STOP: restart cap"; exit 6; fi
cd "$D"
if [ -n "${G10P_DRY:-}" ]; then
  export JAX_PLATFORMS=cpu
  DRY=$G10P_OUT/dry_$SEG; mkdir -p $DRY
  $PY -B $C/g10p_lq.py plan > $DRY/plan.txt 2>&1; echo "== plan rc $? ($(grep -c case $DRY/plan.txt) samples)"; cat $DRY/plan.txt
  G10P_OUT=$DRY/tgc timeout ${G10P_DRY_TIMEOUT:-900} $PY -B $C/g10p_lq.py smoke > $DRY/tgc_smoke.log 2>&1; r1=$?
  grep -E "g10p|REFUSED|Traceback|Error" $DRY/tgc_smoke.log | tail -15
  if grep -q "no GPU visible to JAX" $DRY/tgc_smoke.log; then echo "== real TGC path reached the GPU check (rc $r1): OK"; a=0
  elif [ $r1 = 0 ] && grep -q "smoke: OK   tight tree complete" $DRY/tgc_smoke.log && ! grep -q "smoke: FAIL" $DRY/tgc_smoke.log; then
    echo "== real TGC smoke COMPLETED on CPU (one V9 step + truth + tight tree, rc 0): OK"; a=0
  elif [ $r1 = 124 ]; then echo "== real TGC path ran into the CPU step (timeout): wiring OK"; a=0
  else echo "== real TGC path FAILED (rc $r1):"; tail -30 $DRY/tgc_smoke.log; a=1; fi
  echo "== DRY worst rc $a"; exit $a
fi
unset JAX_PLATFORMS
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
  || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
if [ ! -f "$G10P_OUT/smoke/SMOKE_OK" ]; then
  $PY -B $C/g10p_lq.py smoke > "$G10P_OUT/log/smoke_$SEG.log" 2>&1; src=$?
  tail -15 "$G10P_OUT/log/smoke_$SEG.log"
  if [ $src -ne 0 ]; then echo "== SMOKE FAILED rc $src: job aborted"; exit $src; fi
  mkdir -p "$G10P_OUT/smoke"; date > "$G10P_OUT/smoke/SMOKE_OK"; echo "== smoke OK"
fi
PIDS=""
on_usr1() { echo "== USR1 $(date): stop the lanes, requeue (markers resume)"; for p in $PIDS; do kill -TERM $p 2>/dev/null; done; wait
            [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
$PY -B $C/g10p_lq.py lane --case TGC_64 > "$G10P_OUT/log/lane_TGC_64_$SEG.log" 2>&1 &
PA=$!
$PY -B $C/g10p_lq.py lane --case SHV_64 > "$G10P_OUT/log/lane_SHV_64_$SEG.log" 2>&1 &
PB=$!
PIDS="$PA $PB"
wait $PA; ra=$?
wait $PB; rb=$?
echo "== lane rc: TGC_64 $ra, SHV_64 $rb  $(date)"
$PY -B $C/g10p_lq.py summary > "$G10P_OUT/log/summary_$SEG.log" 2>&1; rs=$?
echo "== summary rc $rs (md/G10P_PHASE1.md + rescale table, md/rescale_factors.json)"
w=$ra; [ $rb -gt $w ] && w=$rb; [ $rs -gt $w ] && w=$rs
echo "== worst rc $w"; exit $w
