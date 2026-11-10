#!/bin/bash
# cgp_body.sh -- the body of the two comparator-gap GPU jobs (../LOG.md).  Sourced by cgp_hq.slurm / cgp_lq.slurm with
# CGP_PART=hq|lq and S5_CODE_ROOT=<deployed tree>.  The pattern of lean_two_jobs/code/ltj_body.sh:
#   0. environment (ltj_body's numerics settings verbatim; PREALLOCATE false; NO memory fraction; deterministic ops)
#   1. gates RECORD ONLY (manifests); a GPU visible to JAX must be an L40S (the one refusal kept)
#   2. scheduler config (cgp.py config) + preflight (ltj_sched.py)
#   3. the in-job task-queue scheduler (admission by measured memory; markers state/rc/*.rc; a requeue resumes)
#   4. the report (cgp.py report: md/CMP_GAPS_<PART>.md + csv)
# JOB INPUTS (no data path is hard-coded; every one is refused when unset):
#   CGP_OUT         run folder (state/, log/, json/, md/, csv/)
#   CGP_POOL        pool folder: work/, lastfield/, monitor/, dumps/, cases/, prices/ of this run are made under it
#   CGP_SRC_PRICES  the locked L40S price tables (read only; copied by the stage task)
#   hq only: CGP_SRC_OUT / CGP_SRC_WORK = the high-q lean job 2's OUT and WORK (read only)
#   optional: CGP_STOCK_WORK (sfc ref --stock-work; only a high-q reference build reads it), CGP_MAX_PROCS (8)
# USR1 (Slurm, 900 s before the limit): the scheduler is TERMed (no rc for its tasks), requeue, exit 0.
# Exit: the scheduler's (10 every task failed, 11 every reference failed, 13 every arms task failed), 4 preflight /
# config / input refused, 3 no L40S, 6 restart cap.
set -u
P=${CGP_PART:?CGP_PART must be hq or lq}
case "$P" in hq|lq) ;; *) echo "== STOP: CGP_PART=$P"; exit 4;; esac
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
CD=$D/experiments/S5_3d/cmp_gaps/code
LD=$D/experiments/S5_3d/lean_two_jobs
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
need() { [ -n "${!1:-}" ] || { echo "== STOP: job input $1 is not set"; exit 4; }; }
need CGP_OUT; need CGP_POOL; need CGP_SRC_PRICES
SRC=""
if [ "$P" = hq ]; then need CGP_SRC_OUT; need CGP_SRC_WORK; SRC="--src-out $CGP_SRC_OUT --src-work $CGP_SRC_WORK"; fi
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
[ -n "${CGP_DRY:-}" ] || unset JAX_PLATFORMS
OUT=$CGP_OUT
WORK=$CGP_POOL/work
export FOC_LASTFIELD=$CGP_POOL/lastfield LTJ_MON=$CGP_POOL/monitor LTJ_DUMP=$CGP_POOL/dumps
CASEROOT=$CGP_POOL/cases
PRICE_ROOT=$CGP_POOL/prices
ST=$OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$OUT/log" "$ST" "$WORK" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP" "$CASEROOT" "$PRICE_ROOT"
echo "== comparator-gap job $P  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $CGP_POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
if [ "${SLURM_RESTART_COUNT:-0}" -gt "${CGP_MAX_RESTARTS:-100}" ]; then
  echo "restart cap reached at $(date)" > "$OUT/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6
fi
# ---- 1. gates (RECORD ONLY)
( cd "$CD" && sha256sum -c --quiet CGP_MANIFEST.sha256 ) || echo "== WARN (record only): cmp_gaps manifest fails in $D"
( cd "$LD/code" && sha256sum -c --quiet LTJ_MANIFEST.sha256 ) || echo "== WARN (record only): lean_two_jobs manifest fails in $D"
if [ -z "${LTJ_NO_GPU_CHECK:-}" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
    || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
fi
# ---- 2. config + preflight
cd "$D"
$PY -B $CD/cgp.py config --part $P --py $PY --out "$OUT" --work "$WORK" --code-root "$D" --price-root "$PRICE_ROOT" \
  --src-prices "$CGP_SRC_PRICES" $SRC ${CGP_STOCK_WORK:+--stock-work $CGP_STOCK_WORK} --case-root "$CASEROOT" \
  --max-procs ${CGP_MAX_PROCS:-8} --budget ${LTJ_BUDGET:-0.92} --margin-mib ${LTJ_MARGIN_MIB:-2048} \
  --write "$ST/config.json" || { echo "== STOP: config refused"; exit 4; }
$PY -B $LD/code/ltj_sched.py preflight --config "$ST/config.json" ${LTJ_SIM_DIR:+--sim $LTJ_SIM_DIR} \
  || { echo "== STOP: preflight refused (nothing launched)"; exit 4; }
[ -n "${CGP_STOP_AFTER_PREFLIGHT:-}" ] && { echo "== dry run: stop after the preflight ($(grep -c '"id"' $ST/config.json) tasks)"; exit 0; }
# ---- 3. the scheduler (background + wait, so the USR1 trap can fire)
SPID=""
on_usr1() { echo "== USR1 $(date): time limit near: stop the scheduler, requeue (markers resume)"; echo "$(date) $SEG" >> "$ST/usr1.txt"
            [ -n "$SPID" ] && kill -TERM "$SPID" 2>/dev/null && wait "$SPID"
            [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
$PY -B $LD/code/ltj_sched.py run --config "$ST/config.json" --state "$ST" ${LTJ_SIM_DIR:+--sim $LTJ_SIM_DIR} &
SPID=$!
wait $SPID; src=$?
SPID=""
echo "== scheduler rc $src  $(date)"
# ---- 4. report (no jax)
$PY -B $CD/cgp.py report --part $P --out "$OUT" --price-root "$PRICE_ROOT" --final > "$OUT/log/report_$SEG.log" 2>&1; rrc=$?
echo "== report rc $rrc (md/CMP_GAPS_${P^^}.md; log/report_$SEG.log)"
exit $src
