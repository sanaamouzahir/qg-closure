#!/bin/bash
# shc_body.sh -- the body of the SHC GPU job (constant-density strong heater SHC_64, low q; ../LOG.md).  Sourced by
# shc.slurm with S5_CODE_ROOT=<deployed tree>.  The pattern of lean_two_jobs/code/ltj_body.sh, LTJ_JOB=3:
#   0. environment (ltj_body's numerics settings verbatim; PREALLOCATE false; NO memory fraction; deterministic ops)
#   1. gates, RECORD ONLY (Sanaa 7 Nov): this study's manifest (SHC_MANIFEST.sha256) + lean_two_jobs' + the tree's own full
#      gate set (DRYRUN=1 sfc.slurm); a GPU visible to JAX must be an L40S (the one refusal kept)
#   2. the scheduler config (shc.py config) and its preflight (ltj_sched.py: refuses > 0.92 declared, a memory fraction)
#   3. the in-job task-queue scheduler (ltj_sched.py run): admission by measured memory; markers state/rc/*.rc
#   4. the report (shc.py report: sfc_report / foc_report tables + LEAN_CHECKS.md + SHC_BOTH_ARMS.md)
# USR1 (Slurm, 900 s before the limit): the scheduler is TERMed (it stops its tasks, no rc for them), requeue, exit 0.
# Exit: the scheduler's (10 every task failed, 11 every reference failed, 13 every arms task failed), 4 preflight / config
# refused, 3 no L40S, 6 restart cap.  Dry knobs: LTJ_NO_GPU_CHECK, SHC_STOP_AFTER_PREFLIGHT, LTJ_SIM_DIR, LTJ_BUDGET,
# SHC_OUT, SHC_POOL.
set -u
export LTJ_JOB=3
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
SD=$D/experiments/S5_3d/strong_heater_const
LD=$D/experiments/S5_3d/lean_two_jobs
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
unset JAX_PLATFORMS
RUN=run_shc
OUT=${SHC_OUT:-$MAIN/experiments/S5_3d/strong_heater_const/$RUN}
POOL=${SHC_POOL:-/orcd/pool/005/sanaamz/S5_3d/strong_heater_const}
WORK=$POOL/work/$RUN
export FOC_LASTFIELD=$POOL/lastfield/$RUN
export LTJ_MON=$POOL/monitor/$RUN
export LTJ_DUMP=$POOL/dumps/$RUN
export LTJ_CASE_ROOT=$POOL/cases/$RUN
PRICE_ROOT=$POOL/prices/$RUN                                                    # the L40S table of SHC_64 (built here)
WORKH=/orcd/pool/005/sanaamz/S5_3d/halves_fullT_vs_ark3/work                    # ltj's --stock-work (unused by a new case)
ST=$OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$OUT/log" "$ST" "$WORK" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP" "$LTJ_CASE_ROOT" "$PRICE_ROOT"
echo "== SHC job (LTJ_JOB 3)  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
MAXRESTART=${LTJ_MAX_RESTARTS:-200}
if [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  echo "restart cap $MAXRESTART reached at $(date)" > "$OUT/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6
fi
# ---- 1. gates (RECORD ONLY)
( cd "$SD/code" && sha256sum -c --quiet SHC_MANIFEST.sha256 ) || echo "== WARN (record only): strong_heater_const manifest fails in $D"
echo "== strong_heater_const manifest: $(grep -c . $SD/code/SHC_MANIFEST.sha256) files"
( cd "$LD/code" && sha256sum -c --quiet LTJ_MANIFEST.sha256 ) || echo "== WARN (record only): lean_two_jobs manifest fails in $D"
DRYRUN=1 S5_CODE_ROOT=$D SFC_OUT=$OUT/sfc_gates SFC_WORK=$WORK bash $D/experiments/S5_3d/smooth_flux_cmp/sfc.slurm \
  > "$OUT/log/gates_$SEG.log" 2>&1 || { echo "== WARN (record only): the tree's gates failed (log/gates_$SEG.log)"; tail -5 "$OUT/log/gates_$SEG.log"; }
echo "== tree gates: $(grep -c '== sha ok' $OUT/log/gates_$SEG.log) sha gates ok, import walk: $(grep -c 'import walk PASS' $OUT/log/gates_$SEG.log)"
if [ -z "${LTJ_NO_GPU_CHECK:-}" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
    || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
fi
# ---- 2. config + preflight
cd "$D"
$PY -B $SD/code/shc.py config --py $PY --out "$OUT" --work "$WORK" --stock-work "$WORKH" --code-root "$D" \
  --price-root "$PRICE_ROOT" --case-root "$LTJ_CASE_ROOT" \
  --max-procs ${LTJ_MAX_PROCS:-8} --budget ${LTJ_BUDGET:-0.92} --margin-mib ${LTJ_MARGIN_MIB:-2048} \
  --write "$ST/config.json" || { echo "== STOP: config refused"; exit 4; }
$PY -B $LD/code/ltj_sched.py preflight --config "$ST/config.json" ${LTJ_SIM_DIR:+--sim $LTJ_SIM_DIR} \
  || { echo "== STOP: preflight refused (nothing launched)"; exit 4; }
[ -n "${SHC_STOP_AFTER_PREFLIGHT:-}" ] && { echo "== dry run: stop after the preflight ($(grep -c '"id"' $ST/config.json) tasks)"; exit 0; }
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
$PY -B $SD/code/shc.py report --out "$OUT" --price-root "$PRICE_ROOT" --work "$WORK" --sched-state "$ST" --final \
  > "$OUT/log/report_$SEG.log" 2>&1; rrc=$?
echo "== report rc $rrc (md/SMOOTH_FLUX_CMP.md, md/LEAN_CHECKS.md, md/SHC_BOTH_ARMS.md; log/report_$SEG.log)"
exit $src
