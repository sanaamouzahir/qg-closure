#!/bin/bash
# g1s_body.sh -- the body of the g10 unified-stop GPU job (spec G10_STOP_FIX v2.1; ../LOG.md).  Sourced by g1s.slurm with
# S5_CODE_ROOT=<deployed tree>.  Pattern of lean_two_jobs/code/ltj_body.sh: 0 environment, 1 gates (RECORD ONLY), 2 stage
# (CPU, idempotent), 3 config + preflight, 4 the in-job scheduler (admission by measured memory; markers state/rc), 5 the
# report + verify (no jax).  Exit: the scheduler rc (13 = every arms task failed, 10 = every task failed), 4 preflight /
# config / stage refused, 3 no L40S, 6 restart cap.  USR1: tasks stopped, requeue, exit 0.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
GD=$D/experiments/S5_3d/g10_stop_fix
LD=$D/experiments/S5_3d/lean_two_jobs
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
# S5_PIECE_FLOOR is the module default of the production rule; the preset g10s carries its own 1e-10 (recorded in floor_knobs)
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
unset JAX_PLATFORMS
POOL=${G1S_POOL:-/orcd/pool/005/sanaamz/S5_3d/g10_stop_fix}
RUN=${G1S_RUN:-run_g1s}                                   # the short GPU check: G1S_RUN=run_g1c G1S_CHECK=1 (own folders)
OUT=${G1S_OUT:-$MAIN/experiments/S5_3d/g10_stop_fix/$RUN}
WORK=$POOL/work/$RUN
export FOC_LASTFIELD=$POOL/lastfield/$RUN LTJ_MON=$POOL/monitor/$RUN LTJ_DUMP=$POOL/dumps/$RUN
export G1S_SNAP=$POOL/snapshot/$RUN
CASEROOT=$POOL/cases/$RUN
PRICE_LQ=$POOL/prices/$RUN
PRICE_HQ=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d   # job 27564772 tables (read only)
ST=$OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$OUT/log" "$ST" "$WORK" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP" "$G1S_SNAP" "$CASEROOT" "$PRICE_LQ"
echo "== g10 unified-stop job  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
MAXRESTART=${LTJ_MAX_RESTARTS:-200}
if [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  echo "restart cap $MAXRESTART reached at $(date)" > "$OUT/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6
fi
# ---- 1. gates (RECORD ONLY)
( cd "$GD/code" && sha256sum -c --quiet G1S_MANIFEST.sha256 ) || echo "== WARN (record only): g10_stop_fix manifest fails in $D"
DRYRUN=1 S5_CODE_ROOT=$D SFC_OUT=$OUT/sfc_gates SFC_WORK=$WORK bash $D/experiments/S5_3d/smooth_flux_cmp/sfc.slurm \
  > "$OUT/log/gates_$SEG.log" 2>&1 || { echo "== WARN (record only): the tree gates failed (log/gates_$SEG.log)"; tail -5 "$OUT/log/gates_$SEG.log"; }
echo "== tree gates: $(grep -c '== sha ok' $OUT/log/gates_$SEG.log) sha gates ok, import walk: $(grep -c 'import walk PASS' $OUT/log/gates_$SEG.log)"
if [ -z "${LTJ_NO_GPU_CHECK:-}" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
    || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
fi
# ---- 2. stage (read-only sources; idempotent; every restart adds only what is new)
cd "$D"
$PY -B $GD/code/g1s.py stage --out "$OUT" --work "$WORK" --case-root "$CASEROOT" --price-root-lq "$PRICE_LQ" \
  || { echo "== STOP: stage refused"; exit 4; }
# ---- 3. config + preflight
$PY -B $GD/code/g1s.py config --py $PY --out "$OUT" --work "$WORK" --case-root "$CASEROOT" --code-root "$D" --price-root-hq "$PRICE_HQ" --price-root-lq "$PRICE_LQ" \
  --max-procs ${LTJ_MAX_PROCS:-8} --budget ${LTJ_BUDGET:-0.92} --margin-mib ${LTJ_MARGIN_MIB:-2048} \
  --write "$ST/config.json" || { echo "== STOP: config refused"; exit 4; }
if [ -n "${G1S_TEST_FAIL_ARMS:-}" ] && [ -n "${LTJ_SIM_DIR:-}" ]; then   # dry run only: every task command fails at once
  $PY -B -c "import json,sys; p=sys.argv[1]; c=json.load(open(p)); [t.update(cmds=[['false']]) for t in c['tasks']]; json.dump(c,open(p,'w'))" "$ST/config.json"
fi
$PY -B $LD/code/ltj_sched.py preflight --config "$ST/config.json" ${LTJ_SIM_DIR:+--sim $LTJ_SIM_DIR} \
  || { echo "== STOP: preflight refused (nothing launched)"; exit 4; }
[ -n "${G1S_STOP_AFTER_PREFLIGHT:-}" ] && { echo "== dry run: stop after the preflight ($(grep -c '"id"' $ST/config.json) tasks)"; exit 0; }
# ---- 4. the scheduler (background + wait, so the USR1 trap can fire)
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
if [ "${G1S_PART2:-}" = 1 ] && [ "$src" = 0 ]; then         # Part 2: BOTH gen tasks must end rc 0 (the scheduler returns 0 when any task passes)
  for c in KHr_64 TGVL_64; do
    g=$(cat "$ST/rc/gen__$c.rc" 2>/dev/null || echo missing)
    [ "$g" = 0 ] || { echo "== Part 2: gen $c rc $g: exit 14"; src=14; }
  done
fi
$PY -B $GD/code/g1s.py checktable --out "$OUT" --price-root-hq "$PRICE_HQ" --price-root-lq "$PRICE_LQ" > "$OUT/log/checktable_$SEG.log" 2>&1
echo "== checktable rc $? (md/G10_FLOOR_CHECK.md; log/checktable_$SEG.log)"
# ---- 5. report + verify (no jax)
$PY -B $GD/code/g1s.py report --out "$OUT" --price-root-hq "$PRICE_HQ" --price-root-lq "$PRICE_LQ" --final > "$OUT/log/report_$SEG.log" 2>&1; rrc=$?
echo "== report rc $rrc (md/G10_STOP_FIX.md; log/report_$SEG.log)"
$PY -B $GD/code/g1s.py verify --out "$OUT" > "$OUT/log/verify_$SEG.log" 2>&1; vrc=$?
echo "== verify rc $vrc (log/verify_$SEG.log)"
exit $src
