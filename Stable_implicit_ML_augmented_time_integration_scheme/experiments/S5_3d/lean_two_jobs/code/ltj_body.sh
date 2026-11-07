#!/bin/bash
# ltj_body.sh -- the body of the two lean 3-D GPU jobs (spec experiments/S5_3d/spec/LEAN_TWO_JOBS_spec.md v2;
# decisions ../LOG.md).  Sourced by ltj1.slurm / ltj2.slurm with LTJ_JOB=1|2 and S5_CODE_ROOT=<deployed tree>.
#   0. environment (smooth_flux_cmp/sfc.slurm's numerics settings verbatim; PREALLOCATE false; NO memory fraction)
#   1. gates: the deployed tree's own full gate set (DRYRUN=1 sfc.slurm: 70+ sha gates, read-only inputs, nets, price
#      tables, plan, import walk) + this study's manifest (LTJ_MANIFEST.sha256); a GPU visible to JAX must be an L40S
#   2. the scheduler config (ltj.py config) and its preflight (refuses > 0.92 declared, a memory fraction, ...)
#   3. the in-job task-queue scheduler (ltj_sched.py run): admission by measured memory; markers state/rc/*.rc
#   4. the report (sfc_report tables + LEAN_CHECKS.md)
# USR1 (Slurm, 900 s before the limit): the scheduler is TERMed (it stops its tasks, no rc for them), requeue, exit 0.
# Exit: the scheduler's (10 = every task failed, 11 = every reference failed: no science ran, 13 = every arms task
# failed: no method row (7 Nov)), 4 memory preflight /
# config refused, 3 no L40S, 6 restart cap (SLURM_RESTART_COUNT > LTJ_MAX_RESTARTS, default 200; was 20 until 7 Nov).
# Every pre-science check (identity, manifest, tree gates, fingerprint, rung / setup records, scope) is RECORD ONLY
# (Sanaa, 7 Nov): logged, never fatal.
set -u
J=${LTJ_JOB:?LTJ_JOB must be 1 or 2}
export LTJ_JOB=$J
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
LD=$D/experiments/S5_3d/lean_two_jobs
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
unset JAX_PLATFORMS
OUT=${LTJ_OUT:-$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj$J}
POOL=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs
WORK=${LTJ_WORK:-$POOL/work/run_ltj$J}
export FOC_LASTFIELD=${LTJ_LASTFIELD:-$POOL/lastfield/run_ltj$J}
export LTJ_MON=${LTJ_MON:-$POOL/monitor/run_ltj$J}
export LTJ_DUMP=${LTJ_DUMP:-$POOL/dumps/run_ltj$J}
export LTJ_CASE_ROOT=${LTJ_CASE_ROOT:-$POOL/cases/run_ltj$J}
WORKH=/orcd/pool/005/sanaamz/S5_3d/halves_fullT_vs_ark3/work                    # KH / TGV extended production refs (read only)
OLDF=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d
if [ "$J" = 1 ]; then PRICE_ROOT=${LTJ_PRICE_ROOT:-$POOL/prices/run_ltj1}     # the two new cases' L40S tables (built here)
else PRICE_ROOT=$OLDF/prices/cost_breakeven_3d_like_1d; fi                      # job 27564772's locked tables (read only)
NETA=/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab
NETSHAA=66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab
NETB=/orcd/pool/005/sanaamz/S5_3d/n2rt/models/n2rt_A_newdata
NETSHAB=14ac168d6be7aff91846c895eb0cbf0223c36160b65604dadafc138cb11c3170
ST=$OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$OUT/log" "$ST" "$WORK" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP" "$LTJ_CASE_ROOT" "$PRICE_ROOT"
echo "== lean job $J  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  work $WORK"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
MAXRESTART=${LTJ_MAX_RESTARTS:-200}     # 7 Nov: 20 -> 200 (mit_preemptable: job 2 reached 3 restarts in 40 min); guard kept
if [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  echo "restart cap $MAXRESTART reached at $(date)" > "$OUT/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6
fi
# ---- 1. gates
# RECORD ONLY (Sanaa 7 Nov: pre-science checks never block): the manifest and the tree gates are logged, never fatal
( cd "$LD/code" && sha256sum -c --quiet LTJ_MANIFEST.sha256 ) || echo "== WARN (record only): lean_two_jobs manifest fails in $D"
echo "== lean_two_jobs manifest: ok ($(grep -c . $LD/code/LTJ_MANIFEST.sha256) files)"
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
$PY -B $LD/code/ltj.py config --job $J --py $PY --out "$OUT" --work "$WORK" --stock-work "$WORKH" --code-root "$D" \
  --price-root "$PRICE_ROOT" --net-a "$NETA" --net-sha-a "$NETSHAA" --net-b "$NETB" --net-sha-b "$NETSHAB" \
  --max-procs ${LTJ_MAX_PROCS:-8} --budget ${LTJ_BUDGET:-0.92} --margin-mib ${LTJ_MARGIN_MIB:-2048} \
  --write "$ST/config.json" || { echo "== STOP: config refused"; exit 4; }
$PY -B $LD/code/ltj_sched.py preflight --config "$ST/config.json" ${LTJ_SIM_DIR:+--sim $LTJ_SIM_DIR} \
  || { echo "== STOP: preflight refused (nothing launched)"; exit 4; }
[ -n "${LTJ_STOP_AFTER_PREFLIGHT:-}" ] && { echo "== dry run: stop after the preflight ($(grep -c '"id"' $ST/config.json) tasks)"; exit 0; }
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
$PY -B $LD/code/ltj.py report --out "$OUT" --price-root "$PRICE_ROOT" --work "$WORK" --sched-state "$ST" --final \
  > "$OUT/log/report_$SEG.log" 2>&1; rrc=$?
echo "== report rc $rrc (md/SMOOTH_FLUX_CMP.md, md/LEAN_CHECKS.md; log/report_$SEG.log)"
exit $src
