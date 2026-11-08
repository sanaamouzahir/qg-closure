#!/bin/bash
# n2sf_body.sh -- the body of the ONE NN2 smooth-flux retrain GPU job (spec experiments/S5_3d/spec/
# NN2_SMOOTHFLUX_RETRAIN_spec.md v1; decisions ../LOG.md D1).  Sourced by n2sf.slurm with S5_CODE_ROOT=<deployed tree>.
# Mirrors lean_two_jobs/code/ltj_body.sh (job 2's environment verbatim; LTJ_JOB=2):
#   0. environment; 1. record-only gates (this study's manifest, the tree's sfc gates) + the L40S check (kept refusal);
#   2. the scheduler config (n2sf.py config) and its preflight (ltj_sched.py preflight: memory, kept refusal);
#   3. the scheduler (ltj_sched.py run: admission by measured memory, markers state/rc/*.rc resume on requeue);
#   4. the report (n2sf.py report --final).
# USR1 (900 s before the limit): the scheduler is TERMed (its tasks stop without markers), requeue, exit 0.
# Exit: the scheduler's (10 every task failed, 11 every data-generation task failed, 13 every arms task failed),
# 4 preflight / config refused, 3 no L40S, 6 restart cap.  run_ltj2 (out and work) is READ ONLY.
set -u
export LTJ_JOB=2
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
ND=$D/experiments/S5_3d/nn2_smoothflux_retrain
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
unset JAX_PLATFORMS
LP=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs
P=${N2SF_POOL_BASE:-/orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain}
RUN=${N2SF_RUN:-run_n2sf}
export N2SF_OUT=${N2SF_OUT:-$MAIN/experiments/S5_3d/nn2_smoothflux_retrain/$RUN}
export N2SF_POOL=${N2SF_POOL:-$P/$RUN}
export N2SF_SRC_OUT=${N2SF_SRC_OUT:-$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2}          # READ ONLY
export N2SF_SRC_WORK=${N2SF_SRC_WORK:-$LP/work/run_ltj2}                                    # READ ONLY
export N2SF_PRICE_ROOT=${N2SF_PRICE_ROOT:-$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d}
export FOC_LASTFIELD=${N2SF_LASTFIELD:-$P/lastfield/$RUN}
export LTJ_MON=${N2SF_MON:-$P/monitor/$RUN}
export LTJ_DUMP=${N2SF_DUMP:-$P/dumps/$RUN}
case "$N2SF_OUT" in *lean_two_jobs*) echo "== STOP: N2SF_OUT is inside lean_two_jobs"; exit 4;; esac
case "$N2SF_POOL" in *lean_two_jobs*) echo "== STOP: N2SF_POOL is inside lean_two_jobs"; exit 4;; esac
ST=$N2SF_OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$N2SF_OUT/log" "$ST" "$N2SF_POOL" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP"
echo "== n2sf job  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $N2SF_OUT  pool $N2SF_POOL"
echo "== sources (read only): $N2SF_SRC_OUT  $N2SF_SRC_WORK  prices $N2SF_PRICE_ROOT"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
MAXRESTART=${N2SF_MAX_RESTARTS:-200}
if [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  echo "restart cap $MAXRESTART reached at $(date)" > "$N2SF_OUT/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6
fi
# ---- 1. gates (RECORD ONLY, Sanaa 7 Nov) + the L40S check (kept)
( cd "$ND/code" && sha256sum -c --quiet N2SF_MANIFEST.sha256 ) || echo "== WARN (record only): n2sf manifest fails in $D"
echo "== n2sf manifest: $(grep -c . $ND/code/N2SF_MANIFEST.sha256) files"
DRYRUN=1 S5_CODE_ROOT=$D SFC_OUT=$N2SF_OUT/sfc_gates SFC_WORK=$N2SF_POOL/sfc_gates_work bash $D/experiments/S5_3d/smooth_flux_cmp/sfc.slurm \
  > "$N2SF_OUT/log/gates_$SEG.log" 2>&1 || { echo "== WARN (record only): the tree's gates failed (log/gates_$SEG.log)"; tail -5 "$N2SF_OUT/log/gates_$SEG.log"; }
echo "== tree gates: $(grep -c '== sha ok' $N2SF_OUT/log/gates_$SEG.log) sha gates ok"
if [ -z "${N2SF_NO_GPU_CHECK:-}" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
    || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
fi
# ---- 2. config + preflight (memory: kept refusal)
cd "$D"
$PY -B $ND/code/n2sf.py config --py $PY --max-procs ${N2SF_MAX_PROCS:-8} --budget ${N2SF_BUDGET:-0.92} \
  --margin-mib ${N2SF_MARGIN_MIB:-2048} --write "$ST/config.json" || { echo "== STOP: config refused"; exit 4; }
$PY -B $D/experiments/S5_3d/lean_two_jobs/code/ltj_sched.py preflight --config "$ST/config.json" ${N2SF_SIM_DIR:+--sim $N2SF_SIM_DIR} \
  || { echo "== STOP: preflight refused (nothing launched)"; exit 4; }
[ -n "${N2SF_STOP_AFTER_PREFLIGHT:-}" ] && { echo "== dry run: stop after the preflight ($(grep -c '"id"' $ST/config.json) tasks)"; exit 0; }
# ---- 3. the scheduler (background + wait, so the USR1 trap can fire)
SPID=""
on_usr1() { echo "== USR1 $(date): time limit near: stop the scheduler, requeue (markers resume)"; echo "$(date) $SEG" >> "$ST/usr1.txt"
            [ -n "$SPID" ] && kill -TERM "$SPID" 2>/dev/null && wait "$SPID"
            [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
$PY -B $D/experiments/S5_3d/lean_two_jobs/code/ltj_sched.py run --config "$ST/config.json" --state "$ST" ${N2SF_SIM_DIR:+--sim $N2SF_SIM_DIR} &
SPID=$!
wait $SPID; src=$?
SPID=""
echo "== scheduler rc $src  $(date)"
# ---- 4. report (no jax)
$PY -B $ND/code/n2sf.py report --final > "$N2SF_OUT/log/report_$SEG.log" 2>&1; rrc=$?
echo "== report rc $rrc (md/N2SF_REPORT.md, md/SMOOTH_FLUX_CMP.md; log/report_$SEG.log)"
exit $src
