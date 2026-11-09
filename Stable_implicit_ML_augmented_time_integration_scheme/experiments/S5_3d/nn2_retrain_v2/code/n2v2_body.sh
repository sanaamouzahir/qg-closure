#!/bin/bash
# n2v2_body.sh -- the body of the ONE NN2 training v2 GPU job (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md; ../LOG.md).
# Sourced by n2v2.slurm with S5_CODE_ROOT=<deployed tree>.  Mirrors nn2_smoothflux_retrain/code/n2sf_body.sh (the lean
# job-2 environment verbatim; LTJ_JOB=2); v1's environment names N2SF_* are pointed at THIS study's folders (n2v2.py reuses
# n2sf.py's functions).  0. environment; 1. record-only gates + the L40S check (kept refusal); 2. config + preflight
# (memory: kept refusal); 3. the scheduler (ltj_sched.py: admission by measured memory, rc markers resume on requeue);
# 4. the report.  USR1 (900 s before the limit): the scheduler is TERMed, requeue, exit 0.  run_ltj2 is READ ONLY.
set -u
export LTJ_JOB=2
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
ND=$D/experiments/S5_3d/nn2_retrain_v2
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export N2V2_PRESET=${N2V2_PRESET:-g10s}
unset JAX_PLATFORMS
LP=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs
P=${N2V2_POOL_BASE:-/orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2}
RUN=${N2V2_RUN:-run_n2v2}
export N2SF_OUT=${N2V2_OUT:-$MAIN/experiments/S5_3d/nn2_retrain_v2/$RUN}
export N2SF_POOL=${N2V2_POOL:-$P/$RUN}
export N2SF_SRC_OUT=${N2SF_SRC_OUT:-$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2}          # READ ONLY
export N2SF_SRC_WORK=${N2SF_SRC_WORK:-$LP/work/run_ltj2}                                    # READ ONLY
export N2SF_PRICE_ROOT=${N2SF_PRICE_ROOT:-$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/prices/cost_breakeven_3d_like_1d}
V1M=/orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/run_n2sf/models
export N2V2_COMPARE_NETS=${N2V2_COMPARE_NETS:-v1_out=$V1M/n2sf_out_picard,v1_in=$V1M/n2sf_in_picard_loop1,netA=/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab,netB=${N2V2_NETB_DIR:-/orcd/pool/005/sanaamz/S5_3d/n2rt/models/n2rt_A_newdata}}
export FOC_LASTFIELD=${N2V2_LASTFIELD:-$P/lastfield/$RUN}
export LTJ_MON=${N2V2_MON:-$P/monitor/$RUN}
export LTJ_DUMP=${N2V2_DUMP:-$P/dumps/$RUN}
case "$N2SF_OUT" in *lean_two_jobs*|*nn2_smoothflux_retrain*) echo "== STOP: N2SF_OUT is another study's"; exit 4;; esac
case "$N2SF_POOL" in *lean_two_jobs*|*nn2_smoothflux_retrain*) echo "== STOP: N2SF_POOL is another study's"; exit 4;; esac
ST=$N2SF_OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$N2SF_OUT/log" "$ST" "$N2SF_POOL" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP"
echo "== n2v2 job  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $N2SF_OUT  pool $N2SF_POOL  preset $N2V2_PRESET"
echo "== sources (read only): $N2SF_SRC_OUT  $N2SF_SRC_WORK;  compare nets: $N2V2_COMPARE_NETS"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
df -h "$N2SF_POOL" | tail -1 | sed 's/^/== pool disk: /'
MAXRESTART=${N2V2_MAX_RESTARTS:-200}
if [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAXRESTART" ]; then
  echo "restart cap $MAXRESTART reached at $(date)" > "$N2SF_OUT/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6
fi
# ---- 1. gates (RECORD ONLY) + the L40S check (kept)
( cd "$ND/code" && sha256sum -c --quiet N2V2_MANIFEST.sha256 ) || echo "== WARN (record only): n2v2 manifest fails in $D"
echo "== n2v2 manifest: $(grep -c . $ND/code/N2V2_MANIFEST.sha256) files"
DRYRUN=1 S5_CODE_ROOT=$D SFC_OUT=$N2SF_OUT/sfc_gates SFC_WORK=$N2SF_POOL/sfc_gates_work bash $D/experiments/S5_3d/smooth_flux_cmp/sfc.slurm \
  > "$N2SF_OUT/log/gates_$SEG.log" 2>&1 || { echo "== WARN (record only): the tree's gates failed (log/gates_$SEG.log)"; tail -5 "$N2SF_OUT/log/gates_$SEG.log"; }
echo "== tree gates: $(grep -c '== sha ok' $N2SF_OUT/log/gates_$SEG.log) sha gates ok"
if [ -z "${N2V2_NO_GPU_CHECK:-}" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
    || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
fi
# ---- 2. config + preflight (memory: kept refusal)
cd "$D"
$PY -B $ND/code/n2v2.py config --py $PY --max-procs ${N2V2_MAX_PROCS:-8} --budget ${N2V2_BUDGET:-0.92} \
  --margin-mib ${N2V2_MARGIN_MIB:-2048} --write "$ST/config.json" || { echo "== STOP: config refused"; exit 4; }
[ -n "${N2V2_NO_DISKCHECK:-}" ] && echo "== disk preflight SKIPPED (N2V2_NO_DISKCHECK: test only)" || $PY -B $ND/code/n2v2.py diskcheck || { echo "== STOP: disk preflight refused (nothing launched; LOG D3)"; exit 4; }
$PY -B $D/experiments/S5_3d/lean_two_jobs/code/ltj_sched.py preflight --config "$ST/config.json" ${N2V2_SIM_DIR:+--sim $N2V2_SIM_DIR} \
  || { echo "== STOP: preflight refused (nothing launched)"; exit 4; }
[ -n "${N2V2_STOP_AFTER_PREFLIGHT:-}" ] && { echo "== dry run: stop after the preflight ($(grep -c '"id"' $ST/config.json) tasks)"; exit 0; }
# ---- 3. the scheduler (background + wait, so the USR1 trap can fire)
SPID=""
on_usr1() { echo "== USR1 $(date): time limit near: stop the scheduler, requeue (markers resume)"; echo "$(date) $SEG" >> "$ST/usr1.txt"
            [ -n "$SPID" ] && kill -TERM "$SPID" 2>/dev/null && wait "$SPID"
            [ -n "${SLURM_JOB_ID:-}" ] && scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
$PY -B $D/experiments/S5_3d/lean_two_jobs/code/ltj_sched.py run --config "$ST/config.json" --state "$ST" ${N2V2_SIM_DIR:+--sim $N2V2_SIM_DIR} &
SPID=$!
wait $SPID; src=$?
SPID=""
echo "== scheduler rc $src  $(date)"
# ---- 4. report (no jax)
$PY -B $ND/code/n2v2.py report > "$N2SF_OUT/log/report_$SEG.log" 2>&1; rrc=$?
echo "== report rc $rrc (md/N2V2_REPORT.md; log/report_$SEG.log)"
exit $src
