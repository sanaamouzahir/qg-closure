#!/bin/bash
# pec_body_v5.sh -- (13 Nov) = pec_body_v3.sh with config pec_v3.py (tasks enter via pec_relax.py), tables pec_report_v5.py,
# the stored KH start checked.  pec_body_v3.sh -- (13 Nov, additive copy of pec_body.sh) config by pec_v2.py (admission from measured peaks, budget 0.85,
# 16 processes, decoupled OOM cap), tables by pec_report_v4.py; everything else = pec_body.sh.  Old header follows:
# pec_body.sh -- the body of the CFL x Peclet sweep GPU job (../LOG.md).  Sourced by pec.slurm with S5_CODE_ROOT=<tree>.
# The pattern of cmp_gaps/code/cgp_body.sh (ltj_body lineage):
#   0. environment: deterministic ops, PREALLOCATE false, NO job-level memory fraction (each task process gets its own
#      fraction from pec_shim.py, set before jax is imported; ltj_sched's preflight forbids a job-level one)
#   1. gates RECORD ONLY (manifests); a GPU visible to JAX must be an L40S (the one refusal kept)
#   2. the in-job IMPORT PREFLIGHT (standing rule): a fresh CPU process imports the real chain of every task (exit 4)
#   3. scheduler config (pec.py config) + preflight (ltj_sched.py)
#   4. the in-job task-queue scheduler (admission by measured memory, budget 0.90; markers state/rc/*.rc; requeue resumes)
#   5. the report (pec.py report: tables/, md + all-columns csv; no PNG)
# JOB INPUTS (every one refused when unset):
#   PEC_OUT     run folder (state/, log/, json/, tables/)
#   PEC_POOL    pool folder: work/, lastfield/, monitor/, dumps/, cases/, prices/ of this run are made under it
#   PEC_PHASE   pilot | fill | smoke          PEC_CASES  TGV | KH | TGV,KH
#   optional: PEC_KEEP (final tables copied there, sha-checked; may be on the pool), PEC_STALL_S (1800: watchdog),
#   PEC_TB_EVERY_S (3600: periodic tracebacks), PEC_LABELS (explicit label list: balance two jobs by work), PEC_OLD_PRICES (1: the old exclusive
#   in-job price table), PEC_MAX_PROCS (12), PEC_BUDGET (0.90), PEC_MARGIN_MIB (2048), PEC_CASE_ROOT (default PEC_POOL/cases: a
#   later phase points at the pilot's case root to reuse its setups, references are found under the same PEC_POOL/work)
# USR1 (Slurm, 900 s before the limit): the scheduler is TERMed (no rc for its tasks), requeue, exit 0.
# Exit: the scheduler's (10 every task failed, 11 every reference failed, 13 every arms task failed), 4 import check /
# preflight / config / input refused, 3 no L40S, 6 restart cap.
set -u
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
CD=$D/experiments/S5_3d/pe_cfl_sweep/code
LD=$D/experiments/S5_3d/lean_two_jobs
PY=$MAIN/env/bin/python
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
need() { [ -n "${!1:-}" ] || { echo "== STOP: job input $1 is not set"; exit 4; }; }
need PEC_OUT; need PEC_POOL; need PEC_PHASE; need PEC_CASES
# 13 Nov (Sanaa, option b): the high-conduction KH rows start from the stored production KH state (scratch copy)
need PEC_KH_START
export PEC_KH_START PEC_KH_START_SHA=${PEC_KH_START_SHA:-79ff9ffff9645cfa3a291f5137a940640b1ade87987aa6fccb3251bf38a0dbd0} PEC_RELAX_LABELS=${PEC_RELAX_LABELS:-PK4_64,PK5_64}
case "$(readlink -f $PEC_KH_START)" in /orcd/pool*) echo "== STOP: PEC_KH_START is on /orcd/pool"; exit 4;; esac
echo "$PEC_KH_START_SHA  $PEC_KH_START" | sha256sum -c --quiet || { echo "== STOP: PEC_KH_START sha mismatch"; exit 4; }
# 13 Nov (main): /orcd/pool reads hung jobs at zero CPU: the working roots must be on scratch (or home), never the pool
for v in PEC_OUT PEC_POOL PEC_CASE_ROOT; do
  [ -n "${!v:-}" ] && case "$(readlink -f ${!v} 2>/dev/null || echo ${!v})" in /orcd/pool*) echo "== STOP: $v=${!v} is on /orcd/pool (use scratch)"; exit 4;; esac
done
export PEC_STALL_S=${PEC_STALL_S:-1800} PEC_TB_EVERY_S=${PEC_TB_EVERY_S:-3600}
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
[ -n "${PEC_DRY_BODY:-}" ] || unset JAX_PLATFORMS
OUT=$PEC_OUT
WORK=$PEC_POOL/work
export FOC_LASTFIELD=$PEC_POOL/lastfield LTJ_MON=$PEC_POOL/monitor LTJ_DUMP=$PEC_POOL/dumps
CASEROOT=${PEC_CASE_ROOT:-$PEC_POOL/cases}
PRICE_ROOT=$PEC_POOL/prices
ST=$OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$OUT/log" "$ST" "$WORK" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP" "$CASEROOT" "$PRICE_ROOT"
echo "== pec sweep phase $PEC_PHASE cases $PEC_CASES  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  pool $PEC_POOL"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
if [ "${SLURM_RESTART_COUNT:-0}" -gt "${PEC_MAX_RESTARTS:-100}" ]; then
  echo "restart cap reached at $(date)" > "$OUT/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6
fi
# ---- 1. gates (RECORD ONLY)
( cd "$CD" && sha256sum -c --quiet PEC_MANIFEST.sha256 ) || echo "== WARN (record only): pe_cfl_sweep manifest fails in $D"
( cd "$LD/code" && sha256sum -c --quiet LTJ_MANIFEST.sha256 ) || echo "== WARN (record only): lean_two_jobs manifest fails in $D"
if [ -z "${LTJ_NO_GPU_CHECK:-}" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
    || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
fi
# ---- 2. the in-job import preflight (fresh CPU process: the real import chain of every task)
cd "$D"
JAX_PLATFORMS=cpu LTJ_JOB=pec LTJ_CASE_ROOT=$CASEROOT timeout 900 $PY -X faulthandler -B $CD/pec.py importcheck > "$OUT/log/importcheck_$SEG.log" 2>&1 \
  || { echo "== STOP: import preflight failed (log/importcheck_$SEG.log)"; tail -20 "$OUT/log/importcheck_$SEG.log"; exit 4; }
tail -1 "$OUT/log/importcheck_$SEG.log"
# ---- 3. config + preflight
$PY -B $CD/pec_v3.py config --phase $PEC_PHASE --cases $PEC_CASES --py $PY --out "$OUT" --work "$WORK" --code-root "$D" \
  --case-root "$CASEROOT" --price-root "$PRICE_ROOT" --max-procs ${PEC_MAX_PROCS:-16} --budget ${PEC_BUDGET:-0.85} \
  ${PEC_LABELS:+--labels $PEC_LABELS} ${PEC_OLD_PRICES:+--old-prices} \
  --margin-mib ${PEC_MARGIN_MIB:-2048} --write "$ST/config.json" || { echo "== STOP: config refused"; exit 4; }
$PY -B $LD/code/ltj_sched.py preflight --config "$ST/config.json" ${LTJ_SIM_DIR:+--sim $LTJ_SIM_DIR} \
  || { echo "== STOP: preflight refused (nothing launched)"; exit 4; }
[ -n "${PEC_STOP_AFTER_PREFLIGHT:-}" ] && { echo "== dry run: stop after the preflight ($(grep -c '"id"' $ST/config.json) tasks)"; exit 0; }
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
# ---- 5. report (no jax, no PNG)
timeout 1800 $PY -X faulthandler -B $CD/pec_report_v5.py --out "$OUT" --case-root "$CASEROOT" --price-root "$PRICE_ROOT" --tables "$OUT/tables" --final > "$OUT/log/report_$SEG.log" 2>&1; rrc=$?
echo "== report rc $rrc (tables/: SUMMARY.md, cases.md, cells_TGV.md, cells_KH.md, *_all_columns.csv; log/report_$SEG.log)"
# ---- 6. ONLY the final tables to the keep folder (PEC_KEEP, e.g. on the pool): copy + sha256 check, bounded in time
if [ -n "${PEC_KEEP:-}" ] && [ $rrc = 0 ] && [ -d "$OUT/tables" ]; then
  K=$PEC_KEEP/$(basename $OUT)_tables_$SEG
  ( cd "$OUT/tables" && find . -type f -exec sha256sum {} + > "$OUT/tables.sha256" ) && timeout 1200 mkdir -p "$K" && \
    timeout 1800 cp -r "$OUT/tables/." "$K/" && ( cd "$K" && timeout 1200 sha256sum -c --quiet "$OUT/tables.sha256" ) \
    && echo "== tables kept: $K (sha256 OK)" || echo "== WARN: keep copy to $K failed or timed out (the tables stay in $OUT/tables)"
fi
exit $src
