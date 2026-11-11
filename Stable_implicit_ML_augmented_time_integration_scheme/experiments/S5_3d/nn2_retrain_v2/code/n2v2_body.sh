#!/bin/bash
# n2v2_body.sh -- the body of the ONE NN2 training v2 GPU job (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md; ../LOG.md).
# Sourced by n2v2.slurm with S5_CODE_ROOT=<deployed tree>.  Mirrors nn2_smoothflux_retrain/code/n2sf_body.sh (the lean
# job-2 environment verbatim; LTJ_JOB=2); v1's environment names N2SF_* are pointed at THIS job's folders (n2v2.py reuses
# n2sf.py's functions).  0. environment + the job inputs (refusals); 1. record-only gates + the L40S check (kept refusal);
# 1b. the inputs check + RUN_MANIFEST.json; 2. config + preflight (memory: kept refusal); 3. the scheduler (ltj_sched.py:
# admission by measured memory, rc markers resume on requeue); 4. the report.  USR1 (900 s before the limit): the
# scheduler is TERMed, requeue, exit 0.
# Sanaa 10 Nov: data location is a JOB INPUT, never hard-coded.  Required (sbatch --export), no defaults:
#   N2V2_RECORDS       the records root (read only; <root>/out/<split>/<case>/N####/meta.json + r_<j>.npz)
#   N2V2_OUT           this run's output folder (log, state, json, md, RUN_MANIFEST.json)
#   N2V2_POOL          this run's pool folder (models, memmaps, monitor, dumps, last fields)
#   N2V2_COMPARE_NETS  'none' or label=dir,label=dir (the comparison nets of evalnets; every dir must exist)
# Optional: N2V2_DETERMINISTIC 0 (default) | 1 (speed fix A: the train task's GPU determinism).
# Optional: N2V2_PLAN outofloop (default) | full (legacy generating pipeline: then also N2V2_SRC_OUT / N2V2_SRC_WORK)
#   | inloop (11 Nov: train_in from an EXISTING parent).  Plan inloop replaces N2V2_RECORDS by FOUR required inputs:
#   N2V2_PARENT_NET (the out-of-loop model dir), N2V2_PARENT_SHA256 (its pinned weights sha256), N2V2_RECORDS_OUT (the
#   parent's out-of-loop records root), N2V2_RECORDS_LOOP (the in-loop records root, nn2_data_v3 with the parent in the
#   loop); step 0b `n2v2.py combine` checks them and builds N2V2_OUT/records_combined (hard links) = N2V2_RECORDS.
# The data's preset label is READ FROM THE DATA (n2v2.py inputs); N2V2_PRESET, when set, must equal it.
# The slurm log goes where the submit line says (sbatch -o $N2V2_OUT/log/%x.%j.log).
set -u
export LTJ_JOB=2
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
# Speed fix A (Sanaa 10 Nov): N2V2_DETERMINISTIC=0|1 (job input, default 0) -- the TRAINING task only (n2v2.py train)
# drops --xla_gpu_deterministic_ops=true when 0 (every other task of the job keeps it).  0: the fit is no longer
# bit-for-bit reproducible and a resumed fit is not exactly the uninterrupted one (losses agree within noise).
export N2V2_DETERMINISTIC=${N2V2_DETERMINISTIC:-0}
case "$N2V2_DETERMINISTIC" in 0|1) ;; *) echo "== STOP: N2V2_DETERMINISTIC=$N2V2_DETERMINISTIC: 0 | 1"; exit 2;; esac
# Loss E (11 Nov): N2V2_LOSS=A (default, today's loss bit for bit) | E (the solver's measure relative to |d_k|_S; then
# N2V2_SOLVER_WEIGHTS = folder of norm_check_<case>.json and N2V2_SOLVER_WEIGHTS_SHA256 = case=sha,... are required,
# checked by `n2v2.py inputs` at step 1b; N2V2_FIT_PATH=original is refused under E).
export N2V2_LOSS=${N2V2_LOSS:-A}
case "$N2V2_LOSS" in A|E) ;; *) echo "== STOP: N2V2_LOSS=$N2V2_LOSS: A | E"; exit 2;; esac
if [ "$N2V2_LOSS" = E ]; then
  [ -d "${N2V2_SOLVER_WEIGHTS:-/nonexistent}" ] || { echo "== STOP: N2V2_LOSS=E: N2V2_SOLVER_WEIGHTS (folder of norm_check_<case>.json) unset or missing"; exit 2; }
  [ -n "${N2V2_SOLVER_WEIGHTS_SHA256:-}" ] || { echo "== STOP: N2V2_LOSS=E: N2V2_SOLVER_WEIGHTS_SHA256 (case=sha256,...) not set"; exit 2; }
  [ "${N2V2_FIT_PATH:-overlap}" = overlap ] || { echo "== STOP: N2V2_LOSS=E: N2V2_FIT_PATH=${N2V2_FIT_PATH} refused (batch-1 mis-broadcast)"; exit 2; }
fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
ND=$D/experiments/S5_3d/nn2_retrain_v2
PY=${N2V2_PY:-$MAIN/env/bin/python}
# ---- 0. the job inputs (refusal: exit 2, nothing written)
PLAN=${N2V2_PLAN:-outofloop}
case "$PLAN" in outofloop|full|inloop) ;; *) echo "== STOP: N2V2_PLAN=$PLAN: outofloop | full | inloop"; exit 2;; esac
export N2V2_PLAN=$PLAN
if [ "$PLAN" = inloop ]; then
  [ -z "${N2V2_RECORDS+set}" ] || { echo "== STOP: plan inloop: N2V2_RECORDS must NOT be set (it is built: N2V2_OUT/records_combined)"; exit 2; }
  for v in N2V2_PARENT_NET N2V2_PARENT_SHA256 N2V2_RECORDS_OUT N2V2_RECORDS_LOOP; do
    [ -n "${!v:-}" ] || { echo "== STOP: plan inloop: $v is not set: a required job input; no default"; exit 2; }
  done
  for v in N2V2_PARENT_NET N2V2_RECORDS_OUT N2V2_RECORDS_LOOP; do
    [ -d "${!v}" ] || { echo "== STOP: plan inloop: $v=${!v} does not exist (or is not a directory)"; exit 2; }
  done
  N2V2_RECORDS=$N2V2_OUT/records_combined                                # built in step 0b (not yet checked)
fi
for v in N2V2_RECORDS N2V2_OUT N2V2_POOL N2V2_COMPARE_NETS; do
  [ -n "${!v:-}" ] || { echo "== STOP: $v is not set: a required job input (sbatch --export=ALL,$v=...); no default"; exit 2; }
done
[ "$PLAN" = inloop ] || [ -d "$N2V2_RECORDS" ] || { echo "== STOP: N2V2_RECORDS=$N2V2_RECORDS does not exist (or is not a directory)"; exit 2; }
if [ "$(printf '%s' "$N2V2_COMPARE_NETS" | tr 'A-Z' 'a-z')" != none ]; then
  for item in $(printf '%s' "$N2V2_COMPARE_NETS" | tr ',' ' '); do
    d=${item#*=}
    [ "$d" != "$item" ] && [ -d "$d" ] || { echo "== STOP: N2V2_COMPARE_NETS entry '$item': not label=<existing dir>"; exit 2; }
  done
fi
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
if [ "$PLAN" = full ]; then
  for v in N2V2_SRC_OUT N2V2_SRC_WORK; do
    [ -d "${!v:-/nonexistent}" ] || { echo "== STOP: plan full: $v (read-only source) unset or missing"; exit 2; }
  done
  export N2SF_SRC_OUT=$N2V2_SRC_OUT N2SF_SRC_WORK=$N2V2_SRC_WORK
else
  unset N2SF_SRC_OUT N2SF_SRC_WORK
fi
unset N2SF_PRICE_ROOT                                                    # not used by this job (v1's report only)
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
unset JAX_PLATFORMS
export N2SF_OUT=$N2V2_OUT N2SF_POOL=$N2V2_POOL
export FOC_LASTFIELD=$N2V2_POOL/lastfield LTJ_MON=$N2V2_POOL/monitor LTJ_DUMP=$N2V2_POOL/dumps
RIN="$N2V2_RECORDS"; [ "$PLAN" = inloop ] && RIN="$N2V2_RECORDS_OUT $N2V2_RECORDS_LOOP $N2V2_PARENT_NET"
for x in "$N2SF_OUT" "$N2SF_POOL"; do
  case "$x" in *lean_two_jobs*|*nn2_smoothflux_retrain*) echo "== STOP: $x is another study's folder"; exit 2;; esac
  for r in $RIN; do
    case "$(readlink -f "$x" 2>/dev/null || echo "$x")/" in "$(readlink -f "$r")"/*) echo "== STOP: output $x inside the input $r"; exit 2;; esac
  done
done
ST=$N2SF_OUT/state
SEG="${SLURM_JOB_ID:-nojob}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$N2SF_OUT/log" "$ST" "$N2SF_POOL" "$FOC_LASTFIELD" "$LTJ_MON" "$LTJ_DUMP" || { echo "== STOP: cannot create the output folders"; exit 2; }
echo "== n2v2 job  tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  plan $PLAN"
echo "== inputs: records $N2V2_RECORDS  compare nets $N2V2_COMPARE_NETS;  outputs: out $N2SF_OUT  pool $N2SF_POOL"
echo "== training loss: N2V2_LOSS=$N2V2_LOSS${N2V2_SOLVER_WEIGHTS:+  solver weights $N2V2_SOLVER_WEIGHTS}"
echo "== training GPU determinism: N2V2_DETERMINISTIC=$N2V2_DETERMINISTIC ($([ "$N2V2_DETERMINISTIC" = 1 ] && echo 'deterministic ops ON' || echo 'deterministic ops OFF for the train task; other tasks ON'))"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}  segment $SEG"
if [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol > /dev/null; then              # record only: where the slurm log goes
  so=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*StdOut=\([^ ]*\).*/\1/p' | head -1)
  case "$so" in "$N2SF_OUT"/*) echo "== slurm log: $so";; *) echo "== WARN (record only): slurm log $so is not under N2V2_OUT (submit with -o \$N2V2_OUT/log/%x.%j.log)";; esac
fi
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
cd "$D"
# ---- 0b. plan inloop (no jax): the pinned parent checked (complete, weights sha == manifest == N2V2_PARENT_SHA256) and
#      the combined records root built (out-of-loop = the parent's training data by data sha; in-loop = made with the
#      pinned parent in the loop); refusal: exit 2
if [ "$PLAN" = inloop ]; then
  $PY -B $ND/code/n2v2.py combine > "$N2SF_OUT/log/combine_$SEG.log" 2>&1; rcb=$?
  grep -v '^N2V2_RECORDS=' "$N2SF_OUT/log/combine_$SEG.log" | tail -4
  [ $rcb = 0 ] || { echo "== STOP: plan inloop: parent / records refused (rc $rcb; log/combine_$SEG.log)"; exit 2; }
  export N2V2_RECORDS=$(sed -n 's/^N2V2_RECORDS=//p' "$N2SF_OUT/log/combine_$SEG.log" | tail -1)
  echo "== plan inloop: parent $N2V2_PARENT_NET (sha ${N2V2_PARENT_SHA256:0:16}), records $N2V2_RECORDS_OUT + $N2V2_RECORDS_LOOP -> $N2V2_RECORDS"
  # loss E in-loop (11 Nov): the parent's training loss read from its manifest (loss_E.mode; no key = A, the 1a020498
  # nets).  Doctrine: warm from the ACCURACY CHAMPION (scored in the solver's measure), whichever loss trained it.
  # N2V2_PARENT_LOSS (optional, A | E): the submitter's declaration of which net was chosen; refused (rc 2) if it is
  # not the parent's own mode.  Unset: record only.
  PL=$($PY -c "import json,sys; m=json.load(open(sys.argv[1])); print((m.get('loss_E') or {}).get('mode') or 'A')" "$N2V2_PARENT_NET/manifest.json" 2>/dev/null)
  case "$PL" in A|E) ;; *) echo "== STOP: plan inloop: parent manifest loss mode unreadable ($PL)"; exit 2;; esac
  if [ -n "${N2V2_PARENT_LOSS:-}" ] && [ "$N2V2_PARENT_LOSS" != "$PL" ]; then
    echo "== STOP: plan inloop: N2V2_PARENT_LOSS=$N2V2_PARENT_LOSS but the parent was trained with loss $PL"; exit 2
  fi
  echo "== plan inloop: parent trained with loss $PL${N2V2_PARENT_LOSS:+ (declared)}; this round trains with loss $N2V2_LOSS$([ "$PL" = "$N2V2_LOSS" ] || echo '  (WARN record only: parent and round losses differ)')"
fi
# ---- 1b. the inputs: records root checked, the preset label READ FROM THE DATA, RUN_MANIFEST.json (refusal: exit 2)
$PY -B $ND/code/n2v2.py inputs > "$N2SF_OUT/log/inputs_$SEG.log" 2>&1; ri=$?
cat "$N2SF_OUT/log/inputs_$SEG.log" | grep -v '^N2V2_DATA_PRESET=' | tail -4
[ $ri = 0 ] || { echo "== STOP: inputs refused (rc $ri; log/inputs_$SEG.log)"; exit 2; }
DP=$(sed -n 's/^N2V2_DATA_PRESET=//p' "$N2SF_OUT/log/inputs_$SEG.log" | tail -1)
if [ -n "$DP" ]; then export N2V2_PRESET=$DP; fi
[ -n "${N2V2_PRESET:-}" ] || { echo "== STOP: no preset label (no data and no N2V2_PRESET)"; exit 2; }
echo "== data preset $N2V2_PRESET (from the data's meta.json); run manifest $N2SF_OUT/RUN_MANIFEST.json"
if [ -z "${N2V2_NO_GPU_CHECK:-}" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; assert 'L40S' in d.device_kind, d.device_kind; print('== GPU visible to JAX:', d.device_kind)" \
    || { echo "== NO L40S visible to JAX: refusing to run"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
fi
# ---- 2. config + preflight (memory: kept refusal)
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
