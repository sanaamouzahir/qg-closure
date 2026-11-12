#!/bin/bash
# IN-LOOP ROUND 1, stage 4: training (owner H1).  Run by il.slurm on the job's L40S as `bash $IL_JOBDIR/stage4.sh` with
# il_env.sh sourced.  Starts only when $IL_DATA_ROOT/stage3/DONE.json exists (else rc 2, nothing written).
# Inputs: the stage-2 in-loop records ($IL_DATA_ROOT/stage2/records) + the 2,608 stored out-of-loop records (IL_RECORDS_OUT
# below).  Net: IL_NET_PARENT (the UNMARKED loss-E net 8ddd6f83) extended by 3 zero-weight input channels (pass k, member
# flag, log2(dt/h); il_net.extend, once).  Loss E (pinned solver weights below), selection loss projected.
# Outputs: $IL_DATA_ROOT/stage4/model (+ model_zm, the projected run-time copy), then $IL_DATA_ROOT/stage4/DONE.json LAST.
# rc 0 = success.  Resumable: a rerun from the top reuses parent_ext, the memmaps (their json names the records) and the
# fit state (model/state/fit_state.pkl, saved every epoch); a complete model is not retrained.
set -u
for v in IL_DATA_ROOT S5_CODE_ROOT DJ_PY IL_NET_PARENT; do
  [ -n "${!v:-}" ] || { echo "== STAGE4 STOP: $v not set (il_env.sh)"; exit 2; }
done
# ---- fixed inputs of round 1 (pool paths and pins; read-only)
IL_RECORDS_OUT=${IL_RECORDS_OUT:-/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced/trainer_root}
IL_RECORDS_OUT_N=2608
IL_NET_PARENT_SHA256=8ddd6f8350131c2b5b473ec749ee9008a1daa98b1c96b34feccaa1bbd01aa805
export N2V2_SOLVER_WEIGHTS=${N2V2_SOLVER_WEIGHTS:-/orcd/pool/005/sanaamz/S5_3d/nn2_combined_diag_20261111/run_ab/a}
export N2V2_SOLVER_WEIGHTS_SHA256=KHr_64=d1ca77326735ad95f0d66c39f293b3104ac28812b4f5c469d62fca6f03bd2a43,TGVL_64=bad6b361820cdea8df482a3c8ef185d8aebcd8a41fb95e101a242867e9f38b1a
# (= the loss-E out-of-loop run's manifest loss_E.weights_sha256; weights_sha256_all 86d3d7d5...)
S4=$IL_DATA_ROOT/stage4
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/code
PY=$DJ_PY
echo "== STAGE4 $(date) node $(hostname) job ${SLURM_JOB_ID:-none}"
[ -f "$IL_DATA_ROOT/stage3/DONE.json" ] || { echo "== STAGE4 STOP: $IL_DATA_ROOT/stage3/DONE.json absent"; exit 2; }
if [ -f "$S4/DONE.json" ]; then echo "== STAGE4 already done:"; cat "$S4/DONE.json"; exit 0; fi
[ -d "$IL_DATA_ROOT/stage2/records" ] || { echo "== STAGE4 STOP: no $IL_DATA_ROOT/stage2/records"; exit 2; }
[ -d "$IL_RECORDS_OUT" ] || { echo "== STAGE4 STOP: no $IL_RECORDS_OUT"; exit 2; }
n=$(find "$IL_RECORDS_OUT" -name 'r_*.npz' | wc -l)
[ "$n" = "$IL_RECORDS_OUT_N" ] || { echo "== STAGE4 STOP: $IL_RECORDS_OUT holds $n records, want $IL_RECORDS_OUT_N"; exit 2; }
sha=$(sha256sum "$IL_NET_PARENT/weights.pkl" | cut -d' ' -f1)
[ "$sha" = "$IL_NET_PARENT_SHA256" ] || { echo "== STAGE4 STOP: $IL_NET_PARENT weights sha $sha != $IL_NET_PARENT_SHA256"; exit 2; }
for c in KHr_64 TGVL_64; do
  [ -f "$N2V2_SOLVER_WEIGHTS/norm_check_$c.json" ] || { echo "== STAGE4 STOP: no solver weights for $c"; exit 2; }
done
export N2V2_LOSS=E N2V2_FIT_PATH=overlap
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION JAX_PLATFORMS
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== STAGE4 GPU:', d.device_kind)" \
  || { echo "== STAGE4 STOP: no GPU visible to JAX"; exit 3; }
mkdir -p "$S4/log"
# ---- 1. the extended unmarked parent (once; a partial one from a kill is redone)
EXT=$S4/parent_ext
if [ ! -f "$EXT/manifest.json" ] || [ ! -f "${EXT}_zm/manifest.json" ]; then
  rm -rf "$EXT" "${EXT}_zm"
  $PY -B $C/il_net.py "$IL_NET_PARENT" "$EXT" --expect-sha "$IL_NET_PARENT_SHA256" || { echo "== STAGE4 STOP: il_net.extend failed"; exit 5; }
fi
# ---- 2. inputs of il_train
export IL_JOB=$IL_DATA_ROOT IL_WAIT_S=0
export IL_RECORDS_OUT IL_RECORDS_LOOP=$IL_DATA_ROOT/stage2/records
export IL_PARENT=$EXT IL_PARENT_SHA256=$(sha256sum "$EXT/weights.pkl" | cut -d' ' -f1)
export IL_OUT=$S4 IL_NAME=model IL_MODEL_DIR=$S4/model
echo "== STAGE4 parent (extended) $EXT sha $IL_PARENT_SHA256; out-of-loop $IL_RECORDS_OUT ($n); in-loop $IL_RECORDS_LOOP"
$PY -B $C/il_train.py list > "$S4/log/list_${SLURM_JOB_ID:-x}.json" || { echo "== STAGE4 STOP: record list refused"; exit 5; }
cat "$S4/log/list_${SLURM_JOB_ID:-x}.json"
# ---- 3. train (child in the background so a TERM from il.slurm stops it; the fit state is saved every epoch)
TPID=""
on_term() { echo "== STAGE4 TERM $(date): stopping the fit (resumes from its state)"; [ -n "$TPID" ] && kill -TERM "$TPID" 2>/dev/null && wait "$TPID"; exit 143; }
trap on_term TERM INT
$PY -B $C/il_train.py train &
TPID=$!
wait $TPID; rc=$?
TPID=""
echo "== STAGE4 il_train rc $rc $(date)"
[ $rc = 0 ] || exit $rc
[ -f "$S4/DONE.json" ] || { echo "== STAGE4 STOP: il_train rc 0 but no DONE.json"; exit 6; }
cat "$S4/DONE.json"
exit 0
