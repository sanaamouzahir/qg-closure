#!/bin/bash
# IN-LOOP ROUND 1, stage 4 (owner H1): training, in two parts of ONE 60-epoch fit (Sanaa 12 Nov):
#   bash stage4.sh a   (= stage4a.sh): epochs 0..19, then the BEST-selection checkpoint of those 20 epochs ->
#                      $IL_DATA_ROOT/stage4a/model (+ model_zm), $IL_DATA_ROOT/stage4a/DONE.json LAST.  Gate: stage3/DONE.json
#   bash stage4.sh b   (= stage4b.sh): RESUMES the same fit state to 60 epochs (or patience) -> best checkpoint ->
#                      $IL_DATA_ROOT/stage4b/model (+ model_zm), stage4b/DONE.json LAST.  Gate: stage4a/DONE.json
# Same fit (same epochs = 60 in the resume cfg, so StepLR steps at 20 / 40 exactly as an uninterrupted 60-epoch run).
# Shared work folder $IL_DATA_ROOT/stage4: parent_ext (made once), _memmap/fit (reused by their json), state/ (the fit
# state, saved every epoch), log/.  Run by il.slurm on the job's L40S with il_env.sh sourced (IL_DATA_ROOT, S5_CODE_ROOT,
# DJ_PY, IL_NET_PARENT).  rc 0 = success; a stage whose DONE.json exists exits 0 at once.  Resumable from the top on
# requeue; a requeued 4a never runs past epoch 19.  TERM -> the fit is stopped, rc 143.
# Records: the stage-2 in-loop records + the 2,608 stored out-of-loop records (IL_RECORDS_OUT below), the latter under
# the round-1 filter (plain floor pre-test + member q_phi caps; the relative pre-test is NOT applied: no stored e_ref).
set -u
PH=${1:-}
case "$PH" in a) GATE=stage3; STOP_AFTER=19;; b) GATE=stage4a; STOP_AFTER=;; *) echo "== STAGE4 STOP: usage stage4.sh a|b"; exit 2;; esac
for v in IL_DATA_ROOT S5_CODE_ROOT DJ_PY IL_NET_PARENT; do
  [ -n "${!v:-}" ] || { echo "== STAGE4$PH STOP: $v not set (il_env.sh)"; exit 2; }
done
# ---- fixed inputs of round 1 (pool paths and pins; read-only)
IL_RECORDS_OUT=${IL_RECORDS_OUT:-/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_reduced/trainer_root}
IL_RECORDS_OUT_N=2608
IL_NET_PARENT_SHA256=8ddd6f8350131c2b5b473ec749ee9008a1daa98b1c96b34feccaa1bbd01aa805
IL_EPOCHS=60
export N2V2_SOLVER_WEIGHTS=${N2V2_SOLVER_WEIGHTS:-/orcd/pool/005/sanaamz/S5_3d/nn2_combined_diag_20261111/run_ab/a}
export N2V2_SOLVER_WEIGHTS_SHA256=KHr_64=d1ca77326735ad95f0d66c39f293b3104ac28812b4f5c469d62fca6f03bd2a43,TGVL_64=bad6b361820cdea8df482a3c8ef185d8aebcd8a41fb95e101a242867e9f38b1a
# (= the loss-E out-of-loop run's manifest loss_E.weights_sha256; weights_sha256_all 86d3d7d5...)
S4=$IL_DATA_ROOT/stage4
OUTD=$IL_DATA_ROOT/stage4$PH
C=$S5_CODE_ROOT/experiments/S5_3d/nn2_inloop1/code
PY=$DJ_PY
echo "== STAGE4$PH $(date) node $(hostname) job ${SLURM_JOB_ID:-none}"
[ -f "$IL_DATA_ROOT/$GATE/DONE.json" ] || { echo "== STAGE4$PH STOP: $IL_DATA_ROOT/$GATE/DONE.json absent"; exit 2; }
if [ -f "$OUTD/DONE.json" ]; then echo "== STAGE4$PH already done:"; cat "$OUTD/DONE.json"; exit 0; fi
[ -d "$IL_DATA_ROOT/stage2/records" ] || { echo "== STAGE4$PH STOP: no $IL_DATA_ROOT/stage2/records"; exit 2; }
[ -d "$IL_RECORDS_OUT" ] || { echo "== STAGE4$PH STOP: no $IL_RECORDS_OUT"; exit 2; }
n=$(find "$IL_RECORDS_OUT" -name 'r_*.npz' | wc -l)
[ "$n" = "$IL_RECORDS_OUT_N" ] || { echo "== STAGE4$PH STOP: $IL_RECORDS_OUT holds $n records, want $IL_RECORDS_OUT_N"; exit 2; }
sha=$(sha256sum "$IL_NET_PARENT/weights.pkl" | cut -d' ' -f1)
[ "$sha" = "$IL_NET_PARENT_SHA256" ] || { echo "== STAGE4$PH STOP: $IL_NET_PARENT weights sha $sha != $IL_NET_PARENT_SHA256"; exit 2; }
for c in KHr_64 TGVL_64; do
  [ -f "$N2V2_SOLVER_WEIGHTS/norm_check_$c.json" ] || { echo "== STAGE4$PH STOP: no solver weights for $c"; exit 2; }
done
export N2V2_LOSS=E N2V2_FIT_PATH=overlap
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION JAX_PLATFORMS
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print('== STAGE4 GPU:', d.device_kind)" \
  || { echo "== STAGE4$PH STOP: no GPU visible to JAX"; exit 3; }
mkdir -p "$S4/log" "$OUTD"
# ---- 1. the extended unmarked parent (once; a partial one from a kill is redone; never redone after the fit started)
EXT=$S4/parent_ext
if [ ! -f "$EXT/manifest.json" ] || [ ! -f "${EXT}_zm/manifest.json" ]; then
  [ -f "$S4/state/fit_state.pkl" ] && { echo "== STAGE4$PH STOP: fit state exists but parent_ext is incomplete"; exit 5; }
  rm -rf "$EXT" "${EXT}_zm"
  $PY -B $C/il_net.py "$IL_NET_PARENT" "$EXT" --expect-sha "$IL_NET_PARENT_SHA256" || { echo "== STAGE4$PH STOP: il_net.extend failed"; exit 5; }
fi
# ---- 2. inputs of il_train
export IL_WAIT_FOR=$IL_DATA_ROOT/$GATE/DONE.json IL_WAIT_S=0 IL_DONE=$OUTD/DONE.json
export IL_RECORDS_OUT IL_RECORDS_LOOP=$IL_DATA_ROOT/stage2/records IL_OOL_FILTER=${IL_OOL_FILTER:-round1}
export IL_PARENT=$EXT IL_PARENT_SHA256=$(sha256sum "$EXT/weights.pkl" | cut -d' ' -f1)
export IL_OUT=$S4 IL_NAME=fit IL_STATE_DIR=$S4/state IL_MODEL_DIR=$OUTD/model IL_EPOCHS
if [ -n "$STOP_AFTER" ]; then export IL_STOP_AFTER=$STOP_AFTER; else unset IL_STOP_AFTER; fi
echo "== STAGE4$PH parent (extended) $EXT sha $IL_PARENT_SHA256; out-of-loop $IL_RECORDS_OUT ($n); in-loop $IL_RECORDS_LOOP; epochs $IL_EPOCHS stop_after ${STOP_AFTER:-none}"
$PY -B $C/il_train.py list > "$S4/log/list_${PH}_${SLURM_JOB_ID:-x}.json" || { echo "== STAGE4$PH STOP: record list refused"; exit 5; }
cat "$S4/log/list_${PH}_${SLURM_JOB_ID:-x}.json"
# ---- 3. train (child in the background so a TERM from il.slurm stops it; the fit state is saved every epoch)
TPID=""
on_term() { echo "== STAGE4$PH TERM $(date): stopping the fit (resumes from its state)"; [ -n "$TPID" ] && kill -TERM "$TPID" 2>/dev/null && wait "$TPID"; exit 143; }
trap on_term TERM INT
$PY -B $C/il_train.py train &
TPID=$!
wait $TPID; rc=$?
TPID=""
echo "== STAGE4$PH il_train rc $rc $(date)"
[ $rc = 0 ] || exit $rc
[ -f "$OUTD/DONE.json" ] || { echo "== STAGE4$PH STOP: il_train rc 0 but no $OUTD/DONE.json"; exit 6; }
cat "$OUTD/DONE.json"
exit 0
