#!/bin/bash
# g7port_stages_2P.sh -- JOB 2P, the Picard in-loop job (spec experiments/S5_3d/spec/NN2_3d_inloop_highq_draw_spec.md v2/v3,
# Sanaa 29 Oct), sourced by g7port_job2P_picard_loop.slurm (the sha gates and PY, OUT, POOL, D are set there).  Picard
# ONLY; the finished out-of-loop Picard net is NEVER retrained here.  No python heredocs (L017): every payload is a module
# of ml3d/g7 with its CLI, exactly Job 2's Picard command lines (g7port_stages.sh) plus the in-loop draw flag
# --loop-draw qquota (LOG.md section 36) on the '_loop' generate and check commands.
#   entry       status/data_oof.ok.json and status/train_oof_picard.ok.json must exist (also in a dry run)
#   guard       refuses if another job may write Picard outputs: squeue names g7port_job2_train (Job 2, both variants),
#               g7port_job2p_picard (the section-36 draft), another g7port_job2P_picard_loop; then the lock directory
#               status/picard_writer.lock (atomic rename of a dir holding the owner = SLURM job id; re-verified after 2 s; a requeue of the owner re-enters; an owner
#               no longer in squeue is moved aside, never deleted).  Job 2N (any other name, e.g. g7port_job2N_newton) is allowed: it writes
#               no Picard name.  Old-draw leftovers refused: a *_loop_picard ok mark not written by job2P, or a
#               records/n2_v3_3d_picard_loop1/<split>/_chain.json begun under another draw (data.py refuses it too).
#   data_oof    Job 1's base records re-checked (read only), as in Job 2; reports named *_job2P
#   oof model   models/n2_v3_3d_picard: train check (complete, picard, out of loop, manifest weights_sha256 = bytes) and
#               the weights sha pinned: PICARD_OOF_WEIGHTS_SHA256 when given, and status/picard_oof_weights.job2P.sha256
#               (written at the first real start, compared at every restart)
#   val_oof_picard     ok mark -> validate --regate (not redone); else Job 2's command
#   data_loop_picard   ok mark (job2P) -> data check re-gate only; else generate per case (a drawn run is skipped) with
#                      the out-of-loop Picard net in the loop and --loop-draw qquota, data check, data report (per
#                      (split, family, rung) drawn counts per q band; a failed report STOPS the stage)
#   train_loop_picard  ok mark (job2P) -> train check only; else Job 2's N2loop (warm from the out-of-loop net, lr*/3,
#                      E*/2, gate, fresh fallback, selection; resumes its per-epoch fit state) + train check
#   val_loop_picard    each of Job 2's two validations: ok mark -> --regate; else run
# A failed gate STOPS the job (exit 5); a guard refusal exits 6.  Every file 2P writes is Picard- or job2P-named.
set -u
V=picard
JOBTAG=job2P
DRY=${DRYRUN:-}
RULE=g7
PER_RUN=18
LOOP_DRAW=qquota
SQUEUE=${SQUEUE:-squeue}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
ROOT=$POOL/records
MODELS=$POOL/models
STAT=$OUT/status
OOF=$MODELS/n2_v3_3d_picard
LOOPM=$MODELS/n2_v3_3d_picard_loop1
LOCK=$STAT/picard_writer.lock
PIN=$STAT/picard_oof_weights.$JOBTAG.sha256
ME=${SLURM_JOB_ID:-none}
mkdir -p "$OUT/json" "$OUT/log"
[ -n "$DRY" ] || mkdir -p "$STAT" "$ROOT" "$MODELS"
okmark() { [ -n "$DRY" ] && return 0; local t="$STAT/.$1.ok.json.tmp.$ME"; echo "{\"stage\": \"$1\", \"job\": \"$JOBTAG\", \"loop_draw\": \"$LOOP_DRAW\", \"time\": \"$(date)\", \"slurm\": \"$ME\"}" > "$t" && mv -f "$t" "$STAT/$1.ok.json"; }
stop() { echo "== STOP: gate of stage $1 failed ($2)  $(date)"; [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"job\": \"$JOBTAG\", \"why\": \"$2\", \"time\": \"$(date)\"}" > "$STAT/$1.failed_$JOBTAG.json"; exit 5; }
refuse() { echo "== REFUSED (guard): $1  $(date)"; exit 6; }
haveok() { [ -f "$STAT/$1.ok.json" ]; }
myok() { haveok "$1" && grep -q "\"job\": \"$JOBTAG\"" "$STAT/$1.ok.json"; }
gate_data() {   # $1 = stage, $2.. = splits (Picard); the flag on the '_loop' splits only
  local st=$1; shift
  for sp in "$@"; do
    local ld=""; case "$sp" in *_loop) ld="--loop-draw $LOOP_DRAW";; esac
    local nm="check_${sp}_${V}_${JOBTAG}"
    [ -n "$DRY" ] && { echo "== (dry) data check $sp ($V) $ld -> $OUT/json/$nm.json"; continue; }
    run $PY -B -m ml3d.g7.data check --split "$sp" --root "$ROOT" --variant "$V" --data-rule $RULE $ld --report "$OUT/json/$nm.json" > "$OUT/log/$nm.txt" 2>&1 || stop "$st" "data check $sp $V (see $OUT/log/$nm.txt)"
  done
}
val_one() {     # $1 = stage, $2 = model, $3 = splits, $4 = also, $5 = report name: re-gated when the stage passed, else run
  local st=$1 m=$2 sp=$3 al=$4 nm=$5
  if haveok "$st"; then
    if [ -n "$DRY" ]; then echo "== (dry) $st passed before: would re-gate $nm.json (validate --regate), rerun if that fails"; return 0; fi
    if run $PY -B -m ml3d.g7.validate --regate --model "$m" --splits "$sp" --also "$al" --out "$OUT/json/$nm.json"; then
      echo "== $st: $nm.json re-gated (passed before), not redone"; return 0
    fi
    echo "== $st: $nm.json does not re-gate: validation rerun"
  fi
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$m" --splits "$sp" --also "$al" --out "$OUT/json/$nm.json" || stop "$st" "a-priori gate ($nm)"
}

TRAIN_CASES=$($PY -B -m ml3d.g7.data labels --split train --root "$ROOT") && [ -n "$TRAIN_CASES" ] || { echo "== STOP: no train cases (data labels failed or empty)"; exit 5; }
VAL_CASES=$($PY -B -m ml3d.g7.data labels --split val --root "$ROOT") && [ -n "$VAL_CASES" ] || { echo "== STOP: no val cases (data labels failed or empty)"; exit 5; }
echo "== $JOBTAG  variant $V  rule $RULE  loop draw $LOOP_DRAW  train cases: $TRAIN_CASES  val cases: $VAL_CASES  root $ROOT  models $MODELS"

# ------------------------------------------------------------------------------------------------ entry gates (dry too)
haveok data_oof || { echo "== STOP: JOB 1 (data_oof) has not passed its gate ($STAT/data_oof.ok.json missing)"; exit 5; }
haveok train_oof_picard || { echo "== STOP: the out-of-loop Picard net is not finished ($STAT/train_oof_picard.ok.json missing); Job 2P never trains it"; exit 5; }
for s in data_loop_picard train_loop_picard val_loop_picard; do      # a mark of Job 2 (old draw) is not ours: refuse
  if haveok $s && ! myok $s; then echo "== STOP: $STAT/$s.ok.json was not written by $JOBTAG (old draw?): move it aside"; exit 5; fi
done
if ! myok data_loop_picard; then                     # in-loop models before our own loop data: an old-draw leftover
  for m in "$LOOPM" "${LOOPM}_warm" "${LOOPM}_fresh"; do
    [ -e "$m" ] && { echo "== STOP: $m exists but data_loop_picard has no $JOBTAG mark (old-draw model?): move it aside"; exit 5; }
  done
fi
for sp in train_loop val_loop; do
  ch=$ROOT/n2_v3_3d_picard_loop1/$sp/_chain.json
  [ -f "$ch" ] || continue
  td=$($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('train_draw', 'thirds'))" "$ch") || { echo "== STOP: $ch unreadable"; exit 5; }
  [ "$td" = "$LOOP_DRAW" ] || { echo "== STOP: $ch was begun under train draw '$td', not '$LOOP_DRAW': move the split aside"; exit 5; }
  echo "== loop chain $sp: train draw $td (resumes)"
done

# ------------------------------------------------------------------------------------------------ concurrency guard
guard_fail() { if [ -n "$DRY" ] && [ -z "${P2_GUARD_STRICT:-}" ]; then echo "== (dry) GUARD would refuse: $1"; else refuse "$1"; fi; }
sq_ok=""
for try in 1 2 3; do                                 # a transient slurmctld hiccup is retried (3 x P2_SQ_RETRY s)
  Q=$($SQUEUE -h -u "${USER:-$(id -un)}" -o '%i|%j|%T' 2>/dev/null) && { sq_ok=1; break; }
  [ "$try" = 3 ] || sleep "${P2_SQ_RETRY:-20}"
done
if [ -n "$sq_ok" ]; then
  for qline in $Q; do                                # '%i|%j|%T': no blanks inside a line
    qid=${qline%%|*}; qrest=${qline#*|}; qname=${qrest%%|*}; qst=${qrest#*|}
    [ "$qid" = "$ME" ] && continue
    case "$qname" in
      g7port_job2_train|g7port_job2p_picard|g7port_job2P_picard_loop)
        guard_fail "job $qid ($qname, $qst) may write Picard outputs";;
    esac
  done
  echo "== guard: squeue checked for other Picard writers"
else
  guard_fail "squeue ($SQUEUE) failed: cannot prove that no other job writes Picard outputs"
  Q=""
fi
alive() { printf '%s\n' "$Q" | cut -d'|' -f1 | grep -qx "$1"; }
if [ -n "$DRY" ]; then
  if [ -d "$LOCK" ]; then
    lo=$(cat "$LOCK/owner" 2>/dev/null || echo unknown)
    if [ "$lo" = "$ME" ]; then echo "== (dry) lock held by this job"; elif alive "$lo"; then guard_fail "lock $LOCK held by live job $lo"; else echo "== (dry) lock $LOCK of job $lo (not in squeue): would be moved aside"; fi
  else
    echo "== (dry) lock $LOCK free: would be taken"
  fi
else
  [ "$ME" != none ] || refuse "not a Slurm job (SLURM_JOB_ID unset): the lock needs a job id"
  take() {                                           # the owner file exists the moment $LOCK does (rename of a full dir)
    local t="$LOCK.new.$ME.$$"
    mkdir "$t" && echo "$ME" > "$t/owner" && mv -T "$t" "$LOCK" 2>/dev/null && return 0
    rm -f "$t/owner"; rmdir "$t" 2>/dev/null; return 1
  }
  if take; then
    echo "== guard: lock $LOCK taken"
  else
    lo=$(cat "$LOCK/owner" 2>/dev/null); [ -n "$lo" ] || lo=unknown
    if [ "$lo" = "$ME" ]; then
      echo "== guard: lock $LOCK already ours (requeue of job $ME)"
    elif [ "$lo" = unknown ]; then
      refuse "lock $LOCK has no readable owner: inspect it by hand"
    elif alive "$lo"; then
      refuse "lock $LOCK held by live job $lo"
    else
      mv "$LOCK" "$LOCK.stale.$lo.$ME" 2>/dev/null || refuse "lock $LOCK of dead job $lo: another job moved it first"
      take || refuse "lock $LOCK taken by another job after the stale lock of $lo was moved aside"
      echo "== guard: stale lock of job $lo moved aside to $LOCK.stale.$lo.$ME"
    fi
  fi
  sleep "${P2_LOCK_SETTLE:-2}"                       # a concurrent takeover would have replaced the owner by now
  [ "$(cat "$LOCK/owner" 2>/dev/null)" = "$ME" ] || refuse "lock $LOCK lost to job $(cat "$LOCK/owner" 2>/dev/null)"
  echo "== guard: lock $LOCK held by job $ME ($(hostname), $(date))"
fi

# ------------------------------------------------------------------------------------------------ Job 1's records
gate_data data_oof train val

# ------------------------------------------------------------------------------------------------ the out-of-loop Picard net
echo "== $JOBTAG STAGE oof_picard_verify (never retrained)  $(date)"
[ -f "$OOF/manifest.json" ] && [ -f "$OOF/weights.pkl" ] || { echo "== STOP: $OOF has no manifest.json / weights.pkl"; exit 5; }
WS=$(sha256sum "$OOF/weights.pkl" | cut -d' ' -f1)
MS=$($PY -c "import json,sys; m=json.load(open(sys.argv[1])); print(m.get('weights_sha256') or 'none')" "$OOF/manifest.json") || { echo "== STOP: $OOF/manifest.json unreadable"; exit 5; }
[ "$MS" = "$WS" ] || { echo "== STOP: $OOF/weights.pkl is $WS, its manifest says $MS"; exit 5; }
if [ -n "${PICARD_OOF_WEIGHTS_SHA256:-}" ] && [ "$WS" != "$PICARD_OOF_WEIGHTS_SHA256" ]; then
  echo "== STOP: $OOF/weights.pkl is $WS, not the given PICARD_OOF_WEIGHTS_SHA256 $PICARD_OOF_WEIGHTS_SHA256"; exit 5
fi
if [ -f "$PIN" ]; then
  [ "$(cat "$PIN")" = "$WS" ] || { echo "== STOP: $OOF/weights.pkl is $WS, pinned at the first start as $(cat "$PIN") ($PIN)"; exit 5; }
  echo "== oof Picard weights $WS = the pin $PIN"
elif [ -z "$DRY" ]; then
  echo "$WS" > "$PIN"; echo "== oof Picard weights $WS pinned in $PIN"
else
  echo "== (dry) oof Picard weights $WS (manifest agrees; would be pinned in $PIN)"
fi
run $PY -B -m ml3d.g7.train check "$OOF" --variant picard --loop 0 || stop train_oof_picard "model check"

# ------------------------------------------------------------------------------------------------ val_oof_picard
echo "== $JOBTAG STAGE val_oof_picard  $(date)"
val_one val_oof_picard "$OOF" val train val_oof_picard
okmark val_oof_picard

# ------------------------------------------------------------------------------------------------ data_loop_picard
echo "== $JOBTAG STAGE data_loop_picard (net in the loop: $OOF; draw $LOOP_DRAW)  $(date)"
if myok data_loop_picard; then
  echo "== data_loop_picard passed before ($JOBTAG): re-gated by the data check only"
  gate_data data_loop_picard train_loop val_loop
else
  for sp in train_loop val_loop; do
    [ "$sp" = train_loop ] && CS=$TRAIN_CASES || CS=$VAL_CASES
    for c in $CS; do
      run $PY -B -m ml3d.g7.data generate --split $sp --case $c --root "$ROOT" --variant $V --data-rule $RULE --net "$OOF" --loop-draw $LOOP_DRAW || stop data_loop_picard "generate $sp $c exited $?"
    done
  done
  gate_data data_loop_picard train_loop val_loop
  for sp in train_loop val_loop; do                  # per (split, family, rung) drawn counts per q band (spec section 2)
    nm="report_${sp}_${V}_${JOBTAG}"
    [ -n "$DRY" ] && { echo "== (dry) report $sp ($V) -> $OUT/json/$nm.json"; continue; }
    run $PY -B -m ml3d.g7.data report --split $sp --root "$ROOT" --variant $V --out "$OUT/json/$nm.json" > "$OUT/log/$nm.txt" 2>&1 || stop data_loop_picard "report $sp (see $OUT/log/$nm.txt)"
  done
  okmark data_loop_picard
fi

# ------------------------------------------------------------------------------------------------ train_loop_picard
echo "== $JOBTAG STAGE train_loop_picard  $(date)"
if myok train_loop_picard; then
  echo "== train_loop_picard passed before ($JOBTAG): re-gated by the model check only"
else
  run $PY -B -m ml3d.g7.train N2loop n2_v3_3d_picard_loop1 --root "$ROOT" --models "$MODELS" --variant $V --arch dil2t \
      --train train --val val --loop --after "$OOF" --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0 || stop train_loop_picard "train exited $?"
fi
run $PY -B -m ml3d.g7.train check "$LOOPM" --variant $V --loop 1 || stop train_loop_picard "model check"
okmark train_loop_picard

# ------------------------------------------------------------------------------------------------ val_loop_picard
echo "== $JOBTAG STAGE val_loop_picard  $(date)"
val_one val_loop_picard "$LOOPM" val,val_loop train,train_loop val_loop_picard
val_one val_loop_picard "$OOF" val_loop "" val_loop_oofnet_picard
okmark val_loop_picard
echo "== $JOBTAG: ALL STAGES PASSED  $(date)"
