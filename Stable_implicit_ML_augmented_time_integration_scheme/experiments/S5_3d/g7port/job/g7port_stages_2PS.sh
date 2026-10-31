#!/bin/bash
# g7port_stages_2PS.sh -- JOB 2PS, the Picard in-loop RETRAINING WITHOUT THE SLAB (Sanaa 30 Oct, final decision: the slab
# with pressure, family SLABp, is removed from the 3-D lane; ruling (i), minimal: the existing out-of-loop nets and the
# existing in-loop data are KEPT, the slab is excluded only from the in-loop training and validation).  Sourced by
# g7port_job2PS_picard_noslab.slurm (the sha gates and PY, OUT, POOL, D are set there).  No python heredocs (L017).
# Nothing is generated: the in-loop records of Job 2P (data_loop_picard ok mark of job2P, draw qquota) are re-gated and
# reused as they are; the out-of-loop Picard net (trained with the slab records, kept by ruling (i)) is verified, never
# retrained.
#   EXCLUDE_FAMILIES   SLABp (default) | none | F1,F2 -- passed to every train / validate call as --exclude-families and
#                      written into every status mark and the run stamp; model / report / mark names carry its tag
#                      (noslab for SLABp)
#   entry       status/data_oof, train_oof_picard ok marks; status/data_loop_picard.ok.json written by job2P with loop
#               draw qquota (else STOP: this job never makes loop data); the '_loop' chains begun under qquota
#   guard       refuses while squeue holds g7port_job2_train / g7port_job2p_picard (OOF Picard writers),
#               g7port_job2P_picard_loop (the slab-trained in-loop job this one REPLACES: cancel it first; a job in state
#               COMPLETING counts as gone) or another g7port_job2PS_picard_noslab; then its own lock directory
#               status/picard_<tag>_writer.lock (same protocol as Job 2P's lock; Job 2P's lock is never touched)
#   data_oof    Job 1's base records re-checked (read only); reports *_job2PS
#   oof model   models/n2_v3_3d_picard: manifest complete / picard / out of loop, weights bytes = manifest sha = the pinned
#               PICARD_OOF_WEIGHTS_SHA256 (the slurm's default = Job 2P's pin 58901b3c...) = status/picard_oof_weights.job2PS.sha256
#   data_loop   re-gate only: data check of train_loop and val_loop (--loop-draw qquota), reports *_job2PS
#   train       N2loop n2_v3_3d_picard_loop1_<tag> (warm from the out-of-loop net, lr*/3, E*/2, gate vs the parent's
#               epoch-0 val on the SAME filtered val set, fresh fallback, selection; resumes per epoch) on train +
#               train_loop, validated on val + val_loop, both without the excluded families; model check asserts the filter
#   val         the new net on val,val_loop (also train,train_loop) and the out-of-loop net on val,val_loop (the same
#               filtered population, the comparator), each re-gated when its stage passed; per (split, family, q band)
#               rows in every report
# A failed gate STOPS (exit 5); a guard refusal exits 6.  Every file 2PS writes is <tag>- and job2PS-named.
set -u
V=picard
JOBTAG=job2PS
DRY=${DRYRUN:-}
RULE=g7
PER_RUN=18
LOOP_DRAW=qquota
SQUEUE=${SQUEUE:-squeue}
EXCLUDE_FAMILIES=${EXCLUDE_FAMILIES:-SLABp}
case "$EXCLUDE_FAMILIES" in none) FAMTAG=allfam;; SLABp) FAMTAG=noslab;; *[!A-Za-z,]*|'') echo "== EXCLUDE_FAMILIES $EXCLUDE_FAMILIES: none or family names (KH TGV SLABp HOT, comma-separated)"; exit 2;; *) FAMTAG=ex_$(echo "$EXCLUDE_FAMILIES" | tr ',' '_');; esac
FF="--exclude-families $EXCLUDE_FAMILIES"
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
ROOT=$POOL/records
MODELS=$POOL/models
STAT=$OUT/status
OOF=$MODELS/n2_v3_3d_picard
NAME=n2_v3_3d_picard_loop1_$FAMTAG
LOOPM=$MODELS/$NAME
LOCK=$STAT/picard_${FAMTAG}_writer.lock
PIN=$STAT/picard_oof_weights.$JOBTAG.sha256
ST_TRAIN=train_loop_picard_$FAMTAG
ST_VAL=val_loop_picard_$FAMTAG
ME=${SLURM_JOB_ID:-none}
mkdir -p "$OUT/json" "$OUT/log"
[ -n "$DRY" ] || mkdir -p "$STAT"
okmark() { [ -n "$DRY" ] && return 0; local t="$STAT/.$1.ok.json.tmp.$ME"; echo "{\"stage\": \"$1\", \"job\": \"$JOBTAG\", \"exclude_families\": \"$EXCLUDE_FAMILIES\", \"loop_draw\": \"$LOOP_DRAW\", \"time\": \"$(date)\", \"slurm\": \"$ME\"}" > "$t" && mv -f "$t" "$STAT/$1.ok.json"; }
stop() { echo "== STOP: gate of stage $1 failed ($2)  $(date)"; [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"job\": \"$JOBTAG\", \"exclude_families\": \"$EXCLUDE_FAMILIES\", \"why\": \"$2\", \"time\": \"$(date)\"}" > "$STAT/$1.failed_$JOBTAG.json"; exit 5; }
refuse() { echo "== REFUSED (guard): $1  $(date)"; exit 6; }
haveok() { [ -f "$STAT/$1.ok.json" ]; }
myok() { haveok "$1" && grep -q "\"job\": \"$JOBTAG\"" "$STAT/$1.ok.json" && grep -q "\"exclude_families\": \"$EXCLUDE_FAMILIES\"" "$STAT/$1.ok.json"; }
gate_data() {   # $1 = stage, $2.. = splits (Picard); the draw flag on the '_loop' splits only; read only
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
  if myok "$st"; then
    if run $PY -B -m ml3d.g7.validate --regate --model "$m" --splits "$sp" --also "$al" $FF --out "$OUT/json/$nm.json"; then
      echo "== $st: $nm.json re-gated (passed before), not redone"; return 0
    fi
    echo "== $st: $nm.json does not re-gate: validation rerun"
  fi
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$m" --splits "$sp" --also "$al" $FF --out "$OUT/json/$nm.json" || stop "$st" "a-priori gate ($nm)"
}

echo "== $JOBTAG  variant $V  exclude families $EXCLUDE_FAMILIES (tag $FAMTAG)  model $LOOPM  root $ROOT  models $MODELS"

# ------------------------------------------------------------------------------------------------ entry gates (dry too)
haveok data_oof || { echo "== STOP: JOB 1 (data_oof) has not passed its gate ($STAT/data_oof.ok.json missing)"; exit 5; }
haveok train_oof_picard || { echo "== STOP: the out-of-loop Picard net is not finished ($STAT/train_oof_picard.ok.json missing)"; exit 5; }
haveok data_loop_picard && grep -q '"job": "job2P"' "$STAT/data_loop_picard.ok.json" && grep -q "\"loop_draw\": \"$LOOP_DRAW\"" "$STAT/data_loop_picard.ok.json" || {
  echo "== STOP: $STAT/data_loop_picard.ok.json (job2P, loop draw $LOOP_DRAW) missing: Job 2PS reuses Job 2P's in-loop records and never makes any"; exit 5; }
echo "== in-loop records: $(cat "$STAT/data_loop_picard.ok.json")"
for sp in train val; do                             # data.chain_path: <set>/<base split>/_chain.json (the _loop splits
  ch=$ROOT/n2_v3_3d_picard_loop1/$sp/_chain.json      # live under train/ and val/ of n2_v3_3d_picard_loop1)
  [ -f "$ch" ] || { echo "== STOP: $ch missing (no in-loop ${sp}_loop records)"; exit 5; }
  td=$($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('train_draw', 'thirds'))" "$ch") || { echo "== STOP: $ch unreadable"; exit 5; }
  [ "$td" = "$LOOP_DRAW" ] || { echo "== STOP: $ch was begun under train draw '$td', not '$LOOP_DRAW'"; exit 5; }
  echo "== loop chain ${sp}_loop: train draw $td"
done
if ! myok $ST_TRAIN; then                            # a model of ours without our train mark: resumable only if it is ours
  for m in "$LOOPM"; do
    if [ -f "$m/manifest.json" ]; then
      $PY -c "import json,sys; s=json.load(open(sys.argv[1])).get('selection') or {}; sys.exit(0 if s.get('selected_weights_sha256') else 1)" "$m/manifest.json" \
        || { echo "== STOP: $m exists without a stage selection (not this job's): move it aside"; exit 5; }
    fi
  done
fi

# ------------------------------------------------------------------------------------------------ concurrency guard
guard_fail() { if [ -n "$DRY" ] && [ -z "${P2_GUARD_STRICT:-}" ]; then echo "== (dry) GUARD would refuse: $1"; else refuse "$1"; fi; }
sq_ok=""
for try in 1 2 3; do
  Q=$($SQUEUE -h -u "${USER:-$(id -un)}" -o '%i|%j|%T' 2>/dev/null) && { sq_ok=1; break; }
  [ "$try" = 3 ] || sleep "${P2_SQ_RETRY:-20}"
done
if [ -n "$sq_ok" ]; then
  for qline in $Q; do
    qid=${qline%%|*}; qrest=${qline#*|}; qname=${qrest%%|*}; qst=${qrest#*|}
    qst=$(printf '%s' "$qst" | tr -d '\015')         # a CR (laptop tests) never hides the state
    [ "$qid" = "$ME" ] && continue
    case "$qname" in
      g7port_job2_train|g7port_job2p_picard|g7port_job2PS_picard_noslab)
        guard_fail "job $qid ($qname, $qst) may write Picard outputs";;
      g7port_job2P_picard_loop)
        [ "$qst" = COMPLETING ] || guard_fail "job $qid ($qname, $qst) = the slab-trained in-loop job that 2PS replaces: cancel it first";;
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
  take() {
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
  sleep "${P2_LOCK_SETTLE:-2}"
  [ "$(cat "$LOCK/owner" 2>/dev/null)" = "$ME" ] || refuse "lock $LOCK lost to job $(cat "$LOCK/owner" 2>/dev/null)"
  echo "== guard: lock $LOCK held by job $ME ($(hostname), $(date))"
fi

# ------------------------------------------------------------------------------------------------ the run stamp (L017)
STAMP=$OUT/json/stamp_${JOBTAG}_${FAMTAG}_${ME}.json
GSHA=$(sed -n '/^#SHA-BEGIN/,/^#SHA-END/p' "$D/experiments/S5_3d/g7port/job/g7port_job2PS_picard_noslab.slurm" | sha256sum | cut -d' ' -f1)
if [ -z "$DRY" ]; then
  echo "{\"job\": \"$JOBTAG\", \"slurm\": \"$ME\", \"restarts\": \"${SLURM_RESTART_COUNT:-0}\", \"host\": \"$(hostname)\", \"time\": \"$(date)\", \"code_root\": \"$D\", \"deployed\": \"$(head -1 "$D/DEPLOY_COMMIT.txt" 2>/dev/null || echo none)\", \"exclude_families\": \"$EXCLUDE_FAMILIES\", \"family_filter_module\": \"ml3d/g7/famfilter.py\", \"famfilter_sha256\": \"$(sha256sum "$D/ml3d/g7/famfilter.py" | cut -d' ' -f1)\", \"sha_gate_block_sha256\": \"$GSHA\", \"model\": \"$LOOPM\", \"loop_records\": \"job2P data_loop_picard (reused, not regenerated)\", \"oof_net\": \"$OOF (kept, ruling (i))\"}" > "$STAMP"
  echo "== run stamp $STAMP"
else
  echo "== (dry) run stamp -> $STAMP (exclude_families $EXCLUDE_FAMILIES, sha gate block $GSHA)"
fi

# ------------------------------------------------------------------------------------------------ Job 1's records
gate_data data_oof train val

# ------------------------------------------------------------------------------------------------ the out-of-loop Picard net
echo "== $JOBTAG STAGE oof_picard_verify (kept, never retrained; ruling (i))  $(date)"
[ -f "$OOF/manifest.json" ] && [ -f "$OOF/weights.pkl" ] || { echo "== STOP: $OOF has no manifest.json / weights.pkl"; exit 5; }
WS=$(sha256sum "$OOF/weights.pkl" | cut -d' ' -f1)
MS=$($PY -c "import json,sys; m=json.load(open(sys.argv[1])); print(m.get('weights_sha256') or 'none')" "$OOF/manifest.json") || { echo "== STOP: $OOF/manifest.json unreadable"; exit 5; }
[ "$MS" = "$WS" ] || { echo "== STOP: $OOF/weights.pkl is $WS, its manifest says $MS"; exit 5; }
[ -n "${PICARD_OOF_WEIGHTS_SHA256:-}" ] || { echo "== STOP: PICARD_OOF_WEIGHTS_SHA256 unset (the slurm pins it)"; exit 5; }
[ "$WS" = "$PICARD_OOF_WEIGHTS_SHA256" ] || { echo "== STOP: $OOF/weights.pkl is $WS, not the pinned PICARD_OOF_WEIGHTS_SHA256 $PICARD_OOF_WEIGHTS_SHA256"; exit 5; }
if [ -f "$STAT/picard_oof_weights.job2P.sha256" ] && [ "$(cat "$STAT/picard_oof_weights.job2P.sha256")" != "$WS" ]; then
  echo "== STOP: $OOF/weights.pkl is $WS, Job 2P's loop data were made with $(cat "$STAT/picard_oof_weights.job2P.sha256")"; exit 5
fi
if [ -f "$PIN" ]; then
  [ "$(cat "$PIN")" = "$WS" ] || { echo "== STOP: $OOF/weights.pkl is $WS, pinned at the first start as $(cat "$PIN") ($PIN)"; exit 5; }
  echo "== oof Picard weights $WS = the pin $PIN"
elif [ -z "$DRY" ]; then
  echo "$WS" > "$PIN"; echo "== oof Picard weights $WS pinned in $PIN"
else
  echo "== (dry) oof Picard weights $WS (manifest and pin agree; would be pinned in $PIN)"
fi
run $PY -B -m ml3d.g7.train check "$OOF" --variant picard --loop 0 || stop train_oof_picard_verify_$FAMTAG "model check"

# ------------------------------------------------------------------------------------------------ the in-loop records (re-gate only)
echo "== $JOBTAG STAGE data_loop re-gate (records of job2P, kept)  $(date)"
gate_data data_loop_regate_$FAMTAG train_loop val_loop

# ------------------------------------------------------------------------------------------------ train
echo "== $JOBTAG STAGE $ST_TRAIN  $(date)"
if myok $ST_TRAIN; then
  echo "== $ST_TRAIN passed before ($JOBTAG): re-gated by the model check only"
else
  run $PY -B -m ml3d.g7.train N2loop $NAME --root "$ROOT" --models "$MODELS" --variant $V --arch dil2t \
      --train train --val val --loop --after "$OOF" --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0 $FF || stop $ST_TRAIN "train exited $?"
fi
run $PY -B -m ml3d.g7.train check "$LOOPM" --variant $V --loop 1 $FF || stop $ST_TRAIN "model check"
okmark $ST_TRAIN

# ------------------------------------------------------------------------------------------------ val
echo "== $JOBTAG STAGE $ST_VAL  $(date)"
val_one $ST_VAL "$LOOPM" val,val_loop train,train_loop ${ST_VAL}_$JOBTAG
val_one $ST_VAL "$OOF" val,val_loop "" val_loop_oofnet_picard_${FAMTAG}_$JOBTAG
okmark $ST_VAL
echo "== $JOBTAG: ALL STAGES PASSED  $(date)"
