#!/bin/bash
# g7port_stages_2N.sh -- JOB 2N (spec experiments/S5_3d/spec/NN2_3d_inloop_highq_draw_spec.md v2 + v3, Sanaa 29 Oct): the
# NEWTON variant only, sourced by g7port_job2N_newton_loop.slurm (JOB=2N; the sha gates, the Job 2 guard and the paths PY,
# OUT, POOL, D are set there).  Replaces the Newton half of Job 2 (g7port_stages.sh JOB=2, 27206406) after its stop.
# Every payload command is Job 2's Newton command, character for character, except: the '_loop' generate and data check
# carry the in-loop draw flag (LOOP_DRAW, LOG.md section 36); the re-check of Job 1's base records writes its reports
# under job-tagged names; the '_loop' run report (per split, family, rung: q-band counts) is new.  No python heredocs (L017).
#   train_oof_newton   RESUMES n2_v3_3d_newton from <MODELS>/n2_v3_3d_newton/state/fit_state.pkl (train.py fit: the state's
#                      cfg = epochs, lr, wd, batch, patience, seed, param shapes, sha256 of the loaded train + val arrays;
#                      no file sha in it) -- the exact Job 2 command; a complete model: train.py does nothing
#   val_oof_newton     a-priori table on val (+ train) of the out-of-loop Newton net
#   data_loop_newton   train_loop / val_loop with the out-of-loop Newton net in the loop, draw --loop-draw $LOOP_DRAW
#   train_loop_newton  N2loop: warm stage from the out-of-loop Newton net (lr* / 3, E* / 2), gate (warm best val >= the
#                      parent's epoch-0 val -> fresh-init fallback, full recipe), selection -> n2_v3_3d_newton_loop1
#   val_loop_newton    the loop net on val, val_loop (+ train, train_loop); the out-of-loop net on val_loop
# Restart rule: a stage whose ok mark exists is RE-GATED (train: `train check`; val: `validate --regate`; data: `data check`)
# and not redone; when a train / val re-gate fails, the stage runs again (every payload resumes or skips its finished
# parts); a failed data re-gate (data check of the loop records) STOPS the job (exit 5): records are never redrawn here.
# A failed gate STOPS the job (exit 5).  Written files (OUT = run_v4, POOL = v4): status/*_newton.{ok,failed}.json,
# status/data_oof_recheck_job2N.failed.json, json|log/check_{train,val}_picard_job2N.*, json|log/check_*_loop_newton.*,
# json/val_oof_newton.*, json/val_loop{,_oofnet}_newton.*, json|log/report_*_loop_newton*, models n2_v3_3d_newton,
# n2_v3_3d_newton_loop1{,_warm,_fresh}, records n2_v3_3d_newton_loop1/ (its own '_loop' generator chains).  READ only:
# status/data_oof.ok.json, records n2_v3_3d_base/ (and its chains).  Nothing named *picard* is written except the two
# job-tagged base-check reports (Job 2's base re-check runs with --variant picard; the base records are variant-free).
set -u
: "${JOB:?JOB must be 2N}"
[ "$JOB" = 2N ] || { echo "== JOB $JOB: this stage script is JOB 2N only"; exit 2; }
DRY=${DRYRUN:-}
RULE=g7
PER_RUN=18
V=newton
LOOP_DRAW=qquota                                    # the in-loop draw flag of LOG.md section 36 (data.py; v3: q_band)
JOBTAG=job2N
# every payload runs in the background and the shell waits, so the USR1 that SLURM sends 15 min before the time limit
# (#SBATCH --signal=B:USR1@900) is handled at once: the job requeues itself and the next allocation resumes the stage
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue ${SLURM_JOB_ID}; exit 0' USR1
ROOT=$POOL/records
MODELS=$POOL/models
STAT=$OUT/status
mkdir -p "$OUT/json" "$OUT/log"                     # small folders, also in a dry run (the redirects need them)
[ -n "$DRY" ] || mkdir -p "$STAT" "$ROOT" "$MODELS"
TRAIN_CASES=$($PY -B -m ml3d.g7.data labels --split train --root "$ROOT")
VAL_CASES=$($PY -B -m ml3d.g7.data labels --split val --root "$ROOT")
echo "== job $JOB  variant $V  rule $RULE  loop draw $LOOP_DRAW  train cases: $TRAIN_CASES  val cases: $VAL_CASES  root $ROOT  models $MODELS"
okmark() { [ -n "$DRY" ] && return 0; echo "{\"stage\": \"$1\", \"job\": \"$JOB\", \"time\": \"$(date)\", \"slurm\": \"${SLURM_JOB_ID:-none}\"}" > "$STAT/$1.ok.json"; }
stop() { echo "== STOP: gate of stage $1 failed ($2)  $(date)"; [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"job\": \"$JOB\", \"why\": \"$2\", \"time\": \"$(date)\"}" > "$STAT/$1.failed.json"; exit 5; }
haveok() { [ -z "$DRY" ] && [ -f "$STAT/$1.ok.json" ]; }   # a dry run never skips: it prints every command
oof() { echo "$MODELS/n2_v3_3d_$1"; }
loopm() { echo "$MODELS/n2_v3_3d_$1_loop1"; }
gate_data() {   # $1 = stage, $2 = variant, $3 = report tag ('' = Job 2's names), $4.. = splits
  local st=$1 v=$2 tg=$3; shift 3
  for sp in "$@"; do
    local ld=""; case "$sp" in *_loop) ld="--loop-draw $LOOP_DRAW";; esac
    local nm="check_${sp}_${v}${tg}"
    [ -n "$DRY" ] && { echo "== (dry) data check $sp ($v) $ld -> $OUT/json/$nm.json"; continue; }
    run $PY -B -m ml3d.g7.data check --split "$sp" --root "$ROOT" --variant "$v" --data-rule $RULE $ld --report "$OUT/json/$nm.json" > "$OUT/log/$nm.txt" 2>&1 || stop "$st" "data check $sp $v (see $OUT/log/$nm.txt)"
  done
}
regate_val() {  # $1 = model, $2 = splits, $3 = also, $4 = report: exit 0 iff the report is a passed validation of the model
  $PY -B -m ml3d.g7.validate --regate --model "$1" --splits "$2" --also "$3" --out "$4"
}

# ------------------------------------------------------------------------------------------------- gates (Job 1 data)
[ -n "$DRY" ] || [ -f "$STAT/data_oof.ok.json" ] || { echo "== STOP: JOB 1 (data_oof) has not passed its gate"; exit 5; }
# Job 1's records re-checked before anything trains on them (Job 2's check, read only; job-tagged report and stop mark,
# so Job 2P's concurrent re-check never shares a written file).  train_oof_picard is NOT required by this job.
gate_data data_oof_recheck_$JOBTAG picard _$JOBTAG train val

# ------------------------------------------------------------------------------------------------- train_oof_newton
echo "== JOB $JOB STAGE train_oof_$V  $(date)"
if haveok train_oof_$V && $PY -B -m ml3d.g7.train check "$(oof $V)" --variant $V --loop 0; then
  echo "== train_oof_$V: ok mark + model check passed: re-gated, not redone"
else
  run $PY -B -m ml3d.g7.train N2 n2_v3_3d_$V --root "$ROOT" --models "$MODELS" --variant $V --arch dil2t \
      --train train --val val --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0 || stop train_oof_$V "train exited $?"
  run $PY -B -m ml3d.g7.train check "$(oof $V)" --variant $V --loop 0 || stop train_oof_$V "model check"
  okmark train_oof_$V
fi

# ------------------------------------------------------------------------------------------------- val_oof_newton
echo "== JOB $JOB STAGE val_oof_$V  $(date)"
if haveok val_oof_$V && regate_val "$(oof $V)" val train "$OUT/json/val_oof_$V.json"; then
  echo "== val_oof_$V: ok mark + report re-gated, not redone"
else
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$(oof $V)" --splits val --also train --out "$OUT/json/val_oof_$V.json" || stop val_oof_$V "a-priori gate"
  okmark val_oof_$V
fi

# ------------------------------------------------------------------------------------------------- data_loop_newton
echo "== JOB $JOB STAGE data_loop_$V (net in the loop: $(oof $V); draw $LOOP_DRAW)  $(date)"
if haveok data_loop_$V; then
  echo "== data_loop_$V: ok mark: no generate; the data check re-gates the loop records"
  gate_data data_loop_$V $V "" train_loop val_loop
else
  for sp in train_loop val_loop; do
    [ "$sp" = train_loop ] && CS=$TRAIN_CASES || CS=$VAL_CASES
    for c in $CS; do
      run $PY -B -m ml3d.g7.data generate --split $sp --case $c --root "$ROOT" --variant $V --data-rule $RULE --net "$(oof $V)" --loop-draw $LOOP_DRAW || stop data_loop_$V "generate $sp $c exited $?"
    done
  done
  gate_data data_loop_$V $V "" train_loop val_loop
  for sp in train_loop val_loop; do                  # the run report: per (split, family, rung) the q-band counts
    nm="report_${sp}_${V}"
    [ -n "$DRY" ] && { echo "== (dry) report $sp ($V) -> $OUT/json/$nm.json"; continue; }
    run $PY -B -m ml3d.g7.data report --split $sp --root "$ROOT" --variant $V --out "$OUT/json/$nm.json" > "$OUT/log/$nm.txt" 2>&1 || stop data_loop_$V "report $sp (meta vs candidates band counts; see $OUT/log/$nm.txt)"
  done
  okmark data_loop_$V
fi

# ------------------------------------------------------------------------------------------------- train_loop_newton
echo "== JOB $JOB STAGE train_loop_$V  $(date)"
if haveok train_loop_$V && $PY -B -m ml3d.g7.train check "$(loopm $V)" --variant $V --loop 1; then
  echo "== train_loop_$V: ok mark + model check passed: re-gated, not redone"
else
  run $PY -B -m ml3d.g7.train N2loop n2_v3_3d_${V}_loop1 --root "$ROOT" --models "$MODELS" --variant $V --arch dil2t \
      --train train --val val --loop --after "$(oof $V)" --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0 || stop train_loop_$V "train exited $?"
  run $PY -B -m ml3d.g7.train check "$(loopm $V)" --variant $V --loop 1 || stop train_loop_$V "model check"
  okmark train_loop_$V
fi

# ------------------------------------------------------------------------------------------------- val_loop_newton
echo "== JOB $JOB STAGE val_loop_$V  $(date)"
if haveok val_loop_$V && regate_val "$(loopm $V)" val,val_loop train,train_loop "$OUT/json/val_loop_$V.json" \
    && regate_val "$(oof $V)" val_loop "" "$OUT/json/val_loop_oofnet_$V.json"; then
  echo "== val_loop_$V: ok mark + both reports re-gated, not redone"
else
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$(loopm $V)" --splits val,val_loop --also train,train_loop --out "$OUT/json/val_loop_$V.json" || stop val_loop_$V "a-priori gate (loop net)"
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$(oof $V)" --splits val_loop --also "" --out "$OUT/json/val_loop_oofnet_$V.json" || stop val_loop_$V "a-priori gate (out-of-loop net on the loop records)"
  okmark val_loop_$V
fi
echo "== JOB $JOB: ALL STAGES PASSED${DRY:+ (dry)}  $(date)"
