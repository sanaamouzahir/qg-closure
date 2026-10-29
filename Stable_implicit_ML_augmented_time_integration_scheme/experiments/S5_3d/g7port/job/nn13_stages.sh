#!/bin/bash
# nn13_stages.sh -- the stages of the 3-D NN1 (learned starting iterate) and NN3 (learned error estimate) under the g7 port
# (spec experiments/S5_3d/spec/NN1_NN3_3d_g7port_spec.md v1; design experiments/S5_3d/g7port/NN1_NN3_DESIGN.md section 3),
# sourced by nn13_job3_oof.slurm (JOB=3) and nn13_job4_inloop.slurm (JOB=4); the sha gates and the paths are set there.
# No python heredocs (L017): every payload is a module of ml3d/g7, invoked with its CLI.  The NN2 jobs (g7port_stages.sh,
# JOB 1 / 2) are not touched; their status marks are only READ here (one job at a time: NN2 first).
# JOB 3 (out of loop; refuses to start before Job 2 passed every stage):
#   data_base     every family point of train, then val, 3 rungs, the whole run from t = 0, rules g7, NO nets: NN1 records
#                 + NN3 step rows (records/nn13_3d_base); gate = nn13_data check; report; crosscheck vs Job 1 (not a gate)
#   train_oof_n1  NN1 out of loop (n1_3d)          train_oof_n3  NN3 out of loop (n3_3d)
#   val_oof_n1    a-priori table per (split, case, dt, third)   val_oof_n3  (the same for NN3)
# JOB 4 (in loop + joint; refuses to start before JOB 3 passed and Job 2's val_loop of $N2_FINAL passed):
#   data_n3loop   est 'ml' with n3_3d (records/nn13_3d_n3loop1)       train_loop_n3   N3loop n3_3d_loop1 (warm, gate,
#   val_loop_n3                                                                       fresh fallback, selection)
#   data_n1loop   pred 'nn1' with n1_3d (records/nn13_3d_n1loop1)     train_loop_n1   N1loop n1_3d_loop1     val_loop_n1
#   data_joint    pass net n2_v3_3d_${N2_FINAL}_loop1 + n1_3d_loop1 + n3_3d_loop1 (records/nn13_3d_joint)
#   train_joint_n1 / train_joint_n3   N1joint / N3joint warm from the loop1 models (lr = the parent's lr / 3)
#   val_joint_n1 / val_joint_n3
# A stage is DONE only when its gate passes (re-checked at every (re)start; a passed gate writes status_nn13/<stage>.ok.json).
# A failed gate STOPS the job (exit 5).  Every stage resumes by itself: a finished data run is skipped (an interrupted run is
# redone from its start), training resumes from its per-epoch state, a complete model is reused only for the same parent.
set -u
: "${JOB:?JOB must be 3 or 4}"
case "$JOB" in 3|4) ;; *) echo "== JOB $JOB: 3 or 4"; exit 2;; esac
DRY=${DRYRUN:-}
N2_FINAL=${N2_FINAL:-picard}          # OPEN for Sanaa (design 5.1): which Job 2 NN2 drives the joint lane
case "$N2_FINAL" in picard|newton) ;; *) echo "== N2_FINAL $N2_FINAL: picard or newton"; exit 2;; esac
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue ${SLURM_JOB_ID}; exit 0' USR1
ROOT=$POOL/records
MODELS=$POOL/models
STAT=$OUT/status_nn13
G7STAT=$OUT/status
JS=$OUT/json_nn13
LG=$OUT/log
mkdir -p "$JS" "$LG"
[ -n "$DRY" ] || mkdir -p "$STAT" "$ROOT" "$MODELS"
TRAIN_CASES=$($PY -B -m ml3d.g7.data labels --split train --root "$ROOT")
VAL_CASES=$($PY -B -m ml3d.g7.data labels --split val --root "$ROOT")
echo "== nn13 job $JOB  N2_FINAL $N2_FINAL  train cases: $TRAIN_CASES  val cases: $VAL_CASES  root $ROOT  models $MODELS"
# okmark STAGE [MODEL DIR]: the pass mark; with a model, its weights sha256 (a later job checks it against the model on disk)
okmark() { [ -n "$DRY" ] && return 0; local w=""; [ -n "${2:-}" ] && w=", \"weights_sha256\": \"$(sha256sum "$2/weights.pkl" | cut -d' ' -f1)\"";
           echo "{\"stage\": \"$1\", \"job\": \"$JOB\", \"time\": \"$(date)\", \"slurm\": \"${SLURM_JOB_ID:-none}\"$w}" > "$STAT/$1.ok.json"; }
stop() { echo "== STOP: gate of stage $1 failed ($2)  $(date)"; [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"why\": \"$2\", \"time\": \"$(date)\"}" > "$STAT/$1.failed.json"; exit 5; }
# need MARK WHY [MODEL DIR]: the mark exists, no failed mark of the same stage is newer (a stale .ok of an earlier run
# cannot pass; nothing is deleted), and with a model the mark's weights sha256 == the model's weights on disk now
need() { [ -n "$DRY" ] && { echo "== (dry) need $1${3:+ (sha of $3)}"; return 0; }
         [ -f "$1" ] || { echo "== STOP: $1 missing ($2)"; exit 5; }
         local fl=${1%.ok.json}.failed.json; [ -f "$fl" ] && [ "$fl" -nt "$1" ] && { echo "== STOP: $fl is newer than $1 ($2)"; exit 5; }
         if [ -n "${3:-}" ]; then
           local want got; want=$(sed -n 's/.*"weights_sha256": "\([0-9a-f]*\)".*/\1/p' "$1"); got=$(sha256sum "$3/weights.pkl" 2>/dev/null | cut -d' ' -f1)
           [ -n "$want" ] && [ "$want" = "$got" ] || { echo "== STOP: $1 names weights '$want', $3 holds '$got' ($2)"; exit 5; }
         fi; }
lane_data() {   # $1 = stage, $2 = lane, $3.. = net options
  local st=$1 ln=$2; shift 2
  for sp in train val; do
    [ "$sp" = train ] && CS=$TRAIN_CASES || CS=$VAL_CASES
    for c in $CS; do
      run $PY -B -m ml3d.g7.nn13_data generate --lane $ln --split $sp --case $c --root "$ROOT" "$@" || stop "$st" "generate $ln $sp $c exited $?"
    done
  done
  for sp in train val; do
    [ -n "$DRY" ] && { echo "== (dry) nn13 check $ln $sp"; continue; }
    run $PY -B -m ml3d.g7.nn13_data check --lane $ln --split $sp --root "$ROOT" --report "$JS/check_${ln}_${sp}.json" > "$LG/nn13_check_${ln}_${sp}.txt" 2>&1 || stop "$st" "data check $ln $sp (see $LG/nn13_check_${ln}_${sp}.txt)"
    run $PY -B -m ml3d.g7.nn13_data report --lane $ln --split $sp --root "$ROOT" --out "$JS/report_${ln}_${sp}.json" > "$LG/nn13_report_${ln}_${sp}.txt" 2>&1 || stop "$st" "report $ln $sp"
  done
  okmark "$st"
}
trainst() {     # $1 = stage, $2 = CLI kind, $3 = name, $4 = kind, $5 = stage kind, $6.. = extra options
  local st=$1 ck=$2 nm=$3 k=$4 sk=$5; shift 5
  run $PY -B -m ml3d.g7.nn13_train $ck $nm --root "$ROOT" --models "$MODELS" "$@" || stop "$st" "train exited $?"
  run $PY -B -m ml3d.g7.nn13_train check "$MODELS/$nm" --kind $k --stage $sk --root "$ROOT" "$@" || stop "$st" "model check"
  okmark "$st" "$MODELS/$nm"
}
valst() {       # $1 = stage, $2 = kind, $3 = model, $4 = lanes, $5 = json name
  run $PY -B -m ml3d.g7.nn13_validate --kind $2 --root "$ROOT" --model "$MODELS/$3" --lanes $4 --splits val --also train --out "$JS/$5.json" || stop "$1" "a-priori gate ($5)"
}

if [ "$JOB" = 3 ]; then
  for V in picard newton; do need "$G7STAT/val_loop_$V.ok.json" "Job 2 (NN2) has not passed val_loop_$V: one job at a time"; done   # NN2 marks carry no sha: existence + no newer failed mark
  echo "== JOB 3 STAGE data_base  $(date)"
  lane_data data_base base
  for sp in train val; do         # the base lane = Job 1's trajectory (same scheme, case, dt): a consistency report, NOT a gate
    run $PY -B -m ml3d.g7.nn13_data crosscheck --split $sp --root "$ROOT" --job1-root "$ROOT" --out "$JS/crosscheck_job1_${sp}.json" > "$LG/nn13_crosscheck_${sp}.txt" 2>&1 || echo "== note: crosscheck $sp exited $? (report only)"
  done
  echo "== JOB 3 STAGE train_oof_n1  $(date)"
  trainst train_oof_n1 N1 n1_3d n1 oof
  echo "== JOB 3 STAGE train_oof_n3  $(date)"
  trainst train_oof_n3 N3 n3_3d n3 oof
  echo "== JOB 3 STAGE val_oof  $(date)"
  valst val_oof_n1 n1 n1_3d base val_oof_n1 && okmark val_oof_n1 "$MODELS/n1_3d"
  valst val_oof_n3 n3 n3_3d base val_oof_n3 && okmark val_oof_n3 "$MODELS/n3_3d"
  echo "== JOB 3: ALL STAGES PASSED  $(date)"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------------------- JOB 4
need "$STAT/val_oof_n1.ok.json" "JOB 3 has not passed val_oof_n1" "$MODELS/n1_3d"
need "$STAT/val_oof_n3.ok.json" "JOB 3 has not passed val_oof_n3" "$MODELS/n3_3d"
need "$G7STAT/val_loop_$N2_FINAL.ok.json" "Job 2 has not passed val_loop_$N2_FINAL (the joint lane's NN2)"
echo "== JOB 4 STAGE data_n3loop (NN3 in the loop: $MODELS/n3_3d)  $(date)"
lane_data data_n3loop n3loop --n3 "$MODELS/n3_3d"
echo "== JOB 4 STAGE train_loop_n3  $(date)"
trainst train_loop_n3 N3loop n3_3d_loop1 n3 loop --after "$MODELS/n3_3d"
valst val_loop_n3 n3 n3_3d_loop1 base,n3loop val_loop_n3 && okmark val_loop_n3 "$MODELS/n3_3d_loop1"
run $PY -B -m ml3d.g7.nn13_validate --kind n3 --root "$ROOT" --model "$MODELS/n3_3d" --lanes n3loop --splits val --also train --out "$JS/val_loop_n3_oofnet.json" || echo "== note: the out-of-loop NN3 on the loop records (report only, not a gate)"
echo "== JOB 4 STAGE data_n1loop (NN1 in the loop: $MODELS/n1_3d)  $(date)"
lane_data data_n1loop n1loop --n1 "$MODELS/n1_3d"
echo "== JOB 4 STAGE train_loop_n1  $(date)"
trainst train_loop_n1 N1loop n1_3d_loop1 n1 loop --after "$MODELS/n1_3d"
valst val_loop_n1 n1 n1_3d_loop1 base,n1loop val_loop_n1 && okmark val_loop_n1 "$MODELS/n1_3d_loop1"
run $PY -B -m ml3d.g7.nn13_validate --kind n1 --root "$ROOT" --model "$MODELS/n1_3d" --lanes n1loop --splits val --also train --out "$JS/val_loop_n1_oofnet.json" || echo "== note: the out-of-loop NN1 on the loop records (report only, not a gate)"
echo "== JOB 4 STAGE data_joint (NN2 $MODELS/n2_v3_3d_${N2_FINAL}_loop1 + NN1 + NN3 in-loop nets)  $(date)"
need "$STAT/val_loop_n1.ok.json" "val_loop_n1 not passed for the current NN1_in" "$MODELS/n1_3d_loop1"
need "$STAT/val_loop_n3.ok.json" "val_loop_n3 not passed for the current NN3_in" "$MODELS/n3_3d_loop1"
lane_data data_joint joint --n1 "$MODELS/n1_3d_loop1" --n3 "$MODELS/n3_3d_loop1" --n2 "$MODELS/n2_v3_3d_${N2_FINAL}_loop1"
echo "== JOB 4 STAGE train_joint  $(date)"
trainst train_joint_n1 N1joint n1_3d_joint n1 joint --after "$MODELS/n1_3d_loop1"
trainst train_joint_n3 N3joint n3_3d_joint n3 joint --after "$MODELS/n3_3d_loop1"
valst val_joint_n1 n1 n1_3d_joint base,joint val_joint_n1 && okmark val_joint_n1 "$MODELS/n1_3d_joint"
valst val_joint_n3 n3 n3_3d_joint base,joint val_joint_n3 && okmark val_joint_n3 "$MODELS/n3_3d_joint"
echo "== JOB 4: ALL STAGES PASSED  $(date)"
