#!/bin/bash
# g7port_stages.sh -- the stages of the 3-D g7 port (spec experiments/S5_3d/spec/NN2_3d_g7port_spec.md v4, section 1c), sourced
# by g7port_job1_data.slurm (JOB=1) and g7port_job2_train.slurm (JOB=2); the sha gates and the paths are set there.  No python
# heredocs (L017): every payload is a module of ml3d/g7, invoked with its CLI.  Plan: experiments/S5_3d/g7port/PLAN.md.
# JOB 1 (data only):
#   data_oof    every family point of train, then val (one process per point), 3 rungs per point, the whole run from t = 0,
#               recorded under the g7 rule, both targets (Picard u*, Newton x_N) in the same records, into
#               records/n2_v3_3d_base; gate = ml3d.g7.data check; then the per case x dt report and the full-Newton FD check
# JOB 2 (training + validation + in-loop; refuses to start without JOB 1's passed gate):
#   train_oof_V   N2 out of loop, V = picard, newton (the deployed 1-D command line; --variant picks the target)
#   val_oof_V     a-priori table per (split, case, dt, pass k, q band) on val (+ train)
#   data_loop_V   train_loop / val_loop under the g7 rule with V's own out-of-loop net in the loop
#   train_loop_V  N2loop (train+train_loop, val+val_loop): <V>_loop1_warm WARM-STARTED from V's out-of-loop net (lr*/3,
#                 E*/2); gate: warm best val >= the parent's epoch-0 val -> <V>_loop1_fresh (fresh init, full recipe) in
#                 the same stage; the selected one is written as n2_v3_3d_<V>_loop1 (read by val_loop)
#   val_loop_V    a-priori table of the loop net on val, val_loop (+ train, train_loop), and of the out-of-loop net on val_loop
# A stage is DONE only when its gate passes (re-checked at every (re)start; a passed gate writes status/<stage>.ok.json).
# A failed gate STOPS the job (exit 5): nothing downstream runs on an unchecked input.  Every stage resumes by itself:
# data runs are skipped when drawn (an interrupted run is redone from its start), training resumes from its per-epoch state.
set -u
: "${JOB:?JOB must be 1 or 2}"
case "$JOB" in 1|2) ;; *) echo "== JOB $JOB: 1 or 2"; exit 2;; esac
DRY=${DRYRUN:-}
RULE=g7
PER_RUN=18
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
echo "== job $JOB  rule $RULE  train cases: $TRAIN_CASES  val cases: $VAL_CASES  root $ROOT  models $MODELS"
okmark() { [ -n "$DRY" ] && return 0; echo "{\"stage\": \"$1\", \"job\": \"$JOB\", \"time\": \"$(date)\", \"slurm\": \"${SLURM_JOB_ID:-none}\"}" > "$STAT/$1.ok.json"; }
stop() { echo "== STOP: gate of stage $1 failed ($2)  $(date)"; [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"why\": \"$2\", \"time\": \"$(date)\"}" > "$STAT/$1.failed.json"; exit 5; }
gate_data() {   # $1 = stage, $2 = variant, $3.. = splits
  local st=$1 v=$2; shift 2
  for sp in "$@"; do
    [ -n "$DRY" ] && { echo "== (dry) data check $sp ($v)"; continue; }
    run $PY -B -m ml3d.g7.data check --split "$sp" --root "$ROOT" --variant "$v" --data-rule $RULE --report "$OUT/json/check_${sp}_${v}.json" > "$OUT/log/check_${sp}_${v}.txt" 2>&1 || stop "$st" "data check $sp $v (see $OUT/log/check_${sp}_${v}.txt)"
  done
}

if [ "$JOB" = 1 ]; then
  echo "== JOB 1 STAGE data_oof  $(date)"
  for sp in train val; do
    [ "$sp" = train ] && CS=$TRAIN_CASES || CS=$VAL_CASES
    for c in $CS; do
      run $PY -B -m ml3d.g7.data generate --split $sp --case $c --root "$ROOT" --data-rule $RULE || stop data_oof "generate $sp $c exited $?"
    done
  done
  gate_data data_oof picard train val
  for sp in train val; do
    run $PY -B -m ml3d.g7.data report --split $sp --root "$ROOT" --out "$OUT/json/report_${sp}.json" > "$OUT/log/report_${sp}.txt" 2>&1 || stop data_oof "report $sp"
  done
  run $PY -B -m ml3d.g7.data fdcheck --split val --root "$ROOT" --out "$OUT/json/fdcheck_val.json" > "$OUT/log/fdcheck_val.txt" 2>&1 || stop data_oof "full-Newton FD check (see $OUT/log/fdcheck_val.txt)"
  okmark data_oof
  echo "== JOB 1: DATA STAGE PASSED  $(date)"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------------------- JOB 2
[ -n "$DRY" ] || [ -f "$STAT/data_oof.ok.json" ] || { echo "== STOP: JOB 1 (data_oof) has not passed its gate"; exit 5; }
gate_data data_oof picard train val                 # Job 1's records re-checked before anything trains on them
VARIANTS="picard newton"
oof() { echo "$MODELS/n2_v3_3d_$1"; }
loopm() { echo "$MODELS/n2_v3_3d_$1_loop1"; }

for V in $VARIANTS; do
  echo "== JOB 2 STAGE train_oof_$V  $(date)"
  run $PY -B -m ml3d.g7.train N2 n2_v3_3d_$V --root "$ROOT" --models "$MODELS" --variant $V --arch dil2t \
      --train train --val val --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0 || stop train_oof_$V "train exited $?"
  run $PY -B -m ml3d.g7.train check "$(oof $V)" --variant $V --loop 0 || stop train_oof_$V "model check"
  okmark train_oof_$V
done
for V in $VARIANTS; do
  echo "== JOB 2 STAGE val_oof_$V  $(date)"
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$(oof $V)" --splits val --also train --out "$OUT/json/val_oof_$V.json" || stop val_oof_$V "a-priori gate"
  okmark val_oof_$V
done
for V in $VARIANTS; do
  echo "== JOB 2 STAGE data_loop_$V (net in the loop: $(oof $V))  $(date)"
  for sp in train_loop val_loop; do
    [ "$sp" = train_loop ] && CS=$TRAIN_CASES || CS=$VAL_CASES
    for c in $CS; do
      run $PY -B -m ml3d.g7.data generate --split $sp --case $c --root "$ROOT" --variant $V --data-rule $RULE --net "$(oof $V)" || stop data_loop_$V "generate $sp $c exited $?"
    done
  done
  gate_data data_loop_$V $V train_loop val_loop
  okmark data_loop_$V
done
for V in $VARIANTS; do
  echo "== JOB 2 STAGE train_loop_$V  $(date)"
  run $PY -B -m ml3d.g7.train N2loop n2_v3_3d_${V}_loop1 --root "$ROOT" --models "$MODELS" --variant $V --arch dil2t \
      --train train --val val --loop --after "$(oof $V)" --rate-weight --per-run $PER_RUN --kmax 6 --epochs 120 --seed 0 || stop train_loop_$V "train exited $?"
  run $PY -B -m ml3d.g7.train check "$(loopm $V)" --variant $V --loop 1 || stop train_loop_$V "model check"
  okmark train_loop_$V
done
for V in $VARIANTS; do
  echo "== JOB 2 STAGE val_loop_$V  $(date)"
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$(loopm $V)" --splits val,val_loop --also train,train_loop --out "$OUT/json/val_loop_$V.json" || stop val_loop_$V "a-priori gate (loop net)"
  run $PY -B -m ml3d.g7.validate --root "$ROOT" --model "$(oof $V)" --splits val_loop --also "" --out "$OUT/json/val_loop_oofnet_$V.json" || stop val_loop_$V "a-priori gate (out-of-loop net on the loop records)"
  okmark val_loop_$V
done
echo "== JOB 2: ALL STAGES PASSED  $(date)"
