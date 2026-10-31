#!/bin/bash
# nn1u_stages.sh -- the stages of the 3-D NN1 that predicts the starting iterate u0 itself (Sanaa 30 Oct; plan
# experiments/S5_3d/spec/NN1_3d_u0_direct_PLAN.md sections 9-10), sourced by nn1u_job.slurm (sha gates and paths set there).
# No python heredocs (L017): every payload is a module of ml3d/g7 with its CLI.  Other jobs' status marks are not touched.
#   select      the cell selection from MEASURED Job 1 data (rate > 1 rejections >= 10 % of steps OR design CFL > 1;
#               --mode $NN1_SELECT), written once BEFORE any NN1 number; a rerun must reproduce it
#   data_base   the base lane (no nets, rules g7 + NaN guard) on the selected cells, train then val; gate = check
#   feas        the feasibility table (rho of u_n / u_Q / u_H / m, needed accuracy per form, start costs)
#   train_oof   4 arms (A-R A-free I-R I-free) x seeds 0 1 2, the 3-D NN1 recipe, float64; gate = check per model
#   winner      the lowest mean log rho^2 on the common val records; val_oof = the a-priori tables of all 12 models
#   -- STOP_BEFORE_INLOOP=1 stops here (default 0: Sanaa approved the in-loop part, 30 Oct) --
#   data_loop   the in-loop lane: N1_out in the loop, first-step override $FIRST_STEP, train + val cells; gate = check
#   online_oof  the cost-per-step table base vs in-loop lane (q >= 1 band first) + the a-priori table on the loop records
#   train_loop  warm from the winner on base + loop records (lr / 3, E / 2), the fresh-fallback gate, the selection
#   data_val    the online validation lane: N1_in in the loop on the val cells (first-step override $FIRST_STEP)
#   report      the online table base vs val lane + the a-priori tables of N1_in
# A stage is DONE only when its gate passes (re-checked at every (re)start; marks in status_nn1u/).  A failed gate STOPS
# (exit 5).  Every stage resumes by itself (finished runs skipped, training resumes per epoch, complete models reused).
# FAMILY FILTER (Sanaa 30 Oct, final: the slab is removed from the 3-D lane; ruling (i)): EXCLUDE_FAMILIES SLABp (the
# default) | none | F1,F2 -> `select --exclude-families`; the excluded families' cells are never selected, so no later
# stage sees them.  The filter is in every status mark (exclude_families) and in the selection file (family_filter);
# marks / json live in status_nn1u_<tag>/ json_nn1u_<tag>/ (tag noslab | allfam | ex_<names>), never the unfiltered
# job's status_nn1u/ json_nn1u/.  Footprint guard: before our own select mark exists, any nn1u record set or n1u_* model
# in the pool (made under another selection) STOPS the job (exit 5): move it aside by hand.
set -u
DRY=${DRYRUN:-}
NN1_SELECT=${NN1_SELECT:-q_or_cfl}
case "$NN1_SELECT" in q_or_cfl|q_and_cfl|q|cfl|all) ;; *) echo "== NN1_SELECT $NN1_SELECT: q_or_cfl|q_and_cfl|q|cfl|all"; exit 2;; esac
FIRST_STEP=${FIRST_STEP:-1}
case "$FIRST_STEP" in 0|1) ;; *) echo "== FIRST_STEP $FIRST_STEP: 0 or 1"; exit 2;; esac
STOP_BEFORE_INLOOP=${STOP_BEFORE_INLOOP:-0}
EXCLUDE_FAMILIES=${EXCLUDE_FAMILIES:-SLABp}
case "$EXCLUDE_FAMILIES" in none) FAMTAG=allfam;; SLABp) FAMTAG=noslab;; *[!A-Za-z,]*|'') echo "== EXCLUDE_FAMILIES $EXCLUDE_FAMILIES: none or family names (KH TGV SLABp HOT, comma-separated)"; exit 2;; *) FAMTAG=ex_$(echo "$EXCLUDE_FAMILIES" | tr ',' '_');; esac
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue ${SLURM_JOB_ID}; exit 0' USR1
ROOT=$POOL/records
MODELS=$POOL/models
STAT=$OUT/status_nn1u_$FAMTAG
JS=$OUT/json_nn1u_$FAMTAG
LG=$OUT/log
SEL=$JS/selection.json
WIN=$JS/winner.json
ARMS="A-R A-free I-R I-free"
mkdir -p "$JS" "$LG"
[ -n "$DRY" ] || mkdir -p "$STAT" "$ROOT" "$MODELS"
echo "== nn1u job  select $NN1_SELECT  exclude families $EXCLUDE_FAMILIES (tag $FAMTAG)  first-step $FIRST_STEP  stop-before-inloop $STOP_BEFORE_INLOOP  root $ROOT  models $MODELS  status $STAT  json $JS"
INLOOP_STAGES=" data_loop online_oof train_loop data_val report "     # the stages that depend on FIRST_STEP
okmark() { [ -n "$DRY" ] && return 0; local w="" fs=""; [ -n "${2:-}" ] && w=", \"weights_sha256\": \"$(sha256sum "$2/weights.pkl" | cut -d' ' -f1)\""
           case "$INLOOP_STAGES" in *" $1 "*) fs=", \"first_step\": $FIRST_STEP";; esac
           echo "{\"stage\": \"$1\", \"time\": \"$(date)\", \"slurm\": \"${SLURM_JOB_ID:-none}\", \"select\": \"$NN1_SELECT\", \"exclude_families\": \"$EXCLUDE_FAMILIES\"$fs$w}" > "$STAT/$1.ok.json"; }
stop() { echo "== STOP: gate of stage $1 failed ($2)  $(date)"; [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"why\": \"$2\", \"time\": \"$(date)\"}" > "$STAT/$1.failed.json"; exit 5; }
# haveok STAGE [MODEL DIR]: the mark exists, no newer failed mark, the same select / first-step settings, and with a model
# the mark's weights sha == the model's weights on disk now.  A dry run never skips.
haveok() { [ -n "$DRY" ] && return 1; local f=$STAT/$1.ok.json fl=$STAT/$1.failed.json; [ -f "$f" ] || return 1
           [ -f "$fl" ] && [ "$fl" -nt "$f" ] && return 1
           grep -q "\"select\": \"$NN1_SELECT\"" "$f" || { echo "== STOP: $f was made under another selection (move it aside)"; exit 5; }
           grep -q "\"exclude_families\": \"$EXCLUDE_FAMILIES\"" "$f" || { echo "== STOP: $f was made under another family filter (move it aside)"; exit 5; }
           case "$INLOOP_STAGES" in *" $1 "*) grep -q "\"first_step\": $FIRST_STEP" "$f" || { echo "== STOP: $f was made under another FIRST_STEP (move it aside)"; exit 5; };; esac
           if [ -n "${2:-}" ]; then local want got; want=$(sed -n 's/.*"weights_sha256": "\([0-9a-f]*\)".*/\1/p' "$f"); got=$(sha256sum "$2/weights.pkl" 2>/dev/null | cut -d' ' -f1)
             [ -n "$want" ] && [ "$want" = "$got" ] || { echo "== STOP: $f names weights '$want', $2 holds '$got'"; exit 5; }; fi
           echo "== stage $1 passed before ($(sed -n 's/.*"slurm": "\([^"]*\)".*/\1/p' "$f"))"; return 0; }
cases_of() { [ -n "$DRY" ] && { echo "(dry)"; return 0; }; $PY -B -m ml3d.g7.nn1u_data cases --split $1 --select "$SEL"; }
lane_data() {   # $1 stage, $2 lane, $3 splits, $4.. net options
  local st=$1 ln=$2 sps=$3; shift 3
  for sp in $sps; do
    for c in $(cases_of $sp); do
      [ -n "$DRY" ] && { echo "== (dry) generate $ln $sp <each selected case> $*"; continue; }
      run $PY -B -m ml3d.g7.nn1u_data generate --lane $ln --split $sp --case $c --root "$ROOT" --select "$SEL" "$@" || stop "$st" "generate $ln $sp $c exited $?"
    done
  done
  for sp in $sps; do
    run $PY -B -m ml3d.g7.nn1u_data check --lane $ln --split $sp --root "$ROOT" --select "$SEL" --out "$JS/check_${ln}_${sp}.json" > "$LG/nn1u_${FAMTAG}_check_${ln}_${sp}.txt" 2>&1 || stop "$st" "data check $ln $sp (see $LG/nn1u_${FAMTAG}_check_${ln}_${sp}.txt)"
    run $PY -B -m ml3d.g7.nn1u_data report --lane $ln --split $sp --root "$ROOT" --select "$SEL" --out "$JS/report_${ln}_${sp}.json" > "$LG/nn1u_${FAMTAG}_report_${ln}_${sp}.txt" 2>&1 || stop "$st" "report $ln $sp"
  done
}

echo "== STAGE select  $(date)"
if ! haveok select; then
  if [ -z "$DRY" ]; then                         # footprint guard: nothing of another selection in the pool
    FP=$(ls -d "$ROOT"/nn1u_3d_* "$MODELS"/n1u_* 2>/dev/null | tr '\n' ' ')
    [ -z "$FP" ] || { echo "== STOP: no select mark in $STAT, but the pool holds nn1u data / models of another selection: $FP (move them aside)"; exit 5; }
  else
    echo "== (dry) footprint guard: pool nn1u sets / n1u models now: $(ls -d "$ROOT"/nn1u_3d_* "$MODELS"/n1u_* 2>/dev/null | tr '\n' ' ')(none listed = clean)"
  fi
  run $PY -B -m ml3d.g7.nn1u_data select --job1-root "$ROOT" --mode $NN1_SELECT --exclude-families "$EXCLUDE_FAMILIES" --out "$SEL" > "$LG/nn1u_select_$FAMTAG.txt" 2>&1 || stop select "selection exited $? (see $LG/nn1u_select_$FAMTAG.txt)"
  okmark select
fi
echo "== STAGE data_base  $(date)"
haveok data_base || { lane_data data_base base "train val"; okmark data_base; }
echo "== STAGE feas  $(date)"
if ! haveok feas; then
  run $PY -B -m ml3d.g7.nn1u_validate feas --root "$ROOT" --select "$SEL" --out "$JS/feas_base" || stop feas "feasibility table exited $?"
  okmark feas
fi
echo "== STAGE train_oof  $(date)"
for A in $ARMS; do
  N1=n1u_${A/-/}
  if haveok train_oof_$N1 "$MODELS/${N1}_s2"; then continue; fi
  run $PY -B -m ml3d.g7.nn1u_train oof --arm $A --seeds 0,1,2 --root "$ROOT" --models "$MODELS" --select "$SEL" || stop train_oof_$N1 "train $A exited $?"
  for S in 0 1 2; do
    run $PY -B -m ml3d.g7.nn1u_train check "$MODELS/${N1}_s$S" --stage oof || stop train_oof_$N1 "model check ${N1}_s$S"
  done
  okmark train_oof_$N1 "$MODELS/${N1}_s2"
done
echo "== STAGE winner + val_oof  $(date)"
if ! haveok winner; then
  run $PY -B -m ml3d.g7.nn1u_train winner --models "$MODELS" --root "$ROOT" --select "$SEL" --out "$WIN" || stop winner "winner exited $?"
  for A in $ARMS; do for S in 0 1 2; do N=n1u_${A/-/}_s$S
    run $PY -B -m ml3d.g7.nn1u_validate apriori --root "$ROOT" --select "$SEL" --model "$MODELS/$N" --lanes base --splits val,train --out "$JS/apriori_oof_$N" || stop winner "a-priori table $N exited $?"
  done; done
  okmark winner
fi
if [ -n "$DRY" ]; then W=$MODELS/'<winner>'; else W=$(sed -n 's/.*"winner_dir": "\([^"]*\)".*/\1/p' "$WIN"); [ -d "$W" ] || stop winner "no winner dir in $WIN"; fi
echo "== out-of-loop winner: $W"
if [ "$STOP_BEFORE_INLOOP" = 1 ]; then echo "== STOP_BEFORE_INLOOP=1: stopping before the in-loop stages (all out-of-loop stages passed)  $(date)"; exit 0; fi
echo "== STAGE data_loop (N1_out in the loop: $W, first-step $FIRST_STEP)  $(date)"
haveok data_loop "$W" || { lane_data data_loop loop "train val" --net "$W" --first-step $FIRST_STEP; okmark data_loop "$W"; }
echo "== STAGE online_oof  $(date)"
if ! haveok online_oof "$W"; then
  run $PY -B -m ml3d.g7.nn1u_validate online --root "$ROOT" --select "$SEL" --lane loop --splits train,val --out "$JS/online_loop_oofnet" || stop online_oof "online table exited $?"
  run $PY -B -m ml3d.g7.nn1u_validate apriori --root "$ROOT" --select "$SEL" --model "$W" --lanes loop --splits val,train --out "$JS/apriori_oofnet_on_loop" || stop online_oof "a-priori on loop exited $?"
  okmark online_oof "$W"
fi
echo "== STAGE train_loop  $(date)"
if ! haveok train_loop "$MODELS/n1u_loop1"; then
  run $PY -B -m ml3d.g7.nn1u_train loop --after "$W" --root "$ROOT" --models "$MODELS" --select "$SEL" || stop train_loop "train exited $?"
  run $PY -B -m ml3d.g7.nn1u_train check "$MODELS/n1u_loop1" --stage loop --after "$W" --root "$ROOT" --select "$SEL" || stop train_loop "model check"
  okmark train_loop "$MODELS/n1u_loop1"
fi
echo "== STAGE data_val (N1_in in the loop: $MODELS/n1u_loop1, val cells)  $(date)"
haveok data_val "$MODELS/n1u_loop1" || { lane_data data_val val "val" --net "$MODELS/n1u_loop1" --first-step $FIRST_STEP; okmark data_val "$MODELS/n1u_loop1"; }
echo "== STAGE report  $(date)"
if ! haveok report "$MODELS/n1u_loop1"; then
  run $PY -B -m ml3d.g7.nn1u_validate online --root "$ROOT" --select "$SEL" --lane val --splits val --out "$JS/online_val_loopnet" || stop report "online val table exited $?"
  run $PY -B -m ml3d.g7.nn1u_validate apriori --root "$ROOT" --select "$SEL" --model "$MODELS/n1u_loop1" --lanes base,loop --splits val,train --out "$JS/apriori_loopnet" || stop report "a-priori loop net exited $?"
  okmark report "$MODELS/n1u_loop1"
fi
echo "== nn1u job: ALL STAGES PASSED  $(date)"
