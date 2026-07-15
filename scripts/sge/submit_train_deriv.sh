#!/bin/bash
# submit_train_deriv.sh -- T1 canonical THREE-job unit (trainer + LIVE monitor +
# FINALIZE monitor) with the CHARTER v1.4 retrofit: [fable-authored]
#   * raw logs -> <branch>/logs/  (cluster-only, never committed -- I23a)
#   * digest   -> reports/<run-name>/ (written+pushed by the monitor -- I23b)
#   * monitors carry the I24 reflex ladder (X1-X6) via monitor_training.py v3
#   * logs/<run>.resubmit.cmd written for X5 (identical unit, fired ONCE)
#
# DAY-MODE entry point (I21c) -- the local agent invokes it in ONE bounded call:
#   ssh mseas "cd <branch-root> && git pull --rebase && \
#       scripts/sge/submit_train_deriv.sh --run-name <name> -- <train_deriv.py args...>"
# It prints the three job ids; the caller reports them in [QG][SUBMIT][log]
# with ALL THREE ids (I18a/6.3). sge-checker (G5) refuses any T1 submission
# that bypasses this unit.
#
# Usage: submit_train_deriv.sh --run-name NAME [--card PATH] [--branch TAG]
#                              [--x5-resubmitting] -- <train_deriv.py args>
set -euo pipefail

RUN_NAME=""; CARD=""; BRANCH=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --run-name) RUN_NAME=$2; shift 2 ;;
        --card)     CARD=$2;     shift 2 ;;
        --branch)   BRANCH=$2;   shift 2 ;;
        --x5-resubmitting) shift ;;   # set when re-invoked by resubmit.cmd (X5)
        --) shift; break ;;
        *) echo "[submit_train_deriv] unknown arg: $1" >&2; exit 1 ;;
    esac
done
[[ -n "$RUN_NAME" ]] || { echo "[submit_train_deriv] --run-name required" >&2; exit 1; }

REPO=$(git rev-parse --show-toplevel)
BRANCH=${BRANCH:-$(git -C "$REPO" rev-parse --abbrev-ref HEAD)}
CARD=${CARD:-$REPO/diagnostics/baseline_cards/T1_deriv7.json}
EMAIL=${QG_NOTIFY_EMAIL:-sanaamz@mit.edu}
mkdir -p "$REPO/logs"

# --- trainer (I1: ibgpu.q, gpu=1, -m ea -M) --------------------------------
TRAIN_ID=$(qsub -terse -q ibgpu.q -l gpu=1 -m ea -M "$EMAIL" \
    -N "${RUN_NAME:0:8}_T" \
    -o "$REPO/logs/" -e "$REPO/logs/" \
    -v QG_TRAINING_DIR="$REPO/training" \
    "$REPO/scripts/sge/train_deriv_job.sh" --run-name "$RUN_NAME" "$@")
TRAIN_ID=${TRAIN_ID%%.*}
TRAINER_LOG="$REPO/logs/${RUN_NAME:0:8}_T.o$TRAIN_ID"
RUN_DIR="$REPO/training/data/ensemble_N5_7lag/training_runs/$RUN_NAME"

# --- X5 resubmit command: the IDENTICAL unit, whole, once ------------------
RESUB="$REPO/logs/${RUN_NAME}.resubmit.cmd"
printf 'cd %q && %q --x5-resubmitting --run-name %q --card %q --branch %q --' \
    "$REPO" "$REPO/scripts/sge/submit_train_deriv.sh" "$RUN_NAME" "$CARD" "$BRANCH" > "$RESUB"
printf ' %q' "$@" >> "$RESUB"
echo >> "$RESUB"

# --- monitors: LIVE (no hold) + FINALIZE (-hold_jid), reflex ladder on -----
# Names differ from the trainer's in the first 10 chars (qstat truncation).
MON_ENV="QG_REPO_DIR=$REPO,QG_RESUBMIT_CMD=$RESUB"
LIVE_ID=$(qsub -terse -q all.q -m ea -M "$EMAIL" -N "mLive_${RUN_NAME:0:8}" \
    -o "$REPO/logs/" -e "$REPO/logs/" -v "$MON_ENV" \
    "$REPO/scripts/sge/monitor_training_job.sh" \
    "$RUN_DIR" "$BRANCH" "$TRAIN_ID" "$CARD" "$TRAINER_LOG")
LIVE_ID=${LIVE_ID%%.*}
FINAL_ID=$(qsub -terse -q all.q -m ea -M "$EMAIL" -N "mFin_${RUN_NAME:0:8}" \
    -hold_jid "$TRAIN_ID" -v "$MON_ENV,QG_MONITOR_FINALIZE=1" \
    -o "$REPO/logs/" -e "$REPO/logs/" \
    "$REPO/scripts/sge/monitor_training_job.sh" \
    "$RUN_DIR" "$BRANCH" "$TRAIN_ID" "$CARD" "$TRAINER_LOG")
FINAL_ID=${FINAL_ID%%.*}

echo "UNIT: trainer=$TRAIN_ID live=$LIVE_ID final=$FINAL_ID"
echo "run_dir:  $RUN_DIR"
echo "digest:   $REPO/reports/$RUN_NAME/ (pushed every eval epoch, I23b)"
echo "raw log:  $TRAINER_LOG (cluster-only, I23a)"
echo "resubmit: $RESUB (I24 X5: whole unit, once)"
echo "REMINDER: send [QG][SUBMIT][log] carrying ALL THREE job ids (I18a/6.3)."
