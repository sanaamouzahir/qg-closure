#!/bin/bash
# diag_bundle_job.sh -- I24 X4: the standing diagnostic bundle. [fable-authored]
#
# qsub'd BY monitor_training.py (v3) the moment X1/X2/X3 fires -- NO agent
# present. It runs diagnose_error_distribution.py (per-member per-order MEDIAN
# vs MEAN + worst-sample ||target|| + stack roughness) on the LAST saved
# checkpoint against the first sweep root of the run's config (evidence pass,
# not a full per-root eval), writes the table to
# reports/<run-name>/diag_<trigger>/, pushes it (I22b/I22c via digest_writer),
# and emails it through the pending-mail spool. Evidence is READY, not
# requested, when Sanaa next looks (I24 X4).
#
# args: RUN_DIR REPO_DIR RUN_NAME TRIGGER BRANCH [EMAIL]
# Submitted with: -q all.q -m ea -M <email> -o/-e <branch>/logs/ (I1/I12).
# CPU on purpose -- diagnostics NEVER run on the GPU queue (Sanaa ruling
# 2026-07-15); thread caps keep the shared all.q node polite.
#$ -N diag_bundle
#$ -q all.q
#$ -j y
#$ -cwd
set -uo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
source "$QG_ROOT/qg-env/bin/activate"

RUN_DIR=$1; REPO_DIR=$2; RUN_NAME=$3; TRIGGER=$4; BRANCH=$5; EMAIL=${6:-${QG_NOTIFY_EMAIL:-sanaamz@mit.edu}}
OUT="$REPO_DIR/reports/$RUN_NAME/diag_$TRIGGER"
mkdir -p "$OUT"

# last saved checkpoint, in preference order (I24: "the last saved checkpoint")
CKPT="$RUN_DIR/last.pt"
[[ -f "$CKPT" ]] || CKPT="$RUN_DIR/best.pt"
[[ -f "$CKPT" ]] || CKPT="$RUN_DIR/init.pt"

# first sweep root from the run's config.json
SLICED=$(python - "$RUN_DIR/config.json" <<'PY'
import json, sys
try:
    cfg = json.load(open(sys.argv[1]))
    roots = cfg.get('sweep_roots') or cfg.get('roots') or []
    print(roots[0] if roots else '')
except Exception:
    print('')
PY
)

cd "$REPO_DIR/training"   # rule 2: training-adjacent scripts import from training/
{
  echo "X4 bundle: run=$RUN_NAME trigger=$TRIGGER host=$HOSTNAME job=${JOB_ID:-?}"
  echo "ckpt=$CKPT"
  echo "sliced=$SLICED (first root only -- evidence pass; full per-root eval is session work)"
  echo "------------------------------------------------------------"
  if [[ -f "$CKPT" && -n "$SLICED" ]]; then
    PYTHONPATH=. python -u "$REPO_DIR/diagnostics/diagnose_error_distribution.py" \
        --sliced "$SLICED" --ckpt "$CKPT" --split val
  else
    echo "SKIPPED: missing checkpoint or sliced root (see paths above)"
  fi
} 2>&1 | tee "$OUT/diagnose_error_distribution.txt"

# push the evidence (I22b explicit path, I22c retry loop -- inside digest_writer)
python "$REPO_DIR/diagnostics/digest_writer.py" --repo-dir "$REPO_DIR" \
    --run-name "$RUN_NAME" --event diag --job-id "${JOB_ID:-}" \
    --note "X4 bundle ($TRIGGER) -> reports/$RUN_NAME/diag_$TRIGGER/"

# email the table via the pending-mail spool (mseas relay cron, <=10 min)
SPOOL=${QG_PENDING_MAIL_DIR:-$QG_ROOT/reporting/pending_mail}
mkdir -p "$SPOOL"
STAMP=$(date +%Y%m%dT%H%M%S)
{
  echo "To: $EMAIL"
  echo "Subject: [QG][MONITOR][$BRANCH] $RUN_NAME X4 diag bundle ($TRIGGER) ready"
  echo
  echo "run: $RUN_NAME  trigger: $TRIGGER  ckpt: $CKPT"
  echo "table pushed to reports/$RUN_NAME/diag_$TRIGGER/ -- tail below."
  echo
  tail -n 60 "$OUT/diagnose_error_distribution.txt"
  echo
  echo "NEXT: read MEDIAN vs MEAN per order (rule 16): median ~ card level but"
  echo "mean >> median means suspect the pool, not the model. Fix + resubmit is"
  echo "session work (X5 never refires a scientific failure)."
} > "$SPOOL/${STAMP}_x4_${RUN_NAME}_${TRIGGER}.mail"

echo "[diag_bundle] done at $(date -u +%FT%TZ)"
