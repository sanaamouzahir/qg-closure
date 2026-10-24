#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_training
#$ -q ibgpu.q
#$ -l gpu=1
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_training.sh -- ONE mseas SGE job (Sanaa 24 Oct): the NN2 correction-network training package (ml/nn2),
#   stage 1 generate : trajectory-independent records from the base records data/train, data/val (ml/nn2/sample.py), shared by
#                      design A and design B
#   stage 2 train A  : design A (fixed map: the net sees the point only)            -> model version nn2_A_sampled_w<width>[_g]
#   stage 3 train B  : design B (A + the secant of the previous applied update)     -> model version nn2_B_sampled_w<width>[_g]
#   stage 4 evaluate : both versions on the validation records, epsilon per q band / family / error mode / history + A vs B table
# Submit from the bundle root:      qsub scripts/submit_nn2_training.sh [options]
# Resume after a kill / time-out:   the SAME line again: finished stages are kept (records with meta.json, trained versions,
#                                   written evaluations); the dates of the first job are reused (resume file below).
# Plan + every output folder + guards, nothing runs:   bash scripts/submit_nn2_training.sh --dry-run [options]
# Options: --width 4  --epochs 300  --global-ch  --per-step 8  --p-hist 0.6  --workers N (default NSLOTS, else 1)
#          --limit K (pilot: first K settings per split)  --velocity-convention transport_speed|prescribed_only (default
#          transport_speed, Sanaa 24 Oct)  --seed 0
# OUTPUT TREE (new folders only; models/n2_v3, n2_v3_loop1, n3_v3 are never touched):
#   models/<version>/{weights.pkl, manifest.json}                                                     the trained nets
#   data/training/records/NN2_training_variants/sampled_<date>/{train,val}/<family>/<run_label>/     records (A and B share)
#   data/training/csv/NN2_training_variants/<version>/run_<date>_<HHMM>/   training_curve.csv, validation_epsilon.csv,
#                                                                         evaluation_sampled_val.csv, comparison_sampled_val.csv
#   data/training/png/NN2_training_variants/<version>/run_<date>_<HHMM>/   training_curve.png
#   data/training/json/NN2_training_variants/<version>/run_<date>_<HHMM>/  validation_epsilon.json, evaluation_sampled_val.json
#   data/training/log/NN2_training_variants/job_<id>/                       job log per stage, provenance.txt, outputs.txt
#   data/training/json/NN2_training_variants/resume_<versionA>__<versionB>.txt   the dates + options of the first job (resume)
# COMPUTE: ml/nn2 is pure numpy (CPU). There is no torch / JAX / CuPy path, so the GPU this job holds is NOT used by any stage.
# Queue ibgpu.q -l gpu=1 exactly (never ibamd.q, never h_vmem). qg-env through scripts/env.sh.
# Exit: 0 every stage OK / done earlier; 1 a stage FAILED; 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_training.sh
DRY_RUN=0; WIDTH=4; EPOCHS=300; GCH=0; PER_STEP=8; P_HIST=0.6; WORKERS="${NSLOTS:-1}"; LIMIT=""; VCONV=transport_speed; SEED=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --width) WIDTH="$2"; shift ;;  --epochs) EPOCHS="$2"; shift ;;  --global-ch) GCH=1 ;;  --per-step) PER_STEP="$2"; shift ;;
    --p-hist) P_HIST="$2"; shift ;;  --workers) WORKERS="$2"; shift ;;  --limit) LIMIT="$2"; shift ;;
    --velocity-convention) VCONV="$2"; shift ;;  --seed) SEED="$2"; shift ;;
    -h|--help) sed -n '9,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac; shift
done
die() { echo "ERROR: $*" >&2; exit 2; }
# ------------------------------------------------------------------ bundle root (as scripts/submit_nn2_fullT_v2.sh, ebf74d3c)
if [ "$DRY_RUN" = 1 ]; then
  BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"; JID=JOBID
else
  [ -n "${JOB_ID:-}" ] || die "this is a job script. Submit it from the bundle root:  qsub scripts/$ME   (or bash scripts/$ME --dry-run)"
  BUNDLE=""; BSRC=""
  _so="${SGE_STDOUT_PATH:-}"; [ -z "$_so" ] || [ -d "$_so" ] || _so="$(dirname "$_so")"
  for _c in "SGE_O_WORKDIR|${SGE_O_WORKDIR:-}" "PWD|${PWD:-}" "dirname SGE_STDOUT_PATH|$_so" \
            "hard path|/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator"; do
    _p="${_c#*|}"
    if [ -n "$_p" ] && [ -f "$_p/scripts/$ME" ]; then BUNDLE="$(cd "$_p" && pwd)"; BSRC="${_c%%|*}"; break; fi
  done
  [ -n "$BUNDLE" ] || die "bundle root not found (no scripts/$ME under SGE_O_WORKDIR=${SGE_O_WORKDIR:-<unset>} PWD=${PWD:-<unset>} SGE_STDOUT_PATH=${SGE_STDOUT_PATH:-<unset>} or the hard path)"
  echo "bundle root: $BUNDLE  (from $BSRC)"; JID="$JOB_ID"
  cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy scripts/$ME (edited after submission?)"
fi
py_env() {   # the stage environment (subshell): env.sh (job) or the PATH python (dry run)
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
  VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
  if [ "$DRY_RUN" != 1 ]; then export VENV; source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1 || exit 2; fi
  cd "$BUNDLE" || exit 2
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 HOI_MODELS="$BUNDLE/models" HOI_DATA="$BUNDLE/data"
  PY="${PYTHON:-$VENV/bin/python}"
  if ! command -v "$PY" >/dev/null 2>&1; then PY=""; for c in python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done; fi
}
# ------------------------------------------------------------------ options -> versions, guards
[[ "$WIDTH" =~ ^[0-9]+$ && "$EPOCHS" =~ ^[0-9]+$ && "$SEED" =~ ^[0-9]+$ && "$PER_STEP" =~ ^[0-9]+$ && "$WORKERS" =~ ^[0-9]+$ ]] || die "--width / --epochs / --seed / --per-step / --workers: integers"
[ -z "$LIMIT" ] || [[ "$LIMIT" =~ ^[0-9]+$ ]] || die "--limit $LIMIT"
case "$VCONV" in transport_speed|prescribed_only) ;; *) die "--velocity-convention $VCONV: transport_speed | prescribed_only" ;; esac
G=""; [ "$GCH" = 1 ] && G=_g
VA="nn2_A_sampled_w${WIDTH}${G}"; VB="nn2_B_sampled_w${WIDTH}${G}"
for v in "$VA" "$VB"; do case "$v" in n2_v3|n2_v3_loop1|n3_v3) die "version $v is a production net folder" ;; esac; done
TREE=NN2_training_variants; TR="$BUNDLE/data/training"
RESUME="$TR/json/$TREE/resume_${VA}__${VB}.txt"
OPTS="width=$WIDTH epochs=$EPOCHS global_ch=$GCH per_step=$PER_STEP p_hist=$P_HIST limit=${LIMIT:-all} velocity_convention=$VCONV seed=$SEED"
if [ -f "$RESUME" ]; then
  RECDATE="$(sed -n 's/^records_date=//p' "$RESUME")"; STAMP="$(sed -n 's/^run_stamp=//p' "$RESUME")"; OLDOPTS="$(sed -n 's/^options=//p' "$RESUME")"
  [ -n "$RECDATE" ] && [ -n "$STAMP" ] || die "$RESUME is incomplete"
  [ "$OLDOPTS" = "$OPTS" ] || die "resume file $RESUME was written with other options ($OLDOPTS); this job: $OPTS"
  RESUMING=1
else
  RECDATE="$(date -u +%Y-%m-%d)"; STAMP="$(date -u +%Y-%m-%d_%H%M)"; RESUMING=0
fi
REC="$TR/records/$TREE/sampled_$RECDATE"; LOGD="$TR/log/$TREE/job_$JID"
outdir() { echo "$TR/$1/$TREE/$2/run_$STAMP"; }     # <type> <version>
CR=$'\r'; grep -qU "$CR" "$0" && die "CRLF line endings in $0"
miss=""
for f in stepmap features sample inloop train evaluate report __init__; do
  f="$BUNDLE/HighOrderIntegration/ml/nn2/$f.py"; [ -f "$f" ] || miss="$miss $f"; [ -f "$f" ] && grep -qU "$CR" "$f" && die "CRLF line endings in $f"
done
[ "$DRY_RUN" = 1 ] || [ -f "$BUNDLE/scripts/env.sh" ] || miss="$miss scripts/env.sh"
[ -z "$miss" ] || die "missing:$miss"
IG="$( (py_env; "$PY" -c 'import importlib
for m in ("stepmap", "features", "sample", "inloop", "train", "evaluate", "report"): importlib.import_module("HighOrderIntegration.ml.nn2." + m)
from HighOrderIntegration.integrators.sanaa import rhem3 as R
assert hasattr(R, "_nn2_load"), "rhem3 has no NN2 branch"
print("import gate OK; rhem3 default rules", R.RULES_DEFAULT)'; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$IG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "import gate FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | tail -8)"
printf '%s\n' "$IG" | grep -v '^rc='
for sp in train val; do [ "$DRY_RUN" = 1 ] || [ -d "$BUNDLE/data/$sp" ] || die "base records $BUNDLE/data/$sp missing (python -m HighOrderIntegration.ml.training.datasets generate $sp)"; done
model_done() { [ -f "$BUNDLE/models/$1/weights.pkl" ] && [ -f "$BUNDLE/models/$1/manifest.json" ]; }
for v in "$VA" "$VB"; do
  if [ -e "$BUNDLE/models/$v" ] && ! model_done "$v"; then die "models/$v exists without a complete trained model (weights.pkl + manifest.json): move it aside, nothing is overwritten"; fi
  if model_done "$v"; then grep -q '"kind": "nn2"' "$BUNDLE/models/$v/manifest.json" || die "models/$v is not an nn2 model"
                            grep -q "\"velocity_convention\": \"$VCONV\"" "$BUNDLE/models/$v/manifest.json" || die "models/$v was trained with another velocity convention"; fi
done
# ------------------------------------------------------------------ plan
LIM="${LIMIT:+ --limit $LIMIT}"; GFL=""; [ "$GCH" = 1 ] && GFL=" --global-ch"
C1T="-m HighOrderIntegration.ml.nn2.sample generate train --per-step $PER_STEP --p-hist $P_HIST --workers $WORKERS --seed $SEED --velocity-convention $VCONV --out-root $REC$LIM"
C1V="-m HighOrderIntegration.ml.nn2.sample generate val --per-step $PER_STEP --p-hist $P_HIST --workers $WORKERS --seed $SEED --velocity-convention $VCONV --out-root $REC$LIM"
ctrain() { echo "-m HighOrderIntegration.ml.nn2.train $1 --design $2 --sources sampled:train --val sampled:val --width $WIDTH --epochs $EPOCHS --seed $SEED$GFL --sampled-root $REC --out-dir $LOGD/stage_$1"; }
C4="-m HighOrderIntegration.ml.nn2.evaluate $VA $VB --records sampled:val --sampled-root $REC --model-out $VA=$LOGD/stage_eval_$VA --model-out $VB=$LOGD/stage_eval_$VB"
st() { if [ "$1" = 1 ]; then echo "DONE-EARLIER"; else echo "to run"; fi; }
ev_done() { [ -f "$(outdir json "$1")/evaluation_sampled_val.json" ]; }
echo "NN2 training job: versions $VA (design A) and $VB (design B); $OPTS"
echo "NOTE: ml/nn2 is pure numpy (CPU). This job holds a GPU (ibgpu.q, gpu=1) but no stage uses it."
[ "$RESUMING" = 1 ] && echo "RESUME: $RESUME (records sampled_$RECDATE, run_$STAMP)" || echo "first job: records sampled_$RECDATE, run_$STAMP (resume file written at start)"
echo "stages:"
echo "  1 generate  python $C1T"; echo "              python $C1V   (settings with meta.json are kept)"
echo "  2 train A   [$(st "$(model_done "$VA" && echo 1)")] python $(ctrain "$VA" A)"
echo "  3 train B   [$(st "$(model_done "$VB" && echo 1)")] python $(ctrain "$VB" B)"
echo "  4 evaluate  [$(st "$(ev_done "$VA" && ev_done "$VB" && echo 1)")] python $C4"
echo "output folders:"
echo "  models:  $BUNDLE/models/$VA/   $BUNDLE/models/$VB/"
echo "  records: $REC/{train,val}/"
for t in csv png json; do for v in "$VA" "$VB"; do echo "  $t:  $(outdir "$t" "$v")/"; done; done
echo "  log:     $LOGD/"
echo "  resume:  $RESUME"
if [ "$DRY_RUN" = 1 ]; then echo "DRY RUN: READY (nothing ran)"; exit 0; fi
# ------------------------------------------------------------------ run
mkdir -p "$REC" "$LOGD" "$(dirname "$RESUME")" || die "cannot create the output folders"
[ "$RESUMING" = 1 ] || printf 'records_date=%s\nrun_stamp=%s\noptions=%s\nfirst_job=%s\n' "$RECDATE" "$STAMP" "$OPTS" "$JID" > "$RESUME"
{ echo "job $JID  host $(hostname)  utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  [ -f "$BUNDLE/DEPLOYED_COMMIT.txt" ] && echo "deployed commit: $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")" || echo "deployed commit: <no DEPLOYED_COMMIT.txt>"
  (cd "$BUNDLE" && sha256sum HighOrderIntegration/ml/nn2/*.py HighOrderIntegration/integrators/sanaa/rhem3.py HighOrderIntegration/benchmark/group.py "scripts/$ME")
} > "$LOGD/provenance.txt"
place() {   # $1 = staging dir, $2 = version: csv / png / json into the type-first run folders
  local t f; for t in csv png json; do
    ls "$1"/*."$t" >/dev/null 2>&1 || continue; mkdir -p "$(outdir "$t" "$2")"
    for f in "$1"/*."$t"; do mv -f "$f" "$(outdir "$t" "$2")/" || return 1; done
  done
}
RC=0; S1=OK; S2=OK; S3=OK; S4=OK
pyrun() { local log="$1"; shift; ( py_env; "$PY" "$@" ) 2>&1 | tee -a "$LOGD/$log"; return "${PIPESTATUS[0]}"; }
echo "== stage 1 generate"; pyrun stage1_generate.log $C1T && pyrun stage1_generate.log $C1V || { S1=FAILED; RC=1; }
if [ "$S1" = OK ]; then
  for pair in "$VA:A:S2" "$VB:B:S3"; do
    v="${pair%%:*}"; d="${pair#*:}"; d="${d%%:*}"; var="${pair##*:}"
    if model_done "$v"; then eval "$var=DONE-EARLIER"; continue; fi
    echo "== stage train $d ($v)"; mkdir -p "$LOGD/stage_$v"
    if pyrun "stage_train_$v.log" $(ctrain "$v" "$d") && place "$LOGD/stage_$v" "$v"; then :; else eval "$var=FAILED"; RC=1; fi
  done
else S2=SKIPPED; S3=SKIPPED; fi
if [ "$RC" = 0 ]; then
  if ev_done "$VA" && ev_done "$VB"; then S4=DONE-EARLIER
  else
    echo "== stage 4 evaluate"
    if pyrun stage4_evaluate.log $C4 && place "$LOGD/stage_eval_$VA" "$VA" && place "$LOGD/stage_eval_$VB" "$VB"; then :; else S4=FAILED; RC=1; fi
  fi
else S4=SKIPPED; fi
{ echo "STAGES: generate $S1, train A $S2, train B $S3, evaluate $S4"
  echo "OUTPUTS:"; echo "  $BUNDLE/models/$VA"; echo "  $BUNDLE/models/$VB"; echo "  $REC  ($(find "$REC" -name meta.json 2>/dev/null | wc -l) setting folders)"
  for t in csv png json; do for v in "$VA" "$VB"; do o="$(outdir "$t" "$v")"; [ -d "$o" ] && echo "  $o  ($(ls "$o" | wc -l) files)"; done; done
  echo "  $LOGD"; echo "exit $RC"; } | tee "$LOGD/outputs.txt"
exit $RC
