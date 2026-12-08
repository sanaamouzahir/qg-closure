#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_training
#$ -q ib.q
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_training.sh -- ONE mseas SGE job (Sanaa 24 Oct): the NN2 correction-network training package (ml/nn2),
#   stage 1 generate : trajectory-independent records from the v3 base records D/data/<GEN>/{train,val} (ml/nn2/sample.py),
#                      shared by design A and design B (--workers = NSLOTS: the only parallel stage)
#   stage 2 train A  : design A (fixed map: the net sees the point only)            -> model version nn2_A_sampled_w<width>[_g]
#   stage 3 train B  : design B (A + the secant of the previous applied update)     -> model version nn2_B_sampled_w<width>[_g]
#   stage 4 evaluate : both versions on the validation records, epsilon per q band / family / error mode / history + A vs B table
# In-loop records (variant 1) are NOT part of this job.
# FIX 26 Oct (job 1903876 exit 1 after 41 h): a base setting folder without records.npz (a finished base run with 0 step records,
#   by design no records.npz) raised FileNotFoundError in a Pool worker; Pool.starmap dropped the rest of that chunk and raised
#   only after every chunk had finished. Now: stage 0 PREFLIGHT classifies every base setting folder the job needs (ok /
#   source_empty = counted skip / base_missing) and refuses (exit 2, job and dry run) when base_missing > --max-missing-frac;
#   stage 1 records every source_empty / base_missing / error per setting and continues, and fails (exit 1) at the END of a split
#   only above the limit (summary json in the job log). Thread caps OMP/MKL/OPENBLAS/NUMEXPR = 1 exported for the whole job.
# FIX2 26 Oct (job 1904080: 2 F6 settings raised 'array must not contain infs or NaNs'): a diverging exact-root / sampled iterate
#   (both back-ends) or a non-finite base state is a counted per-step skip; unexpected errors pass up to 0.5 % of a split (listed).
# FIX3 26 Oct (job 1904085: train A and B SIGKILLed, maxvmem 1.93 TB of 2 TB): io/records.read_records kept one full copy of
#   every array per record (memory n x data); fixed. Training is now STREAMED: stage S writes memory-mapped float32 shards
#   (ml/nn2/shards.py, one pass, resumable, reused when COMPLETE with a matching plan sha), train A and train B run AT THE SAME
#   TIME from the shards (ml/nn2/stream.py: bounded RAM, data-parallel workers, low-q families F1/F2 capped per epoch,
#   checkpoint every epoch, memory guard), evaluate streams the validation shards. Stage 1 is skipped when every setting is written.
# BUNDLE: the zip unpacks into its OWN folder inside the main bundle root D (D/HOI_nn2_training_fix3_20261026/), so the main bundle's
#   code (and any job running from it) is never touched and the main manifest guards never see these files. This bundle does NOT
#   source D/scripts/env.sh (it would cd to D and import D's package); it sets the same environment itself and checks it against
#   env.sh. Reads: D/data/<GEN>/{train,val} (base records), D/scripts/env.sh (check only). Writes: D/models/<new versions>,
#   D/data/training/... (tree below). Nothing else.
# Submit from this bundle folder (bash or csh, the same line):   qsub -cwd scripts/submit_nn2_training.sh [options]
# Resume after a kill / time-out:   the SAME line again: finished stages are kept (records with meta.json, trained versions,
#                                   written evaluations); the dates of the first job are reused (resume file below). The
#                                   resume identity is the options line only (not the code manifest), so this fixed bundle
#                                   reuses the records of job 1903876 (same options); each resuming job appends a resumed_job=
#                                   line (job, commit, manifest sha) to the resume file.
# Plan + every output folder + every guard, nothing runs:   bash scripts/submit_nn2_training.sh --dry-run [options]
# Options: --width 4  --epochs 300  --global-ch  --per-step 8  --p-hist 0.6  --workers N (default NSLOTS, else 1)
#          --limit K (pilot: first K settings per split)  --velocity-convention transport_speed|prescribed_only (default
#          transport_speed, Sanaa 24 Oct)  --seed 0  --base-data DIR (default D/data/Step1_NoML_Step2_NNcorrection_Step3_NNest)
#          --max-missing-frac 0.01 (base_missing settings allowed per split; NOT part of the resume options)
#          --families F3,F4,F5,F6  --val-families F3,F4,F5,F6 (26 Oct, approved: F1/F2 already have plenty of samples; a
#          DELIBERATE family filter of stage 1 recorded in the summary json + resume line, NOT part of the resume options;
#          settings already written for other families are kept and still used by training; 'all' = no filter).
#          Order inside stage 1: F4, F3, F6, F5 (Picard passes per step, highest first), then the val split.
# GUARDS (job and dry run; any failure = exit 2 before anything runs): per-file manifest scripts/nn2_training_manifest.sha256
#   (built at packaging from the unpacked zip) matches; every package .py on disk is listed; no CRLF; no models/ in this bundle;
#   the bundle sits in its own folder of D; D/scripts/env.sh sets banded/banded/banded/1/1/1; import gate (syntax pass for the
#   mseas python 3.11 + every module); base records present; versions are new names (n2_v3, n2_v3_loop1, n3_v3 refused);
#   spooled job script == bundle copy (job only).
# OUTPUT TREE (new folders only; models/n2_v3, n2_v3_loop1, n3_v3 are never touched), all under D:
#   models/<version>/{weights.pkl, manifest.json}                                                     the trained nets
#   data/training/records/NN2_training_variants/sampled_<date>/{train,val}/<family>/<run_label>/     records (A and B share)
#   data/training/csv/NN2_training_variants/<version>/run_<date>_<HHMM>/   training_curve.csv, validation_epsilon.csv,
#                                                                         evaluation_sampled_val.csv, comparison_sampled_val.csv
#   data/training/png/NN2_training_variants/<version>/run_<date>_<HHMM>/   training_curve.png
#   data/training/json/NN2_training_variants/<version>/run_<date>_<HHMM>/  validation_epsilon.json, evaluation_sampled_val.json
#   data/training/log/NN2_training_variants/job_<id>/                       job log per stage, provenance.txt, outputs.txt
#   data/training/json/NN2_training_variants/resume_<versionA>__<versionB>.txt   the dates + options of the first job (resume)
# COMPUTE: ml/nn2 is pure numpy (CPU). Queue ib.q, -pe smp 16 (never ibamd.q, never h_vmem, no GPU). qg-env venv.
# Exit: 0 every stage OK / done earlier; 1 a stage FAILED; 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_training.sh
STEPMAP_BACKEND=Banded            # = ml/nn2/sample.STEPMAP_BACKEND (26 Oct, approved; job 1903876 used KrylovRational); the import gate checks it
BNAME=HOI_nn2_training_fix3_20261026
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_training_manifest.sha256
GEN=Step1_NoML_Step2_NNcorrection_Step3_NNest
DRY_RUN=0; WIDTH=4; EPOCHS=300; GCH=0; PER_STEP=8; P_HIST=0.6; WORKERS="${NSLOTS:-1}"; LIMIT=""; VCONV=transport_speed; SEED=0; BASE_DATA=""; MAXMISS=0.01; FAMS=F3,F4,F5,F6; VFAMS=F3,F4,F5,F6
TWORK=""; COMPUTE=float32; LOWQ=F1,F2; LOWQCAP=mean_high; BATCH=32; MEMFRAC=0.5; SEQTRAIN=0
# thread caps for the WHOLE job (every python and every Pool worker inherits them): pure-numpy workers, one thread each
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --width) WIDTH="$2"; shift ;;  --epochs) EPOCHS="$2"; shift ;;  --global-ch) GCH=1 ;;  --per-step) PER_STEP="$2"; shift ;;
    --p-hist) P_HIST="$2"; shift ;;  --workers) WORKERS="$2"; shift ;;  --limit) LIMIT="$2"; shift ;;
    --velocity-convention) VCONV="$2"; shift ;;  --seed) SEED="$2"; shift ;;  --base-data) BASE_DATA="$2"; shift ;;
    --max-missing-frac) MAXMISS="$2"; shift ;;  --families) FAMS="$2"; shift ;;  --val-families) VFAMS="$2"; shift ;;
    --train-workers) TWORK="$2"; shift ;;  --compute) COMPUTE="$2"; shift ;;  --low-q-families) LOWQ="$2"; shift ;;
    --low-q-cap) LOWQCAP="$2"; shift ;;  --batch) BATCH="$2"; shift ;;  --mem-frac) MEMFRAC="$2"; shift ;;  --sequential-train) SEQTRAIN=1 ;;
    -h|--help) sed -n '9,64p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac; shift
done
die() { echo "ERROR: $*" >&2; exit 2; }
# ------------------------------------------------------------------ bundle root: the first candidate that holds this script
if [ "$DRY_RUN" != 1 ]; then
  [ -n "${JOB_ID:-}" ] || die "this is a job script. Submit it from the bundle folder:  qsub -cwd scripts/$ME   (or bash scripts/$ME --dry-run)"
  JID="$JOB_ID"
else JID=JOBID; fi
BUNDLE=""; BSRC=""
_so="${SGE_STDOUT_PATH:-}"; [ -z "$_so" ] || [ -d "$_so" ] || _so="$(dirname "$_so")"
_sd="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"
for _c in "SGE_O_WORKDIR|${SGE_O_WORKDIR:-}" "PWD|${PWD:-}" "dirname SGE_STDOUT_PATH|$_so" "script folder|$_sd" "hard path|$HARD_D/$BNAME"; do
  _p="${_c#*|}"
  if [ -n "$_p" ] && [ -f "$_p/scripts/$ME" ]; then BUNDLE="$(cd "$_p" && pwd)"; BSRC="${_c%%|*}"; break; fi
done
[ -n "$BUNDLE" ] || die "bundle root not found (no scripts/$ME under SGE_O_WORKDIR=${SGE_O_WORKDIR:-<unset>} PWD=${PWD:-<unset>} SGE_STDOUT_PATH=${SGE_STDOUT_PATH:-<unset>} $_sd $HARD_D/$BNAME)"
echo "bundle root: $BUNDLE  (from $BSRC)"
D="$(cd "$BUNDLE/.." && pwd)"                  # the main bundle root (base records, env.sh, models/, the output tree)
case "$BUNDLE" in "$D/HighOrderIntegration"|"$D") die "this bundle must sit in its own folder inside the main bundle root (found $BUNDLE)";; esac
echo "main bundle root: $D"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
DATA="${BASE_DATA:-$D/data/$GEN}"
# ------------------------------------------------------------------ guards: this bundle's files
CR=$'\r'
[ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
MANIFEST="$BUNDLE/$MANIFEST_REL"
[ -f "$MANIFEST" ] || die "missing $MANIFEST"
grep -qU "$CR" "$0" && die "CRLF line endings in $0"
grep -qU "$CR" "$MANIFEST" && die "CRLF line endings in $MANIFEST"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$MANIFEST")"
crlf=""
while IFS= read -r f; do case "$f" in *.py|*.sh|*.json|*.txt|*.csv|*.md) [ -f "$BUNDLE/$f" ] && grep -qU "$CR" "$BUNDLE/$f" && crlf="$crlf $f" ;; esac; done <<< "$LISTED"
[ -z "$crlf" ] || die "CRLF line endings in:$crlf"
mbad="$(cd "$BUNDLE" && LC_ALL=C sha256sum -c "$MANIFEST" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "bundle files do not match $MANIFEST_REL (stale or mixed deploy; nothing runs):
$mbad"
extra="$(cd "$BUNDLE" && LC_ALL=C comm -23 <(find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort) \
                                  <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -40)"
[ -z "$extra" ] || die "package .py files NOT in $MANIFEST_REL (stale extra modules):
$extra"
for f in "scripts/$ME" DEPLOYED_COMMIT.txt HighOrderIntegration/integrators/sanaa/rhem3.py HighOrderIntegration/benchmark/group.py \
         HighOrderIntegration/paths.py; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
for m in stepmap features sample inloop train evaluate report shards stream fastnet __init__; do
  printf '%s\n' "$LISTED" | grep -qxF "HighOrderIntegration/ml/nn2/$m.py" || die "HighOrderIntegration/ml/nn2/$m.py is not in $MANIFEST_REL"
done
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy scripts/$ME (edited after submission?)"
[ -d "$BUNDLE/models" ] && die "this bundle holds a models/ folder: refused (the nets are written to $D/models only)"
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
COMMIT="$(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"
# ------------------------------------------------------------------ guards: main bundle (env.sh check only, base records)
[ -f "$D/scripts/env.sh" ] || die "missing $D/scripts/env.sh (the main bundle's environment, checked against this script's)"
ENVCHK="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "$HOI_BACKEND $HOI_EXPECT_BACKEND $HOI_DATA_BACKEND $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS" ) 2>/dev/null | tail -1)"
[ "$ENVCHK" = "banded banded banded 1 1 1" ] || die "the main bundle's scripts/env.sh now sets '$ENVCHK' (expected 'banded banded banded 1 1 1'): update this script first"
nset() { find "$DATA/$1" -mindepth 3 -maxdepth 3 -name meta.json 2>/dev/null | wc -l | tr -d ' '; }
for sp in train val; do
  [ -d "$DATA/$sp" ] || die "base records $DATA/$sp missing (the v3 base round: scripts/submit_${GEN}_data.sh; or give --base-data DIR)"
  [ "$(nset "$sp")" -gt 0 ] || die "base records $DATA/$sp hold no <family>/<run>/meta.json"
done
py_env() {   # the stage environment (subshell): qg-env + the env.sh values, THIS bundle's package
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || { echo "no venv: $VENV/bin/activate"; exit 2; }; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_DATA="$DATA" HOI_MODELS="$D/models" HOI_RESULTS="$LOGD/results"
  export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_DATA_BACKEND=banded
  export HOI_GIT_HASH="$COMMIT"; export HOI_EXPECT_GIT="$HOI_GIT_HASH"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
  if [ "$DRY_RUN" = 1 ] && ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    PY=""; for c in "$VENV/bin/python3" python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
}
# ------------------------------------------------------------------ options -> versions, guards
[[ "$WIDTH" =~ ^[0-9]+$ && "$EPOCHS" =~ ^[0-9]+$ && "$SEED" =~ ^[0-9]+$ && "$PER_STEP" =~ ^[0-9]+$ && "$WORKERS" =~ ^[0-9]+$ ]] || die "--width / --epochs / --seed / --per-step / --workers: integers"
[ -z "$LIMIT" ] || [[ "$LIMIT" =~ ^[0-9]+$ ]] || die "--limit $LIMIT"
[[ "$MAXMISS" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || die "--max-missing-frac $MAXMISS: a fraction in [0, 1]"
for _f in FAMS VFAMS; do [[ "${!_f}" =~ ^(all|F[0-9]+(,F[0-9]+)*)$ ]] || die "--families / --val-families ${!_f}: all | F<n>[,F<n>...]"; done
famflag() { [ "$1" = all ] || echo " --families $1"; }; FFT="$(famflag "$FAMS")"; FFV="$(famflag "$VFAMS")"
case "$VCONV" in transport_speed|prescribed_only) ;; *) die "--velocity-convention $VCONV: transport_speed | prescribed_only" ;; esac
G=""; [ "$GCH" = 1 ] && G=_g
VA="nn2_A_sampled_w${WIDTH}${G}"; VB="nn2_B_sampled_w${WIDTH}${G}"
for v in "$VA" "$VB"; do case "$v" in n2_v3|n2_v3_loop1|n3_v3) die "version $v is a production net folder" ;; esac; done
TREE=NN2_training_variants; TR="$D/data/training"
RESUME="$TR/json/$TREE/resume_${VA}__${VB}.txt"
OPTS="width=$WIDTH epochs=$EPOCHS global_ch=$GCH per_step=$PER_STEP p_hist=$P_HIST limit=${LIMIT:-all} velocity_convention=$VCONV seed=$SEED base_data=$DATA"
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
IG="$( (py_env; export HOI_PY_TARGET=3.11 HOI_STEPMAP_EXPECT="$STEPMAP_BACKEND"; "$PY" -m HighOrderIntegration.benchmark.import_gate $([ "$DRY_RUN" = 1 ] && echo --torch-optional) \
       && "$PY" -c 'import importlib, sys, os
for m in sys.argv[1:]: importlib.import_module("HighOrderIntegration.ml.nn2." + m)
from HighOrderIntegration import paths
from HighOrderIntegration.integrators.sanaa import rhem3 as R
from HighOrderIntegration.ml.nn2 import sample as SM
assert hasattr(R, "_nn2_load"), "rhem3 has no NN2 branch"
assert SM.STEPMAP_BACKEND.__name__ == os.environ["HOI_STEPMAP_EXPECT"], "sample.STEPMAP_BACKEND is %s, the job script says %s" % (SM.STEPMAP_BACKEND.__name__, os.environ["HOI_STEPMAP_EXPECT"])
print("nn2 modules import OK; rhem3 default rules", R.RULES_DEFAULT, "; step-map back-end", SM.STEPMAP_BACKEND.__name__, "; paths.DATA", paths.DATA, "; paths.MODELS", paths.MODELS)' \
         stepmap features sample inloop train evaluate report shards stream fastnet; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$IG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "import gate FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | grep -iv '^warning' | tail -12)"
printf '%s\n' "$IG" | grep -v '^rc=' | tail -3
# ------------------------------------------------------------------ stage 0 preflight: every base setting folder the job needs
PF=""; PFRC=0
for sp in train val; do
  ff="$FFT"; [ "$sp" = val ] && ff="$FFV"
  out="$( (py_env; "$PY" -m HighOrderIntegration.ml.nn2.sample preflight "$sp" --max-missing-frac "$MAXMISS"$LIM$ff; echo "rc=$?") 2>&1 | tr -d '\r')"
  PF="$PF$(printf '%s\n' "$out" | grep -v '^rc=')
"; [ "$(printf '%s\n' "$out" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || PFRC=1
done
printf '%s' "$PF"
[ "$PFRC" = 0 ] || die "preflight REFUSED: base_missing above --max-missing-frac $MAXMISS in a split (listed above; nothing runs)"
model_done() { [ -f "$D/models/$1/weights.pkl" ] && [ -f "$D/models/$1/manifest.json" ]; }
for v in "$VA" "$VB"; do
  if [ -e "$D/models/$v" ] && ! model_done "$v"; then die "$D/models/$v exists without a complete trained model (weights.pkl + manifest.json): move it aside, nothing is overwritten"; fi
  if model_done "$v"; then grep -q '"kind": "nn2"' "$D/models/$v/manifest.json" || die "$D/models/$v is not an nn2 model"
                            grep -q "\"velocity_convention\": \"$VCONV\"" "$D/models/$v/manifest.json" || die "$D/models/$v was trained with another velocity convention"; fi
done
# ------------------------------------------------------------------ plan
LIM="${LIMIT:+ --limit $LIMIT}"; GFL=""; [ "$GCH" = 1 ] && GFL=" --global-ch"
C1T="-m HighOrderIntegration.ml.nn2.sample generate train --per-step $PER_STEP --p-hist $P_HIST --workers $WORKERS --seed $SEED --velocity-convention $VCONV --out-root $REC$LIM --max-missing-frac $MAXMISS$FFT --summary $LOGD/generate_summary_train.json"
C1V="-m HighOrderIntegration.ml.nn2.sample generate val --per-step $PER_STEP --p-hist $P_HIST --workers $WORKERS --seed $SEED --velocity-convention $VCONV --out-root $REC$LIM --max-missing-frac $MAXMISS$FFV --summary $LOGD/generate_summary_val.json"
SHR="$TR/records/$TREE/shards_$RECDATE"; CKD="$TR/records/$TREE/checkpoints_$STAMP"
[ -n "$TWORK" ] || { if [ "$SEQTRAIN" = 1 ]; then TWORK="$WORKERS"; else TWORK=$(( WORKERS / 2 )); fi; [ "$TWORK" -ge 1 ] || TWORK=1; }
[[ "$TWORK" =~ ^[0-9]+$ && "$BATCH" =~ ^[0-9]+$ ]] || die "--train-workers / --batch: integers"
case "$COMPUTE" in float32|float64) ;; *) die "--compute $COMPUTE: float32 | float64" ;; esac
CS0T="-m HighOrderIntegration.ml.nn2.sample status train --out-root $REC$LIM$FFT"; CS0V="-m HighOrderIntegration.ml.nn2.sample status val --out-root $REC$LIM$FFV"
CSHT="-m HighOrderIntegration.ml.nn2.shards build train --sampled-root $REC --out $SHR --workers $WORKERS --seed $SEED$GFL"
CSHV="-m HighOrderIntegration.ml.nn2.shards build val --sampled-root $REC --out $SHR --workers $WORKERS --seed $SEED$GFL"
ctrain() { echo "-m HighOrderIntegration.ml.nn2.train $1 --design $2 --shards $SHR --width $WIDTH --epochs $EPOCHS --seed $SEED$GFL --train-workers $TWORK --compute $COMPUTE --low-q-families $LOWQ --low-q-cap $LOWQCAP --batch $BATCH --mem-frac $MEMFRAC --checkpoint $CKD/$1.pkl --out-dir $LOGD/stage_$1"; }
C4="-m HighOrderIntegration.ml.nn2.evaluate $VA $VB --records sampled:val --shards $SHR --workers $WORKERS --model-out $VA=$LOGD/stage_eval_$VA --model-out $VB=$LOGD/stage_eval_$VB"
st() { if [ "$1" = 1 ]; then echo "DONE-EARLIER"; else echo "to run"; fi; }
ev_done() { [ -f "$(outdir json "$1")/evaluation_sampled_val.json" ]; }
echo "=================================================================="
echo "NN2 training job $JID: versions $VA (design A) and $VB (design B)"
echo "  options  : $OPTS"
echo "  bundle   : $BUNDLE   commit $COMMIT"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF, no models/ here, env.sh OK"
echo "  queue    : ib.q, -pe smp 16 (NSLOTS=${NSLOTS:-unset}; generate --workers $WORKERS); pure numpy, no GPU"
echo "  step map : $STEPMAP_BACKEND back-end (settings sampled before 26 Oct by job 1903876: KrylovRational; kept on resume)"
echo "  threads  : OMP_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$MKL_NUM_THREADS OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS=$NUMEXPR_NUM_THREADS (every worker)"
echo "  families : stage 1 train $FAMS, val $VFAMS (deliberate filter; order F4, F3, F6, F5 by Picard passes per step, highest first; settings already written for other families are kept and used by training)"
echo "  missing  : base_missing allowed per split <= $MAXMISS of its settings (preflight above; stage 1 re-checks at the end of each split)"
echo "  base data: $DATA/train ($(nset train) settings), $DATA/val ($(nset val) settings)   (read only)"
[ "$RESUMING" = 1 ] && echo "  RESUME   : $RESUME (records sampled_$RECDATE, run_$STAMP; $(find "$REC" -mindepth 4 -maxdepth 4 -name meta.json 2>/dev/null | wc -l | tr -d ' ') setting folders with meta.json reused)" || echo "  first job: records sampled_$RECDATE, run_$STAMP (resume file written at start)"
echo "stages (python = qg-env, cwd $BUNDLE):"
echo "  1 generate  python $C1T"; echo "              python $C1V   (settings with meta.json are kept)"
echo "              SKIPPED when every planned setting is written: python $CS0T ; python $CS0V"
echo "  S shards    python $CSHT"; echo "              python $CSHV   (reused when COMPLETE with a matching plan sha)"
echo "  2+3 train A and train B $([ "$SEQTRAIN" = 1 ] && echo 'one after the other' || echo 'AT THE SAME TIME'), $TWORK workers each, compute $COMPUTE, batch $BATCH; low-q families $LOWQ capped per epoch at $LOWQCAP; memory guard $MEMFRAC of node RAM; checkpoint $CKD/<version>.pkl"
echo "  2 train A   [$(st "$(model_done "$VA" && echo 1)")] python $(ctrain "$VA" A)"
echo "  3 train B   [$(st "$(model_done "$VB" && echo 1)")] python $(ctrain "$VB" B)"
echo "  4 evaluate  [$(st "$(ev_done "$VA" && ev_done "$VB" && echo 1)")] python $C4"
echo "output folders:"
echo "  models:  $D/models/$VA/"
echo "           $D/models/$VB/"
echo "  records: $REC/train/"
echo "  shards:  $SHR/{train,val}/n<M>/{X.npy,Y.npy,meta.npz} + plan.json, done.txt, COMPLETE  (float32; train ~ records x M x 11 x 4 B)"
echo "  ckpt:    $CKD/"
echo "           $REC/val/"
for t in csv png json; do for v in "$VA" "$VB"; do printf '  %-9s%s/\n' "$t:" "$(outdir "$t" "$v")"; done; done
echo "  log:     $LOGD/"
echo "  resume:  $RESUME"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then echo "DRY RUN: READY (nothing ran). Submit from $BUNDLE:  qsub -cwd scripts/$ME"; exit 0; fi
# ------------------------------------------------------------------ run
mkdir -p "$REC" "$LOGD" "$(dirname "$RESUME")" || die "cannot create the output folders"
[ "$RESUMING" = 1 ] || printf 'records_date=%s\nrun_stamp=%s\noptions=%s\nfirst_job=%s\nfirst_job_stepmap_backend=%s\nfirst_job_families=train:%s val:%s\n' "$RECDATE" "$STAMP" "$OPTS" "$JID" "$STEPMAP_BACKEND" "$FAMS" "$VFAMS" > "$RESUME"
[ "$RESUMING" = 1 ] && printf 'resumed_job=%s commit=%s manifest_sha256=%s stepmap_backend=%s (settings written earlier keep their own; no stepmap_backend key in their meta.json = KrylovRational, job 1903876) families=train:%s,val:%s (deliberate filter) utc=%s\n' "$JID" "$COMMIT" "$MSHA" "$STEPMAP_BACKEND" "$FAMS" "$VFAMS" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$RESUME"
{ echo "job $JID  host $(hostname)  NSLOTS ${NSLOTS:-unset}  utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "bundle $BUNDLE  deployed commit $COMMIT  manifest $MANIFEST_REL sha256 $MSHA ($MN files)"
  echo "base data $DATA  models $D/models  options $OPTS  max_missing_frac $MAXMISS"
  echo "stepmap_backend $STEPMAP_BACKEND (earlier-job settings without the meta key: KrylovRational)"
  echo "threads OMP $OMP_NUM_THREADS MKL $MKL_NUM_THREADS OPENBLAS $OPENBLAS_NUM_THREADS NUMEXPR $NUMEXPR_NUM_THREADS"
  [ "$RESUMING" = 1 ] && echo "resume: $RESUME (first job $(sed -n 's/^first_job=//p' "$RESUME"))"
  printf '%s' "$PF"
  cp -p "$MANIFEST" "$LOGD/nn2_training_manifest.sha256"
} > "$LOGD/provenance.txt"
place() {   # $1 = staging dir, $2 = version: csv / png / json into the type-first run folders
  local t f; for t in csv png json; do
    ls "$1"/*."$t" >/dev/null 2>&1 || continue; mkdir -p "$(outdir "$t" "$2")"
    for f in "$1"/*."$t"; do mv -f "$f" "$(outdir "$t" "$2")/" || return 1; done
  done
}
RC=0; S1=OK; S2=OK; S3=OK; S4=OK
pyrun() { local log="$1"; shift; ( py_env; "$PY" "$@" ) 2>&1 | tee -a "$LOGD/$log"; return "${PIPESTATUS[0]}"; }
SS=OK
if pyrun stage1_generate.log $CS0T && pyrun stage1_generate.log $CS0V; then S1=DONE-EARLIER; echo "== stage 1 generate: every planned setting already written (skipped)"
else echo "== stage 1 generate $(date -u +%H:%M:%SZ)"; pyrun stage1_generate.log $C1T && pyrun stage1_generate.log $C1V || { S1=FAILED; RC=1; }; fi
if [ "$RC" = 0 ]; then
  echo "== stage S shards $(date -u +%H:%M:%SZ)"; pyrun stageS_shards.log $CSHT && pyrun stageS_shards.log $CSHV || { SS=FAILED; RC=1; }
else SS=SKIPPED; fi
train_one() {   # $1 version, $2 design: writes $LOGD/stage_$1.status
  mkdir -p "$LOGD/stage_$1" "$CKD"; echo "== stage train $2 ($1) $(date -u +%H:%M:%SZ)"
  if pyrun "stage_train_$1.log" $(ctrain "$1" "$2") && place "$LOGD/stage_$1" "$1"; then echo OK > "$LOGD/stage_$1.status"; else echo FAILED > "$LOGD/stage_$1.status"; fi
}
if [ "$RC" = 0 ]; then
  PIDS=""
  for pair in "$VA:A" "$VB:B"; do
    v="${pair%%:*}"; d="${pair##*:}"
    if model_done "$v"; then echo DONE-EARLIER > "$LOGD/stage_$v.status"; continue; fi
    if [ "$SEQTRAIN" = 1 ]; then train_one "$v" "$d"; else train_one "$v" "$d" & PIDS="$PIDS $!"; fi
  done
  for p in $PIDS; do wait "$p"; done
  S2="$(cat "$LOGD/stage_$VA.status" 2>/dev/null || echo FAILED)"; S3="$(cat "$LOGD/stage_$VB.status" 2>/dev/null || echo FAILED)"
  case "$S2$S3" in *FAILED*) RC=1 ;; esac
else S2=SKIPPED; S3=SKIPPED; fi
if [ "$RC" = 0 ]; then
  if ev_done "$VA" && ev_done "$VB"; then S4=DONE-EARLIER
  else
    echo "== stage 4 evaluate $(date -u +%H:%M:%SZ)"
    if pyrun stage4_evaluate.log $C4 && place "$LOGD/stage_eval_$VA" "$VA" && place "$LOGD/stage_eval_$VB" "$VB"; then :; else S4=FAILED; RC=1; fi
  fi
else S4=SKIPPED; fi
{ echo "=================================================================="
  echo "STAGES: generate $S1, shards $SS, train A $S2, train B $S3, evaluate $S4   (job $JID, $(date -u +%Y-%m-%dT%H:%M:%SZ))"
  echo "OUTPUTS:"; for v in "$VA" "$VB"; do if model_done "$v"; then echo "  $D/models/$v"; else echo "  $D/models/$v  (not produced)"; fi; done
  echo "  $REC  ($(find "$REC" -name meta.json 2>/dev/null | wc -l | tr -d ' ') setting folders)"
  for sp in train val; do if [ -f "$SHR/$sp/COMPLETE" ]; then echo "  $SHR/$sp  (COMPLETE)"; else echo "  $SHR/$sp  (not produced)"; fi; done
  for t in csv png json; do for v in "$VA" "$VB"; do o="$(outdir "$t" "$v")"; [ -d "$o" ] && echo "  $o  ($(ls "$o" | wc -l | tr -d ' ') files)"; done; done
  echo "  $LOGD"; echo "  $RESUME"; echo "  code folder (never touch while running): $BUNDLE"; echo "exit $RC"; } | tee "$LOGD/outputs.txt"
exit $RC
