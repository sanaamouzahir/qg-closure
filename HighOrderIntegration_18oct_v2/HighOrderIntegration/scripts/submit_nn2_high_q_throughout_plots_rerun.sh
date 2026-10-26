#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_highq_plots
#$ -q ib.q
#$ -pe smp 8
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_high_q_throughout_plots_rerun.sh -- ONE mseas SGE job (26 Oct 2026): the PLOTS ONLY of the high-q-throughout run
# run_2026-10-26_2001_rules_g6_20261023 (job 1904083). That job ran every simulation, compare, check and q-table stage (122 rows) but
# every plot stage refused the case's side-by-side csv run folder that its own breakdown / q-table stages had just written
# (arm_plots: "run folder exists already, never overwritten"; docs/INCIDENT_LOG.md 2026-10-26). No simulation, no price, no reference.
# WHAT IT DOES, per case: benchmark/high_q_throughout plots (generalisation's plot code, unchanged kinds) on job 1904083's rows / compare
# tables, writing the PNGs + per-arm csv / json into the SAME run folder run_2026-10-26_2001_rules_g6_20261023 (the per-arm png / csv /
# json run folders do not exist yet; one that exists must hold no file). It adopts the side-by-side folder of job 1904083 only after:
#   - R/json/C/job_identity_bundle_a1bbb7c42d47af97.txt (the identity of that run) names run_date 2026-10-26, run_time 2001, the main
#     bundle manifest a1bbb7c4..., and is byte-identical to R/log/C/job_1904083/identity.txt (so job 1904083 wrote this run)
#   - its stage markers show breakdown, row checks and q-tables done and NO plot stage done, for all 7 cases
#   - the side-by-side folder holds only the campaign's own files (cost breakdown, q per rung + thirds, equal error per rung)
# The own files are stashed while the plot code writes and put back byte-identical (sha256 before = after, checked here); the raw rows /
# tables folder of the run is hashed before and after (must be unchanged).
# OUTPUTS (R = D/data/comparators/testing; C = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/high_q_throughout_test_cases):
#   R/{png,csv,json}/C/<case words>/<arm folder>/run_2026-10-26_2001_rules_g6_20261023/<kind>/<group words>/...    (2 arms x 7 cases)
#   R/csv/C/<case words>/all_arms_side_by_side/run_2026-10-26_2001_rules_g6_20261023/   (the plot code's cross-arm tables added; own files kept)
#   R/log/C/job_<id>/ (OUTPUTS.txt: PNG count per (case, arm)); R/csv/C/stage_done/run_2026-10-26_2001_plots_rerun/; identity
#   R/json/C/job_identity_plots_rerun_bundle_<manifest sha 16>.txt
# BUNDLE: own folder D/HOI_nn2_high_q_throughout_plots_rerun_20261026/; D/scripts/env.sh READ in a subshell, never sourced.
# Submit from this bundle folder (bash or csh):   qsub -cwd scripts/submit_nn2_high_q_throughout_plots_rerun.sh
# Every guard + every folder, nothing run:   bash scripts/submit_nn2_high_q_throughout_plots_rerun.sh --dry-run
# Resume: the same line (finished cases skipped by their markers). ib.q, -pe smp 8, qg-env; never ibamd.q, never h_vmem. Wall < 0.5 h.
# Exit: 0 every case OK; 1 a case FAILED or a (case, arm) folder with 0 PNG; 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_high_q_throughout_plots_rerun.sh
BNAME=HOI_nn2_high_q_throughout_plots_rerun_20261026
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_high_q_throughout_plots_rerun_manifest.sha256
REQ_CONV=nofeat_nobk_arith_v1
REQ_RULES=g6_20261023
ORIG_JOB=1904083; ORIG_DATE=2026-10-26; ORIG_TIME=2001
ORIG_MSHA=a1bbb7c42d47af9788cdb0cee76d15afbee708e9d4a654ec37dc0c57698b27f7
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,35p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (only --dry-run)" >&2; exit 2 ;;
  esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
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
[ -n "$BUNDLE" ] || die "bundle root not found (no scripts/$ME under SGE_O_WORKDIR=${SGE_O_WORKDIR:-<unset>} PWD=${PWD:-<unset>} $_sd $HARD_D/$BNAME)"
echo "bundle root: $BUNDLE  (from $BSRC)"
D="$(cd "$BUNDLE/.." && pwd)"
case "$BUNDLE" in "$D/HighOrderIntegration"|"$D") die "this bundle must sit in its own folder inside the main bundle root (found $BUNDLE)";; esac
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
MANIFEST="$BUNDLE/$MANIFEST_REL"
TESTING="$D/data/comparators/testing"
# ------------------------------------------------------------------ guards: this bundle's files
miss=""
for f in "$MANIFEST" "$BUNDLE/DEPLOYED_COMMIT.txt" "$D/scripts/env.sh"; do [ -f "$f" ] || miss="$miss $f"; done
[ -d "$TESTING" ] || miss="$miss $TESTING/"
[ -z "$miss" ] || die "missing:$miss"
CR=$'\r'
[ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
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
for f in "scripts/$ME" DEPLOYED_COMMIT.txt HighOrderIntegration/benchmark/high_q_throughout.py HighOrderIntegration/benchmark/arm_plots.py \
         HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/generalisation.py HighOrderIntegration/ml/training/splits.py; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy scripts/$ME (edited after packaging?)"
[ -d "$BUNDLE/models" ] && die "this bundle holds a models/ folder: refused"
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
COMMIT="$(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"
ENVV="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "$HOI_BACKEND $HOI_EXPECT_BACKEND $HOI_DATA_BACKEND $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS" ) 2>/dev/null | tail -1)"
[ "$ENVV" = "banded banded banded 1 1 1" ] || die "the main bundle's scripts/env.sh now sets '$ENVV' (expected 'banded banded banded 1 1 1'): update this script first"
py_env() {
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || { echo "no venv: $VENV/bin/activate"; exit 2; }; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_MODELS="$D/models" HOI_REF_NOBUILD=1 HOI_RESULTS="$BUNDLE/package_results_scratch"
  export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_DATA_BACKEND=banded HOI_GIT_HASH="$COMMIT" HOI_EXPECT_GIT="$COMMIT"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  if [ -n "${TMPDIR:-}" ]; then export MPLCONFIGDIR="$TMPDIR/mpl"; else export MPLCONFIGDIR="${LOGD:-/tmp}/mpl_cache"; fi
  PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
  if [ "$DRY_RUN" = 1 ] && ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    PY=""; for c in "$VENV/bin/python3" python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
}
pyq() { ( py_env; "$PY" "$@" ) 2>/dev/null | tr -d '\r'; }
gate_rc() { printf '%s\n' "$1" | sed -n 's/^rc=//p' | tail -1; }
HQ=(-m HighOrderIntegration.benchmark.high_q_throughout)
IG="$( (py_env; "$PY" -c 'import importlib, sys
for m in sys.argv[1:]: importlib.import_module(m)
print("plot modules import OK")' HighOrderIntegration.benchmark.high_q_throughout HighOrderIntegration.benchmark.arm_plots HighOrderIntegration.benchmark.arm_tree \
         HighOrderIntegration.benchmark.generalisation; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$IG")" = 0 ] || die "import FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | tail -8)"
OWNF="$(pyq -c 'from HighOrderIntegration.benchmark import high_q_throughout as H; print(" ".join(H.OWN_SIDE_FILES))' | tail -1)"
printf '%s' "$OWNF" | grep -q 'written_by_job.txt' || die "high_q_throughout has no own-folder handling (OWN_SIDE_FILES read as '$OWNF'): wrong package"
C="$(pyq "${HQ[@]}" campaign | tail -1)"
[ "$C" = "Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/high_q_throughout_test_cases" ] || die "campaign read as '$C'"
# ------------------------------------------------------------------ guards: job 1904083's run is the one adopted
RUNF="run_${ORIG_DATE}_${ORIG_TIME}_rules_${REQ_RULES}"
IDF0="$TESTING/json/$C/job_identity_bundle_${ORIG_MSHA:0:16}.txt"; LOG0="$TESTING/log/$C/job_$ORIG_JOB"
DONE0="$TESTING/csv/$C/stage_done/run_${ORIG_DATE}_${ORIG_TIME}"
WR="$TESTING/csv/$C/all_cases_stop_trace_and_raw_runs/$RUNF"
[ -f "$IDF0" ] || die "the identity of the adopted run is missing: $IDF0"
[ -f "$LOG0/identity.txt" ] || die "job $ORIG_JOB's own identity copy is missing: $LOG0/identity.txt"
cmp -s "$IDF0" "$LOG0/identity.txt" || die "$IDF0 differs from $LOG0/identity.txt: run $RUNF was not written by job $ORIG_JOB"
[ "$(sed -n 's/^manifest_sha256 //p' "$IDF0")" = "$ORIG_MSHA" ] || die "$IDF0 names another bundle manifest"
[ "$(sed -n 's/^run_date //p' "$IDF0") $(sed -n 's/^run_time //p' "$IDF0")" = "$ORIG_DATE $ORIG_TIME" ] || die "$IDF0 names another run stamp"
[ "$(sed -n 's/^cost_convention //p' "$IDF0") $(sed -n 's/^scheme_rules //p' "$IDF0")" = "$REQ_CONV $REQ_RULES" ] || die "$IDF0: convention / rules differ"
ARMS0="$(sed -n 's/^arms //p' "$IDF0")"
[ "$(printf '%s' "$ARMS0" | tr ';' '\n' | sed 's/=.*//' | paste -sd, -)" = "base,N2loop_Drate_gate20" ] || die "$IDF0 arms read as '$ARMS0'"
mapfile -t CASES < <(pyq "${HQ[@]}" cases | awk '{print $1}' | grep -E '^[A-Za-z0-9_]+$')
[ "${#CASES[@]}" = 7 ] || die "high_q_throughout cases gave ${#CASES[@]} (expected 7)"
FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS0")"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }
[ -n "$(afolder base)" ] && [ -n "$(afolder N2loop_Drate_gate20)" ] || die "no arm folders: $FOLDERS"
IDF="$TESTING/json/$C/job_identity_plots_rerun_bundle_${MSHA:0:16}.txt"; DONE="$TESTING/csv/$C/stage_done/run_${ORIG_DATE}_${ORIG_TIME}_plots_rerun"
LOGD="$TESTING/log/$C/job_$JID"
bad=""; PLAN=""
for c in "${CASES[@]}"; do
  for m in V VA B Q; do [ -f "$DONE0/${m}_$c.ok" ] || bad="$bad
    $c: job $ORIG_JOB stage ${m}_$c did not finish ($DONE0/${m}_$c.ok missing)"; done
  [ -f "$DONE0/PL_$c.ok" ] && bad="$bad
    $c: job $ORIG_JOB has a plot marker (PL_$c.ok): nothing to redo"
  ls "$WR/$c/csv"/rows_*.csv >/dev/null 2>&1 || bad="$bad
    $c: no rows in $WR/$c/csv"
  SB="$TESTING/csv/$C/$c/all_arms_side_by_side/$RUNF"
  if [ -d "$SB" ]; then
    for n in $(ls -A "$SB"); do printf ' %s ' $OWNF | grep -q " $n " || bad="$bad
    $c: $SB holds '$n' (not an own file): refused"; done
  fi
  if [ ! -f "$DONE/PLR_$c.ok" ]; then
    for k in base N2loop_Drate_gate20; do for t in png csv json; do
      d="$TESTING/$t/$C/$c/$(afolder "$k")/$RUNF"
      [ -d "$d" ] && [ -n "$(find "$d" -type f | head -1)" ] && bad="$bad
    $c: $d holds files and this job has no marker for the case (an unknown earlier plot run): refused"
    done; done
  fi
  PLAN="$PLAN
  $c: tables $WR/$c/csv ($(ls "$WR/$c/csv"/rows_*.csv 2>/dev/null | wc -l | tr -d ' ') rows files); side-by-side $SB ($(ls -A "$SB" 2>/dev/null | wc -l | tr -d ' ') own files)$([ -f "$DONE/PLR_$c.ok" ] && echo '  [DONE-EARLIER]')"
done
[ -z "$bad" ] || die "the adopted run is not in the expected state:$bad"
IDENT="manifest_sha256 $MSHA
adopts_job $ORIG_JOB
adopts_run $RUNF
adopted_identity $(sha256sum "$IDF0" | cut -c1-64)
arms $ARMS0"
if [ -f "$IDF" ]; then [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs (diff it)"; RESUME=1; else RESUME=0; fi
echo "=================================================================="
echo "nn2_highq_plots job $JID  (ONE job: ib.q, -pe smp 8, qg-env; plots only; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE   commit $COMMIT   (main bundle root $D)"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF; env.sh values read (not sourced)"
echo "  adopts   : run $RUNF of job $ORIG_JOB (identity $IDF0 == $LOG0/identity.txt; markers V/VA/B/Q done, PL not, all 7 cases)"
echo "  arms     : base -> $(afolder base); N2loop_Drate_gate20 -> $(afolder N2loop_Drate_gate20)   ($ARMS0)"
echo "  cases    :$PLAN"
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches" || echo "no (first job; $IDF is written)")"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$DONE"; do echo "  $d"; done
  for c in "${CASES[@]}"; do
    for k in base N2loop_Drate_gate20; do for t in png csv json; do echo "  $TESTING/$t/$C/$c/$(afolder "$k")/$RUNF"; done; done
    echo "  $TESTING/csv/$C/$c/all_arms_side_by_side/$RUNF   (plot-code tables added; own files kept byte-identical)"
  done
  echo "job-side command per case (python = the qg-env python3, cwd $BUNDLE):"
  echo "  python ${HQ[*]} plots --tables $WR/<case>/csv --case <case> --root $TESTING --job-id $JID --run-date $ORIG_DATE --run-time $ORIG_TIME --arms '$ARMS0' --adopt-job $ORIG_JOB"
  echo "submit (from $BUNDLE; bash or csh):  qsub -cwd scripts/$ME"
  echo "READY (dry run: guards passed; nothing run, nothing submitted)"; exit 0
fi
# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JID on $(hostname)"
mkdir -p "$LOGD" "$DONE" "$(dirname "$IDF")" || die "cannot create the output folders under $TESTING"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
cp -p "$0" "$LOGD/job_script.sh" 2>/dev/null; printf '%s\n' "$IDENT" > "$LOGD/identity.txt"
FAILF="$LOGD/failed_stages.txt"; : >> "$FAILF"
tsha() { ( cd "$1" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ); }
tsha "$WR" > "$LOGD/raw_run_sha256_before.txt" || die "cannot hash $WR"
for c in "${CASES[@]}"; do
  if [ -f "$DONE/PLR_$c.ok" ]; then echo "---------------- case $c: DONE-EARLIER"; continue; fi
  SB="$TESTING/csv/$C/$c/all_arms_side_by_side/$RUNF"
  [ -d "$SB" ] && tsha "$SB" > "$LOGD/own_files_${c}_before.txt"
  echo "---------------- case $c: $(date -u '+%Y-%m-%dT%H:%M:%SZ') plots"
  ( py_env; "$PY" "${HQ[@]}" plots --tables "$WR/$c/csv" --case "$c" --root "$TESTING" --job-id "$JID" --run-date "$ORIG_DATE" \
      --run-time "$ORIG_TIME" --arms "$ARMS0" --adopt-job "$ORIG_JOB" ) > "$LOGD/plots_$c.log" 2>&1; rc=$?
  tail -4 "$LOGD/plots_$c.log" | sed "s/^/    [$c] /"
  ok=1; [ "$rc" = 0 ] || { echo "  case $c plots FAILED (rc $rc; log $LOGD/plots_$c.log)"; ok=0; }
  if [ -f "$LOGD/own_files_${c}_before.txt" ]; then
    ( cd "$SB" && while read -r h f; do [ -f "$f" ] && sha256sum "$f"; done < "$LOGD/own_files_${c}_before.txt" ) | cmp -s - "$LOGD/own_files_${c}_before.txt" \
      || { echo "  case $c: the own side-by-side files changed or vanished"; ok=0; }
  fi
  if [ "$ok" = 1 ]; then date -u > "$DONE/PLR_$c.ok"; echo "  case $c OK"; else echo "PLR_$c" >> "$FAILF"; fi
done
tsha "$WR" | cmp -s - "$LOGD/raw_run_sha256_before.txt" || { echo "ERROR: the raw rows / tables of $RUNF changed"; echo raw_changed >> "$FAILF"; }
PNGL=""
for c in "${CASES[@]}"; do for k in base N2loop_Drate_gate20; do
  P="$TESTING/png/$C/$c/$(afolder "$k")/$RUNF"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
  PNGL="$PNGL
  $c  $(afolder "$k"): $n PNG  $P"; [ "$n" -gt 0 ] || echo "zeroPNG:$c/$(afolder "$k")" >> "$FAILF"
done; done
FAILED="$(sort -u "$FAILF" | paste -sd' ' -)"
{
echo "=================================================================="
echo "SUMMARY job $JID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')   plots of $RUNF (job $ORIG_JOB)"
echo "  markers: $(ls "$DONE" 2>/dev/null | sed 's/\.ok$//' | paste -sd' ' -)"
echo "OUTPUTS:"
for d in "$IDF" "$LOGD" "$DONE"; do echo "  $d"; done
for c in "${CASES[@]}"; do echo "  $TESTING/csv/$C/$c/all_arms_side_by_side/$RUNF"; done
echo "per-arm plot folders (png; csv / json beside them under csv/ and json/):$PNGL"
[ -z "$FAILED" ] && echo "ALL CASES OK" || echo "FAILED: $FAILED"
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
[ -z "$FAILED" ] || exit 1
exit 0
