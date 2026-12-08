#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_replot
#$ -q ib.q
#$ -pe smp 4
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_replot.sh -- ONE mseas SGE job (Sanaa, 24 Oct 2026): PLOTS ONLY. Redraws every per-arm PNG of the NN2 jobs of
# 23-24 Oct with the fixed plot code of commit 07581e2e (HighOrderIntegration/benchmark/arm_tree.py, arm_plots.py), reading the
# tables those jobs saved. No simulation, no re-pricing, no table recomputed.
#   main campaign  : <model>/full_T_test_groups_1_and_5, 8 arms; tables = the job's full_T_runs_raw/csv (rows_*, compare_*)
#   generalisation : <model>/NN2_generalisation_high_q_test_cases/<equation>, 5 equations x 8 arms; tables = the job's raw work
#                    <R>/NN2_generalisation_high_q_test_cases_raw_work/<run>/<equation>/csv. An equation (or the whole campaign)
#                    whose tables are not all there is SKIPPED with a WARN.
# Unzip HOI_nn2_replot_20261024.zip in the MAIN bundle root (the folder of scripts/submit_nn2_fullT_v2.sh), then from that root:
#     bash scripts/submit_nn2_replot.sh --dry-run        # inputs found + output folders; does no work
#     qsub -cwd scripts/submit_nn2_replot.sh
# Options: --campaign main|generalisation|both (default both), --arms k1,k2 (main campaign only; default every arm in the rows).
# Queue ib.q, -pe smp 4; never ibamd.q, never h_vmem.
# OUTPUTS: a NEW run folder run_<UTC date>_<HHMM>_rules_g6_20261023 beside the old one in every arm folder:
#   R/{png,csv,json}/<campaign>/<arm folder>/<new run>/, R/csv/<campaign>/all_arms_side_by_side/<new run>/, log R/log/<campaign>/job_<id>/.
#   Old PNG / CSV / JSON are never touched: every file under the campaign trees (except the new run folders and the arm README.txt
#   that the plot code rewrites, backed up first to the log folder) is listed before and after; any change = FAILED.
# Exit: 0 OK; 1 a redraw failed, an old file changed, or an arm with tables got 0 PNG; 2 a guard refused.
MODEL=Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only
MAIN_SUB=full_T_test_groups_1_and_5
GEN_SUB=NN2_generalisation_high_q_test_cases
RULES=g6_20261023
HARD=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
ME=scripts/submit_nn2_replot.sh
MANIFEST=scripts/nn2_replot_manifest.sha256
DRY_RUN=0; WHICH=both; ARMS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --campaign) shift; WHICH="${1:-}" ;;
    --arms) shift; ARMS="${1:-}" ;;
    -h|--help) sed -n '9,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (--dry-run, --campaign main|generalisation|both, --arms k1,k2)" >&2; exit 2 ;;
  esac
  shift
done
case "$WHICH" in main) DO_MAIN=1; DO_GEN=0 ;; generalisation) DO_MAIN=0; DO_GEN=1 ;; both) DO_MAIN=1; DO_GEN=1 ;;
  *) echo "--campaign '$WHICH': main, generalisation or both" >&2; exit 2 ;; esac
die() { echo "ERROR: $*" >&2; exit 2; }
SKIPS=""      # 25 Oct: a skipped equation / campaign is reported and fails the job summary (never a silent ALL REDRAWS OK)
warn() { echo "WARN: $*"; SKIPS="$SKIPS
  skipped: $*"; }

# ------------------------------------------------------------------ bundle root: first candidate holding this script
BUNDLE=""; BSRC=""
_so="${SGE_STDOUT_PATH:-}"; [ -z "$_so" ] || [ -d "$_so" ] || _so="$(dirname "$_so")"
for _c in "SGE_O_WORKDIR|${SGE_O_WORKDIR:-}" "PWD|${PWD:-}" "dirname SGE_STDOUT_PATH|$_so" "hard path|$HARD"; do
  _p="${_c#*|}"
  if [ -n "$_p" ] && [ -f "$_p/$ME" ]; then BUNDLE="$(cd "$_p" && pwd)"; BSRC="${_c%%|*}"; break; fi
done
[ -n "$BUNDLE" ] || die "bundle root not found (no $ME under SGE_O_WORKDIR=${SGE_O_WORKDIR:-<unset>} PWD=${PWD:-<unset>} SGE_STDOUT_PATH=${SGE_STDOUT_PATH:-<unset>} $HARD)"
if [ "$DRY_RUN" = 1 ]; then JID=DRYRUN
else [ -n "${JOB_ID:-}" ] || die "this is a job script: qsub -cwd $ME  (or bash $ME --dry-run)"; JID="$JOB_ID"; fi
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
echo "bundle root: $BUNDLE  (from $BSRC)"
TESTING="$BUNDLE/data/comparators/testing"
MAIN_C="$MODEL/$MAIN_SUB"; GEN_C="$MODEL/$GEN_SUB"
[ -d "$TESTING" ] || die "no output tree $TESTING"

# ------------------------------------------------------------------ guards: this bundle's files
for f in "$MANIFEST" "$ME" HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/arm_plots.py; do
  [ -f "$f" ] || die "missing $BUNDLE/$f"
  grep -q $'\r' "$f" && die "CRLF line endings in $f"
done
sha256sum -c --quiet "$MANIFEST" || die "this bundle's files do not match $MANIFEST"
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$ME" || die "the spooled job script differs from $BUNDLE/$ME"

VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
py_env() {   # subshell environment: env.sh / qg-env as submit_nn2_fullT_v2.sh, plot-only threads
  export VENV
  [ -f "$BUNDLE/scripts/env.sh" ] && source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1
  cd "$BUNDLE" || exit 2
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 HOI_MODELS="$BUNDLE/models"
  PY="${PYTHON:-$VENV/bin/python}"
  if ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    PY=""; for c in python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
}
pyq() { ( py_env; "$PY" "$@" ) 2>&1 | tr -d '\r'; }
# 'key folder' of every arm of the table present in the rows of a tables folder (arg 2 = gen: generalisation.install() first)
ARMS_PY='import sys
from HighOrderIntegration.benchmark import arm_tree as AT, arm_plots as AP
if sys.argv[2] == "gen":
    from HighOrderIntegration.benchmark import generalisation as G; G.install()
want = [k for k in sys.argv[3].split(",") if k]
D = AP.load(sys.argv[1])
for k in AT.ARMS:
    if k in D["arms"] and (not want or k in want): print("ARM", k, AT.folder(k))'
arm_lines() { pyq -c "$ARMS_PY" "$1" "$2" "${3:-}" | grep '^ARM '; }
tables_ok() {   # dir lo hi: rows of (lo, 256) and (hi, 1024); per (group, M) the 4 compare tables ALL or NONE (25 Oct fix: the
                # generalisation job wrote compare tables at M 1024 only; an M 256 group with rows only gets the rows-based kinds)
  local d="$1" g m t miss="" have
  for gm in "$2:256" "$3:1024"; do g="${gm%%:*}"; m="${gm##*:}"
    [ -f "$d/rows_${g}_M${m}.csv" ] || miss="$miss rows_${g}_M${m}.csv"
    have=0; for t in cells order stability_limits equal_error; do [ -f "$d/compare_${g}_M${m}_${t}.csv" ] && have=$((have + 1)); done
    [ "$have" = 0 ] || [ "$have" = 4 ] || miss="$miss compare_${g}_M${m}_*.csv($have of 4)"
  done
  [ -z "$miss" ] || { echo "$miss"; return 1; }
}
alines() { printf '%s\n' "$1" | tr ';' '\n'; }
npng() { find "$1" -name '*.png' 2>/dev/null | wc -l | tr -d ' '; }

RUN_DATE="$(date -u +%Y-%m-%d)"; RUN_TIME="$(date -u +%H%M)"
NEWRUN="run_${RUN_DATE}_${RUN_TIME}_rules_${RULES}"
echo "new run folder: $NEWRUN   (UTC; old run folders untouched)"

# ------------------------------------------------------------------ main campaign inputs
JOBS=()        # label|tables|campaign-path-for-png|equation(or -)|lo|hi|arm lines (; separated)
if [ "$DO_MAIN" = 1 ]; then
  IDF="$(ls "$TESTING/json/$MAIN_C"/job_identity_bundle_*.txt 2>/dev/null | head -1)"
  [ -n "$IDF" ] || die "main campaign: no job identity $TESTING/json/$MAIN_C/job_identity_bundle_*.txt"
  RUNF_M="$(sed -n 's/^run_folder //p' "$IDF" | tr -d '\r')"
  [[ "$RUNF_M" =~ ^run_.*_rules_${RULES}$ ]] || die "main campaign: run folder '$RUNF_M' in $IDF"
  TAB_M="$TESTING/csv/$MAIN_C/all_arms_stop_trace_and_raw_runs/$RUNF_M/full_T_runs_raw/csv"
  ls "$TAB_M"/rows_*_M*.csv >/dev/null 2>&1 || die "main campaign: no rows_*_M*.csv in $TAB_M"
  miss=""
  for r in "$TAB_M"/rows_*_M*.csv; do s="$(basename "$r" .csv)"; s="${s#rows_}"
    for t in cells order stability_limits equal_error; do [ -f "$TAB_M/compare_${s}_${t}.csv" ] || miss="$miss compare_${s}_${t}.csv"; done
  done
  [ -z "$miss" ] || die "main campaign: tables missing in $TAB_M:$miss"
  AL="$(arm_lines "$TAB_M" main "$ARMS")"
  [ -n "$AL" ] || die "main campaign: no arm of benchmark/arm_tree.py found in the rows of $TAB_M (python: $(pyq -c "$ARMS_PY" "$TAB_M" main "$ARMS" | tail -3))"
  for f in $(printf '%s\n' "$AL" | awk '{print $3}'); do for t in png csv json; do
    [ ! -e "$TESTING/$t/$MAIN_C/$f/$NEWRUN" ] || die "$TESTING/$t/$MAIN_C/$f/$NEWRUN exists: never overwritten (resubmit a minute later)"; done; done
  JOBS+=("main|$TAB_M|$MAIN_C|-|$RUNF_M|$(printf '%s\n' "$AL" | paste -sd';' -)")
fi

# ------------------------------------------------------------------ generalisation inputs (skip with WARN when absent)
if [ "$DO_GEN" = 1 ]; then
  IDG="$TESTING/json/$GEN_C/job_identity_rules_${RULES}.txt"
  if [ ! -f "$IDG" ]; then warn "generalisation campaign: no job identity $IDG: SKIPPED"
  else
    # 25 Oct fix: the raw work folder carries the identity's run_folder name (run_<date>_rules_<tag>, no time); the old
    # run_<date>_<time>_rules_<tag> construction named a folder that never existed and every equation was SKIPPED
    RUNF_G="$(sed -n 's/^run_folder //p' "$IDG" | tr -d '\r')"
    [ -n "$RUNF_G" ] || RUNF_G="run_$(sed -n 's/^run_date //p' "$IDG" | tr -d '\r')_$(sed -n 's/^run_time //p' "$IDG" | tr -d '\r')_rules_${RULES}"
    W_G="$TESTING/${GEN_SUB}_raw_work/$RUNF_G"
    mapfile -t CASES < <(pyq -m HighOrderIntegration.benchmark.generalisation cases | grep -E '^[a-z0-9_]+ G[A-Za-z0-9]+ G[A-Za-z0-9]+ F[0-9]+$')
    [ "${#CASES[@]}" = 5 ] || die "generalisation cases gave ${#CASES[@]} equations (expected 5)"
    [ -d "$W_G" ] || warn "generalisation campaign: no raw work folder $W_G: every equation SKIPPED"
    for l in "${CASES[@]}"; do set -- $l; E="$1"
      if m="$(tables_ok "$W_G/$E/csv" "$2" "$3")"; then
        AL="$(arm_lines "$W_G/$E/csv" gen)"
        if [ -z "$AL" ]; then warn "generalisation $E: no arm found in the rows: SKIPPED"; continue; fi
        clash=""; for f in $(printf '%s\n' "$AL" | awk '{print $3}'); do for t in png csv json; do
          [ -e "$TESTING/$t/$GEN_C/$E/$f/$NEWRUN" ] && clash="$TESTING/$t/$GEN_C/$E/$f/$NEWRUN"; done; done
        [ -z "$clash" ] || die "$clash exists: never overwritten"
        JOBS+=("gen_$E|$W_G/$E/csv|$GEN_C/$E|$E|$RUNF_G|$(printf '%s\n' "$AL" | paste -sd';' -)")
      else warn "generalisation $E: tables missing in $W_G/$E/csv:$m: SKIPPED"; fi
    done
  fi
fi
[ "${#JOBS[@]}" -gt 0 ] || die "nothing to redraw"

# ------------------------------------------------------------------ plan
echo "=================================================================="
echo "nn2_replot: PLOTS ONLY (ib.q, -pe smp 4); job $JID; new run $NEWRUN"
for j in "${JOBS[@]}"; do IFS='|' read -r lab tab camp eq old al <<< "$j"
  echo "[$lab] tables (read only): $tab"
  ls "$tab"/rows_*.csv "$tab"/compare_*.csv | while read -r p; do printf '    %11s  %s\n' "$(wc -c < "$p" | tr -d ' ')" "$(basename "$p")"; done
  echo "  old run $old (untouched); outputs:"
  alines "$al" | while read -r _ k f; do
    printf '    arm %-22s -> %s (old run: %s PNG)\n' "$k" "$f" "$(npng "$TESTING/png/$camp/$f/$old")"
    for t in png csv json; do echo "      $TESTING/$t/$camp/$f/$NEWRUN/"; done
  done
  echo "    $TESTING/csv/$camp/all_arms_side_by_side/$NEWRUN/"
done
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then echo "DRY RUN: nothing drawn, nothing submitted. Submit: qsub -cwd $ME"; exit 0; fi

# ------------------------------------------------------------------ job
echo "start $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JOB_ID on $(hostname) NSLOTS=${NSLOTS:-unset}"
LOGD="$TESTING/log/$MAIN_C/job_${JID}_replot"; mkdir -p "$LOGD" || die "cannot create $LOGD"
ROOTS=(); for j in "${JOBS[@]}"; do IFS='|' read -r lab tab camp eq old al <<< "$j"
  for t in png csv json; do ROOTS+=("$TESTING/$t/$camp"); done; ROOTS+=("$tab"); done
snap() { for d in "${ROOTS[@]}"; do [ -d "$d" ] && find "$d" -type f ! -path "*/$NEWRUN/*" ! -name README.txt -printf '%p %s %T@\n'; done | LC_ALL=C sort -u; }
snap > "$LOGD/old_files_before.txt"
echo "snapshot: $(wc -l < "$LOGD/old_files_before.txt" | tr -d ' ') old files listed -> $LOGD/old_files_before.txt"
for d in "${ROOTS[@]}"; do case "$d" in "$TESTING"/png/*) find "$d" -maxdepth 2 -name README.txt 2>/dev/null | while read -r r; do
  b="$LOGD/README_before_replot/${r#$TESTING/png/}"; mkdir -p "$(dirname "$b")" && cp -p "$r" "$b"; done ;; esac; done
FAILED=""
for j in "${JOBS[@]}"; do IFS='|' read -r lab tab camp eq old al <<< "$j"
  keys="$(alines "$al" | awk '{print $2}' | paste -sd, -)"
  if [ "$eq" = - ]; then
    CMD=(-m HighOrderIntegration.benchmark.arm_plots --tables "$tab" --root "$TESTING" --job-id "${JID}_replot" --run-date "$RUN_DATE"
         --run-time "$RUN_TIME" --campaign "$MODEL" --sub-campaign "$MAIN_SUB" --arms "$keys" --workers "${NSLOTS:-4}")
  else
    ARMSPEC="$(sed -n 's/^arms //p' "$IDG" | tr -d '\r')"; [ -n "$ARMSPEC" ] || ARMSPEC="$keys"
    CMD=(-m HighOrderIntegration.benchmark.generalisation plots --tables "$tab" --case "$eq" --root "$TESTING" --job-id "${JID}_replot"
         --run-date "$RUN_DATE" --run-time "$RUN_TIME" --arms "$ARMSPEC")
  fi
  echo "---------------- $(date -u '+%H:%M:%SZ') [$lab] start"
  ( py_env; echo "+ $PY $(printf '%q ' "${CMD[@]}")"; "$PY" "${CMD[@]}" > "$LOGD/plots_$lab.log" 2>&1; rc=$?; tail -25 "$LOGD/plots_$lab.log"; exit $rc )
  rc=$?; echo "---------------- $(date -u '+%H:%M:%SZ') [$lab] exit=$rc"
  [ "$rc" = 0 ] || FAILED="$FAILED $lab(exit $rc)"
done
snap > "$LOGD/old_files_after.txt"
if cmp -s "$LOGD/old_files_before.txt" "$LOGD/old_files_after.txt"; then OLDOK="unchanged ($(wc -l < "$LOGD/old_files_before.txt" | tr -d ' ') files)"
else OLDOK="CHANGED (diff $LOGD/old_files_before.txt $LOGD/old_files_after.txt)"; FAILED="$FAILED old-files-changed"; fi
{
echo "=================================================================="
echo "SUMMARY nn2_replot job $JID $(date -u '+%Y-%m-%dT%H:%M:%SZ'): plots only, new run folder $NEWRUN"
echo "  old files: $OLDOK"
echo "OUTPUTS:"
echo "  log $LOGD/"
for j in "${JOBS[@]}"; do IFS='|' read -r lab tab camp eq old al <<< "$j"
  echo "  [$lab] $TESTING/csv/$camp/all_arms_side_by_side/$NEWRUN/"
  while read -r _ k f; do n="$(npng "$TESTING/png/$camp/$f/$NEWRUN")"
    printf '    arm %-22s %5s PNG  %s\n' "$k" "$n" "$TESTING/png/$camp/$f/$NEWRUN/"
    [ "$n" -gt 0 ] || FAILED="$FAILED zeroPNG:$lab/$f"
  done < <(alines "$al")
done
if [ -n "$SKIPS" ]; then echo "SKIPPED (requested but not redrawn):$SKIPS"; FAILED="$FAILED skipped-inputs"; fi
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; else echo "ALL REDRAWS OK"; fi
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
grep -q '^ALL REDRAWS OK$' "$LOGD/OUTPUTS.txt" || exit 1
exit 0
