#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_high_q_plots
#$ -q ib.q
#$ -pe smp 4
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_high_q_plots.sh -- ONE mseas SGE job (Sanaa, 25 Oct 2026): PLOTS ONLY. The gated arm (in-loop net, stop on |D_k|,
# net called only when q_Phi > 0.2) of the g6 runs, on the high-q cells (base q >= 0.4) of BOTH g6 campaigns where it is cheaper
# than base (cost at equal error when it has a value, else at the same Nt) and its row is not rejected regime. Code:
# HighOrderIntegration/benchmark/high_q_plots.py (selection computed from the saved rows; reuses arm_plots.py for every plot kind).
# No simulation, no re-pricing; the saved tables are read only.
#   main campaign   : the job identity json/<model>/full_T_test_groups_1_and_5/job_identity_bundle_*.txt -> its full_T_runs_raw/csv
#   unseen equations: json/<model>/NN2_generalisation_high_q_test_cases/job_identity_rules_g6_20261023.txt -> the raw work
#                     <R>/NN2_generalisation_high_q_test_cases_raw_work/<run_folder>/<equation>/csv
# Unzip in the MAIN bundle root (the folder holding scripts/submit_nn2_fullT_v2.sh), then from that root:
#   bash: cd <bundle root> && unzip -o -q HOI_nn2_high_q_plots_<date>.zip && bash scripts/submit_nn2_high_q_plots.sh --dry-run && qsub -cwd scripts/submit_nn2_high_q_plots.sh
#   csh : cd <bundle root>; unzip -o -q HOI_nn2_high_q_plots_<date>.zip; bash scripts/submit_nn2_high_q_plots.sh --dry-run; qsub -cwd scripts/submit_nn2_high_q_plots.sh
# --dry-run: every input table, the selected / left-out cells with reasons, and every output folder; writes nothing.
# Queue ib.q, -pe smp 4; never ibamd.q, never h_vmem.
# OUTPUTS (one NEW run folder inside the arm's existing folder; old run folders and the arm README.txt never touched):
#   R/{png,csv,json,log}/<model>/full_T_test_groups_1_and_5/inloop_net_Dk_stop_gate_q0p2/run_<UTC date>_<HHMM>_rules_g6_20261023_high_q_cells_cheaper_than_base/
# Exit: 0 OK; 1 the plots failed / an old file changed / 0 PNG; 2 a guard refused.
MODEL=Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only
MAIN_SUB=full_T_test_groups_1_and_5
GEN_SUB=NN2_generalisation_high_q_test_cases
ARM_FOLDER=inloop_net_Dk_stop_gate_q0p2
RULES=g6_20261023
SUFFIX=high_q_cells_cheaper_than_base
HARD=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
ME=scripts/submit_nn2_high_q_plots.sh
MANIFEST=scripts/nn2_high_q_plots_manifest.sha256
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (--dry-run)" >&2; exit 2 ;;
  esac
  shift
done
die() { echo "ERROR: $*" >&2; exit 2; }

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
[ -d "$TESTING" ] || die "no output tree $TESTING"

# ------------------------------------------------------------------ guards: this bundle's files
for f in "$MANIFEST" "$ME" HighOrderIntegration/benchmark/high_q_plots.py HighOrderIntegration/benchmark/arm_plots.py HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/generalisation.py; do
  [ -f "$f" ] || die "missing $BUNDLE/$f"
  grep -q $'\r' "$f" && die "CRLF line endings in $f"
done
sha256sum -c --quiet "$MANIFEST" || die "this bundle's files do not match $MANIFEST"
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$ME" || die "the spooled job script differs from $BUNDLE/$ME"

VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
py_env() {
  export VENV
  [ -f "$BUNDLE/scripts/env.sh" ] && source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1
  cd "$BUNDLE" || exit 2
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1 HOI_MODELS="$BUNDLE/models"
  PY="${PYTHON:-$VENV/bin/python}"
  if ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    PY=""; for c in python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
  [ -n "$PY" ] || { echo "ERROR: no python (VENV=$VENV)" >&2; exit 2; }
}

# ------------------------------------------------------------------ inputs (read only)
IDF="$(ls "$TESTING/json/$MODEL/$MAIN_SUB"/job_identity_bundle_*.txt 2>/dev/null | head -1)"
[ -n "$IDF" ] || die "main campaign: no job identity $TESTING/json/$MODEL/$MAIN_SUB/job_identity_bundle_*.txt"
RUNF_M="$(sed -n 's/^run_folder //p' "$IDF" | tr -d '\r')"
[[ "$RUNF_M" =~ ^run_.*_rules_${RULES}$ ]] || die "main campaign: run folder '$RUNF_M' in $IDF"
TAB_M="$TESTING/csv/$MODEL/$MAIN_SUB/all_arms_stop_trace_and_raw_runs/$RUNF_M/full_T_runs_raw/csv"
ls "$TAB_M"/rows_*_M*.csv >/dev/null 2>&1 || die "main campaign: no rows_*_M*.csv in $TAB_M"
IDG="$TESTING/json/$MODEL/$GEN_SUB/job_identity_rules_${RULES}.txt"
[ -f "$IDG" ] || die "unseen equations: no job identity $IDG"
RUNF_G="$(sed -n 's/^run_folder //p' "$IDG" | tr -d '\r')"          # the raw work folder carries the identity's run_folder name
W_G="$TESTING/${GEN_SUB}_raw_work/$RUNF_G"
[[ "$RUNF_G" =~ ^run_.*_rules_${RULES}$ ]] && [ -d "$W_G" ] || die "unseen equations: raw work folder '$W_G' (run_folder '$RUNF_G' in $IDG)"
ARMD="$TESTING/png/$MODEL/$MAIN_SUB/$ARM_FOLDER"
[ -d "$ARMD" ] || die "the arm folder $ARMD does not exist (the new run folder goes inside it)"

RUN_DATE="$(date -u +%Y-%m-%d)"; RUN_TIME="$(date -u +%H%M)"
NEWRUN="run_${RUN_DATE}_${RUN_TIME}_rules_${RULES}_${SUFFIX}"
echo "=================================================================="
echo "nn2_high_q_plots: PLOTS ONLY (ib.q, -pe smp 4); job $JID; new run folder $NEWRUN"
echo "  main tables (read only)     : $TAB_M"
echo "  unseen-equation raw work    : $W_G"
echo "  arm folder (existing runs untouched): $ARMD"
ls "$ARMD"
echo "=================================================================="
CMD=(-m HighOrderIntegration.benchmark.high_q_plots --main-tables "$TAB_M" --gen-work "$W_G" --root "$TESTING" --job-id "$JID"
     --run-date "$RUN_DATE" --run-time "$RUN_TIME")
if [ "$DRY_RUN" = 1 ]; then
  ( py_env; "$PY" "${CMD[@]}" --dry-run ); rc=$?
  [ "$rc" = 0 ] || exit "$rc"
  echo "DRY RUN: nothing drawn, nothing submitted. Submit: qsub -cwd $ME"; exit 0
fi

# ------------------------------------------------------------------ job
echo "start $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JOB_ID on $(hostname) NSLOTS=${NSLOTS:-unset}"
SNAPD="$(mktemp -d "${TMPDIR:-/tmp}/nn2_high_q_plots_${JID}_XXXX")" || die "mktemp failed"
ROOTS=(); for t in png csv json log; do ROOTS+=("$TESTING/$t/$MODEL/$MAIN_SUB/$ARM_FOLDER"); done; ROOTS+=("$TAB_M" "$W_G")
snap() { for d in "${ROOTS[@]}"; do [ -d "$d" ] && find "$d" -type f ! -path "*/$NEWRUN/*" -printf '%p %s %T@\n'; done | LC_ALL=C sort -u; }
snap > "$SNAPD/old_files_before.txt"
echo "snapshot: $(wc -l < "$SNAPD/old_files_before.txt" | tr -d ' ') old files listed"
( py_env; echo "+ $PY $(printf '%q ' "${CMD[@]}")"; "$PY" "${CMD[@]}" ); rc=$?
snap > "$SNAPD/old_files_after.txt"
LOGD="$TESTING/log/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN"
FAILED=""; [ "$rc" = 0 ] || FAILED="$FAILED plots(exit $rc)"
if cmp -s "$SNAPD/old_files_before.txt" "$SNAPD/old_files_after.txt"; then OLDOK="unchanged ($(wc -l < "$SNAPD/old_files_before.txt" | tr -d ' ') files)"
else OLDOK="CHANGED (see old_files_*.txt in $LOGD)"; FAILED="$FAILED old-files-changed"; fi
mkdir -p "$LOGD" && cp "$SNAPD"/old_files_*.txt "$LOGD/" && rm -rf "$SNAPD"
{
echo "=================================================================="
echo "SUMMARY nn2_high_q_plots job $JID $(date -u '+%Y-%m-%dT%H:%M:%SZ'): plots only, new run folder $NEWRUN"
echo "  old files: $OLDOK"
echo "OUTPUTS:"
for t in png csv json log; do d="$TESTING/$t/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN"; echo "  $d/  ($(find "$d" -type f 2>/dev/null | wc -l | tr -d ' ') files)"; done
D="$TESTING/png/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN"
for k in "$D"/*/; do [ -d "$k" ] && printf '    %-42s %4s PNG\n' "$(basename "$k")" "$(find "$k" -name '*.png' | wc -l | tr -d ' ')"; done
N="$(find "$D" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"; echo "  TOTAL PNG: $N"
[ "$N" -gt 0 ] || FAILED="$FAILED zeroPNG"
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; else echo "ALL HIGH-Q PLOTS OK"; fi
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
grep -q '^ALL HIGH-Q PLOTS OK$' "$LOGD/OUTPUTS.txt" || exit 1
exit 0
