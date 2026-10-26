#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_high_q_curves
#$ -q ib.q
#$ -pe smp 4
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_high_q_curves.sh -- ONE mseas SGE job (Sanaa, 26 Oct 2026): PLOTS ONLY, as CURVES. The gated arm (in-loop net,
# stop on |D_k|, net called only when q_Phi > 0.2) of the g6 runs, on the SAME high-q selection as job 1904009 (base q >= 0.4, arm
# cheaper than base, arm row not rejected regime; both g6 campaigns), but one CASE = one (family, setting, M) ladder holding at least
# one selected cell, and every curve uses ALL Nt rungs of that case (stable, non-rejected rungs). Code:
# HighOrderIntegration/benchmark/high_q_curves.py (reuses high_q_plots.py for the selection and arm_plots.py for every plot kind).
# No simulation, no re-pricing; the saved tables are read only.
#   main campaign   : the job identity json/<model>/full_T_test_groups_1_and_5/job_identity_bundle_*.txt -> its full_T_runs_raw/csv
#   unseen equations: json/<model>/NN2_generalisation_high_q_test_cases/job_identity_rules_g6_20261023.txt -> the raw work
#                     <R>/NN2_generalisation_high_q_test_cases_raw_work/<run_folder>/<equation>/csv
# BUNDLE: own folder inside the main bundle root D = /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
#   (D/HOI_nn2_high_q_curves_20261026/: HighOrderIntegration/, scripts/submit_nn2_high_q_curves.sh, scripts/nn2_high_q_curves_manifest.sha256).
#   The main bundle's code is never imported or touched; D/scripts/env.sh is not sourced. R = D/data/comparators/testing.
# Unzip in D (the zip holds the folder), then from the bundle folder:
#   bash: cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator && unzip -o -q HOI_nn2_high_q_curves_20261026.zip && rm -f HOI_nn2_high_q_curves_20261026.zip && cd HOI_nn2_high_q_curves_20261026 && bash scripts/submit_nn2_high_q_curves.sh --dry-run && qsub -cwd scripts/submit_nn2_high_q_curves.sh
#   csh : cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator && unzip -o -q HOI_nn2_high_q_curves_20261026.zip && rm -f HOI_nn2_high_q_curves_20261026.zip && cd HOI_nn2_high_q_curves_20261026 && bash scripts/submit_nn2_high_q_curves.sh --dry-run && qsub -cwd scripts/submit_nn2_high_q_curves.sh
# --dry-run: every guard, every input table, the cases / selected cells with reasons, and every output folder; writes nothing.
# Queue ib.q, -pe smp 4, qg-env; never ibamd.q, never h_vmem.
# OUTPUTS (one NEW run folder inside the arm's existing folder; old run folders and the arm README.txt never touched):
#   R/{png,csv,json,log}/<model>/full_T_test_groups_1_and_5/inloop_net_Dk_stop_gate_q0p2/run_<UTC date>_<HHMM>_rules_g6_20261023_high_q_cases_all_rungs_curves/
#   png: <kind>/<group>/<setting>.png and <kind>/selected_high_q_cells_both_campaigns.png; log: OUTPUTS.txt (per-kind PNG counts)
# Exit: 0 OK; 1 the plots failed / an old file changed / 0 PNG; 2 a guard refused. Dry run: 0 READY, 2 guard.
MODEL=Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only
MAIN_SUB=full_T_test_groups_1_and_5
GEN_SUB=NN2_generalisation_high_q_test_cases
ARM_FOLDER=inloop_net_Dk_stop_gate_q0p2
RULES=g6_20261023
SUFFIX=high_q_cases_all_rungs_curves
ME=submit_nn2_high_q_curves.sh
BNAME=HOI_nn2_high_q_curves_20261026
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_high_q_curves_manifest.sha256
PYMOD=HighOrderIntegration.benchmark.high_q_curves
GUARDED="HighOrderIntegration/benchmark/high_q_curves.py HighOrderIntegration/benchmark/high_q_vs_q.py HighOrderIntegration/benchmark/high_q_cost_error.py HighOrderIntegration/benchmark/high_q_plots.py HighOrderIntegration/benchmark/arm_plots.py HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/generalisation.py"
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (only --dry-run)" >&2; exit 2 ;;
  esac
  shift
done
die() { echo "ERROR: $*" >&2; exit 2; }
if [ "$DRY_RUN" != 1 ]; then
  [ -n "${JOB_ID:-}" ] || die "this is a job script. Submit it from the bundle folder:  qsub -cwd scripts/$ME   (or bash scripts/$ME --dry-run)"
  JID="$JOB_ID"
else JID=DRYRUN; fi

# ------------------------------------------------------------------ bundle folder: the first candidate that holds this script
BUNDLE=""; BSRC=""
_so="${SGE_STDOUT_PATH:-}"; [ -z "$_so" ] || [ -d "$_so" ] || _so="$(dirname "$_so")"
_sd="$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"
for _c in "SGE_O_WORKDIR|${SGE_O_WORKDIR:-}" "PWD|${PWD:-}" "dirname SGE_STDOUT_PATH|$_so" "script folder|$_sd" "hard path|$HARD_D/$BNAME"; do
  _p="${_c#*|}"
  if [ -n "$_p" ] && [ -f "$_p/scripts/$ME" ]; then BUNDLE="$(cd "$_p" && pwd)"; BSRC="${_c%%|*}"; break; fi
done
[ -n "$BUNDLE" ] || die "bundle root not found (no scripts/$ME under SGE_O_WORKDIR=${SGE_O_WORKDIR:-<unset>} PWD=${PWD:-<unset>} SGE_STDOUT_PATH=${SGE_STDOUT_PATH:-<unset>} $_sd $HARD_D/$BNAME)"
echo "bundle root: $BUNDLE  (from $BSRC)"
D="$(cd "$BUNDLE/.." && pwd)"                  # the main bundle root (holds data/comparators/testing)
case "$BUNDLE" in "$D/HighOrderIntegration"|"$D") die "this bundle must sit in its own folder inside the main bundle root (found $BUNDLE)";; esac
echo "main bundle root: $D"
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
TESTING="$D/data/comparators/testing"
[ -d "$TESTING" ] || die "no output tree $TESTING (is $BUNDLE inside the main bundle root?)"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"

# ------------------------------------------------------------------ guards: this bundle's files
CR=$'\r'
[ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
MANIFEST="$BUNDLE/$MANIFEST_REL"
for f in "$MANIFEST_REL" "scripts/$ME" $GUARDED; do
  [ -f "$BUNDLE/$f" ] || die "missing $BUNDLE/$f"
  grep -qU "$CR" "$BUNDLE/$f" && die "CRLF line endings in $BUNDLE/$f"
done
grep -qU "$CR" "$0" && die "CRLF line endings in $0"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$MANIFEST")"
mbad="$(cd "$BUNDLE" && LC_ALL=C sha256sum -c "$MANIFEST" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "bundle files do not match $MANIFEST_REL (stale or mixed deploy; nothing runs):
$mbad"
extra="$(cd "$BUNDLE" && LC_ALL=C comm -23 <(find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort) \
                                  <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -40)"
[ -z "$extra" ] || die "package .py files NOT in $MANIFEST_REL (stale extra modules):
$extra"
for f in "scripts/$ME" $GUARDED; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy $BUNDLE/scripts/$ME (edited after submission?)"
[ -d "$BUNDLE/models" ] && die "this bundle holds a models/ folder: refused (plots only)"
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
COMMIT="$([ -f "$BUNDLE/DEPLOYED_COMMIT.txt" ] && head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"

py_env() {   # the python environment (subshell): qg-env, THIS bundle's package, no env.sh
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || { echo "ERROR: no venv: $VENV/bin/activate" >&2; exit 2; }; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_MODELS="$D/models" PYTHONPATH="$BUNDLE" PYTHONDONTWRITEBYTECODE=1
  export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_DATA_BACKEND=banded
  [ -z "$COMMIT" ] || export HOI_GIT_HASH="$COMMIT" HOI_EXPECT_GIT="$COMMIT"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  [ -z "${TMPDIR:-}" ] || export MPLCONFIGDIR="$TMPDIR/mpl"
  PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
  if ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    PY=""; for c in "$VENV/bin/python3" "$VENV/bin/python" python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
  [ -n "$PY" ] || { echo "ERROR: no python (VENV=$VENV)" >&2; exit 2; }
}
# import gate: the driver imports from THIS bundle (not D's package) and names this job's run-folder suffix
IG="$( (py_env; "$PY" -c 'import importlib, os, sys
m = importlib.import_module(sys.argv[1])
print("from_bundle", os.path.samefile(os.path.dirname(os.path.abspath(m.__file__)), os.path.join("HighOrderIntegration", "benchmark")))
print("suffix", getattr(m, "RUN_SUFFIX", "<none>"))' "$PYMOD"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$IG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "import gate FAILED ($PYMOD): $(printf '%s\n' "$IG" | grep -v '^rc=' | tail -8)"
[ "$(printf '%s\n' "$IG" | sed -n 's/^from_bundle //p' | tail -1)" = True ] || die "$PYMOD is not imported from $BUNDLE/HighOrderIntegration"
MSUF="$(printf '%s\n' "$IG" | sed -n 's/^suffix //p' | tail -1)"
[ "$MSUF" = "<none>" ] || [ "$MSUF" = "$SUFFIX" ] || die "$PYMOD.RUN_SUFFIX = '$MSUF', this script writes '$SUFFIX'"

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
for t in png csv json log; do
  d="$TESTING/$t/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN"; [ -e "$d" ] && die "the run folder $d exists already (never overwritten; resubmit in a minute)"
done
echo "=================================================================="
echo "nn2_high_q_curves: PLOTS ONLY, curves over all Nt rungs (ib.q, -pe smp 4); job $JID; new run folder $NEWRUN"
echo "  bundle (code)               : $BUNDLE   commit ${COMMIT:-<no DEPLOYED_COMMIT.txt>}"
echo "  guards                      : manifest $MN files OK (sha256 $MSHA), no unlisted .py, no CRLF, imports from the bundle"
echo "  main tables (read only)     : $TAB_M"
echo "  unseen-equation raw work    : $W_G"
echo "  arm folder (existing runs untouched): $ARMD"
ls "$ARMD"
echo "=================================================================="
CMD=(-m "$PYMOD" --main-tables "$TAB_M" --gen-work "$W_G" --root "$TESTING" --job-id "$JID"
     --run-date "$RUN_DATE" --run-time "$RUN_TIME")
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes:"
  for t in png csv json log; do echo "  $TESTING/$t/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN/"; done
  ( py_env; "$PY" "${CMD[@]}" --dry-run ); rc=$?
  [ "$rc" = 0 ] || exit "$rc"
  echo "submit (from $BUNDLE; bash or csh):  qsub -cwd scripts/$ME"
  echo "READY (dry run: nothing drawn, nothing written, nothing submitted)"; exit 0
fi

# ------------------------------------------------------------------ job
echo "start $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JOB_ID on $(hostname) NSLOTS=${NSLOTS:-unset}"
SNAPD="$(mktemp -d "${TMPDIR:-/tmp}/nn2_high_q_curves_${JID}_XXXX")" || die "mktemp failed"
ROOTS=(); for t in png csv json log; do ROOTS+=("$TESTING/$t/$MODEL/$MAIN_SUB/$ARM_FOLDER"); done; ROOTS+=("$TAB_M" "$W_G")
snap() { for d in "${ROOTS[@]}"; do [ -d "$d" ] && find "$d" -type f ! -path "*/$NEWRUN/*" -printf '%p %s %T@\n'; done | LC_ALL=C sort -u; }
snap > "$SNAPD/old_files_before.txt"
echo "snapshot: $(wc -l < "$SNAPD/old_files_before.txt" | tr -d ' ') old files listed"
( py_env; echo "+ $PY $(printf '%q ' "${CMD[@]}")"; "$PY" "${CMD[@]}" ); rc=$?
snap > "$SNAPD/old_files_after.txt"
LOGD="$TESTING/log/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN"
FAILED=""; [ "$rc" = 0 ] || FAILED="$FAILED curves(exit $rc)"
if cmp -s "$SNAPD/old_files_before.txt" "$SNAPD/old_files_after.txt"; then OLDOK="unchanged ($(wc -l < "$SNAPD/old_files_before.txt" | tr -d ' ') files)"
else OLDOK="CHANGED (see old_files_*.txt in $LOGD)"; FAILED="$FAILED old-files-changed"; fi
mkdir -p "$LOGD" && cp "$SNAPD"/old_files_*.txt "$LOGD/" && cp -p "$0" "$LOGD/job_script.sh" && rm -rf "$SNAPD"
{
echo "=================================================================="
echo "SUMMARY nn2_high_q_curves job $JID $(date -u '+%Y-%m-%dT%H:%M:%SZ'): plots only (curves), new run folder $NEWRUN"
echo "  code: $BUNDLE  manifest sha256 $MSHA  commit ${COMMIT:-<none>}"
echo "  old files: $OLDOK"
echo "OUTPUTS:"
for t in png csv json log; do d="$TESTING/$t/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN"; echo "  $d/  ($(find "$d" -type f 2>/dev/null | wc -l | tr -d ' ') files)"; done
P="$TESTING/png/$MODEL/$MAIN_SUB/$ARM_FOLDER/$NEWRUN"
for k in "$P"/*/; do [ -d "$k" ] && printf '    %-42s %4s PNG\n' "$(basename "$k")" "$(find "$k" -name '*.png' | wc -l | tr -d ' ')"; done
N="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"; echo "  TOTAL PNG: $N"
[ "$N" -gt 0 ] || FAILED="$FAILED zeroPNG"
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; else echo "ALL HIGH-Q CURVES OK"; fi
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
grep -q '^ALL HIGH-Q CURVES OK$' "$LOGD/OUTPUTS.txt" || exit 1
exit 0
