#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_hqthr_curves
#$ -q ib.q
#$ -pe smp 4
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_high_q_throughout_curves.sh -- ONE mseas SGE job (Sanaa, 26 Oct 2026): PLOTS ONLY, as CURVES over ALL Nt rungs, of
# the high-q-throughout run run_2026-10-26_2001_rules_g6_20261023 (job 1904083: every simulation / compare / check / q-table stage done,
# every plot stage refused). Both arms (base_picard_no_net, inloop_net_Dk_stop_gate_q0p2), all 7 cases, plus cross-case curves vs q.
# THIS ONE JOB SUPERSEDES the plots-only rerun bundle HOI_nn2_high_q_throughout_plots_rerun_20261026: do NOT run that one.
# Code: HighOrderIntegration/benchmark/high_q_throughout_curves.py. No simulation, no re-pricing; the saved rows are read only.
# Input checks (as the plots-only rerun): R/json/C/job_identity_bundle_*.txt (the ORIGINAL job's identity; never
#   job_identity_plots_rerun_bundle_*.txt) names run_date 2026-10-26, run_time 2001, scheme_rules g6_20261023, the main bundle manifest
#   a1bbb7c4..., arms base + N2loop_Drate_gate20, and is byte-identical to R/log/C/job_1904083/identity.txt; the raw work
#   WR = R/csv/C/all_cases_stop_trace_and_raw_runs/run_2026-10-26_2001_rules_g6_20261023 holds csv/rows_*_M*.csv for each of the 7 cases
#   (list from 'high_q_throughout cases', cross-checked against the list below). WR is hashed before / after (must be unchanged).
# R = D/data/comparators/testing; C = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/high_q_throughout_test_cases.
# BUNDLE: own folder inside the main bundle root D = /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
#   (D/HOI_nn2_high_q_throughout_curves_20261026/: HighOrderIntegration/, scripts/submit_nn2_high_q_throughout_curves.sh,
#   scripts/nn2_high_q_throughout_curves_manifest.sha256). The main bundle's code is never imported or touched; D/scripts/env.sh not sourced.
# Unzip in D (the zip holds the folder), check, dry run, submit:
#   bash: cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator && sha256sum HOI_nn2_high_q_throughout_curves_20261026.zip && unzip -o -q HOI_nn2_high_q_throughout_curves_20261026.zip && rm -f HOI_nn2_high_q_throughout_curves_20261026.zip && cd HOI_nn2_high_q_throughout_curves_20261026 && sha256sum -c --quiet scripts/nn2_high_q_throughout_curves_manifest.sha256 && bash scripts/submit_nn2_high_q_throughout_curves.sh --dry-run && qsub -cwd scripts/submit_nn2_high_q_throughout_curves.sh
#   csh : cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator ; sha256sum HOI_nn2_high_q_throughout_curves_20261026.zip ; unzip -o -q HOI_nn2_high_q_throughout_curves_20261026.zip ; rm -f HOI_nn2_high_q_throughout_curves_20261026.zip ; cd HOI_nn2_high_q_throughout_curves_20261026 ; sha256sum -c --quiet scripts/nn2_high_q_throughout_curves_manifest.sha256 ; bash scripts/submit_nn2_high_q_throughout_curves.sh --dry-run ; qsub -cwd scripts/submit_nn2_high_q_throughout_curves.sh
# --dry-run: every guard, every input, every output folder; writes nothing. Queue ib.q, -pe smp 4, qg-env; never ibamd.q, never h_vmem.
# OUTPUTS (NEWRUN = run_<UTC date>_<HHMM>_rules_g6_20261023_all_rungs_curves; refused if any exists; old run folders never touched):
#   R/{png,csv,json}/C/<case>/<arm folder>/NEWRUN/            per case (7) x arm (base_picard_no_net, inloop_net_Dk_stop_gate_q0p2)
#   R/{png,csv,json,log}/C/all_cases_vs_q/NEWRUN/             cross-case; log: job log copy + OUTPUTS.txt (PNG counts)
#   Old files: every file present before (outside NEWRUN) keeps size + mtime and none vanishes; the ONLY new file allowed outside NEWRUN
#   is an arm README.txt directly in R/png/C/<case>/<arm folder>/ (written when that arm folder is new; the png campaign tree is new).
# Exit: 0 OK; 1 the curves failed / an old file or WR changed / 0 PNG; 2 a guard refused. Dry run: 0 READY, 2 guard.
C_EXPECT=Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/high_q_throughout_test_cases
CASES_EXPECT="buckley_leverett_dense_step_ladder buckley_leverett_longer_time_window_T0p5 buckley_leverett_low_diffusion_sharp_fronts bistable_burgers_two_front_start bistable_burgers_two_front_start_more_diffusive burgers_steep_shock zeldovich_stiff_reaction_control"
ARM_KEYS="base N2loop_Drate_gate20"
ARM_FOLDERS_EXPECT="base_picard_no_net inloop_net_Dk_stop_gate_q0p2"
XCASE=all_cases_vs_q
RULES=g6_20261023
ORIG_JOB=1904083; ORIG_DATE=2026-10-26; ORIG_TIME=2001
ORIG_MSHA=a1bbb7c42d47af9788cdb0cee76d15afbee708e9d4a654ec37dc0c57698b27f7
SUFFIX=all_rungs_curves
ME=submit_nn2_high_q_throughout_curves.sh
BNAME=HOI_nn2_high_q_throughout_curves_20261026
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_high_q_throughout_curves_manifest.sha256
PYMOD=HighOrderIntegration.benchmark.high_q_throughout_curves
GUARDED="HighOrderIntegration/benchmark/high_q_throughout_curves.py HighOrderIntegration/benchmark/high_q_throughout.py HighOrderIntegration/benchmark/high_q_vs_q.py HighOrderIntegration/benchmark/high_q_cost_error.py HighOrderIntegration/benchmark/high_q_plots.py HighOrderIntegration/benchmark/arm_plots.py HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/generalisation.py"
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,32p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
pyq() { ( py_env; "$PY" "$@" ) 2>/dev/null | tr -d '\r'; }
# import gate: the driver imports from THIS bundle (not D's package) and names this job's run-folder suffix
IG="$( (py_env; "$PY" -c 'import importlib, os, sys
m = importlib.import_module(sys.argv[1])
print("from_bundle", os.path.samefile(os.path.dirname(os.path.abspath(m.__file__)), os.path.join("HighOrderIntegration", "benchmark")))
print("suffix", getattr(m, "RUN_SUFFIX", "<none>"))
for n in sys.argv[2:]: importlib.import_module(n)' "$PYMOD" HighOrderIntegration.benchmark.high_q_throughout HighOrderIntegration.benchmark.arm_tree; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$IG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "import gate FAILED ($PYMOD): $(printf '%s\n' "$IG" | grep -v '^rc=' | tail -8)"
[ "$(printf '%s\n' "$IG" | sed -n 's/^from_bundle //p' | tail -1)" = True ] || die "$PYMOD is not imported from $BUNDLE/HighOrderIntegration"
MSUF="$(printf '%s\n' "$IG" | sed -n 's/^suffix //p' | tail -1)"
[ "$MSUF" = "<none>" ] || [ "$MSUF" = "$SUFFIX" ] || die "$PYMOD.RUN_SUFFIX = '$MSUF', this script writes '$SUFFIX'"

# ------------------------------------------------------------------ campaign, cases, arm folders (from the package, cross-checked)
HQ=(-m HighOrderIntegration.benchmark.high_q_throughout)
C="$(pyq "${HQ[@]}" campaign | tail -1)"
[ "$C" = "$C_EXPECT" ] || die "campaign read as '$C' (expected $C_EXPECT)"
mapfile -t CASES < <(pyq "${HQ[@]}" cases | awk '{print $1}' | grep -E '^[A-Za-z0-9_]+$')
[ "${#CASES[@]}" = 7 ] || die "high_q_throughout cases gave ${#CASES[@]} (expected 7)"
[ "$(printf '%s\n' "${CASES[@]}" | LC_ALL=C sort | paste -sd' ' -)" = "$(printf '%s\n' $CASES_EXPECT | LC_ALL=C sort | paste -sd' ' -)" ] \
  || die "high_q_throughout cases '${CASES[*]}' differ from this script's list '$CASES_EXPECT'"
AF="$(pyq -c 'import sys; from HighOrderIntegration.benchmark import arm_tree as A; print(" ".join(A.folder(k) for k in sys.argv[1:]))' $ARM_KEYS | tail -1)"
[ "$AF" = "$ARM_FOLDERS_EXPECT" ] || die "arm_tree folders of '$ARM_KEYS' read as '$AF' (expected '$ARM_FOLDERS_EXPECT')"
read -r -a ARMF <<< "$AF"

# ------------------------------------------------------------------ inputs (read only): job 1904083's run
RUNF="run_${ORIG_DATE}_${ORIG_TIME}_rules_${RULES}"
IDF=""; nid=0
for f in "$TESTING/json/$C"/job_identity_bundle_*.txt; do
  [ -f "$f" ] || continue
  case "$(basename "$f")" in job_identity_plots_rerun_bundle_*) continue ;; esac
  [ "$(sed -n 's/^run_date //p' "$f" | tr -d '\r') $(sed -n 's/^run_time //p' "$f" | tr -d '\r')" = "$ORIG_DATE $ORIG_TIME" ] || continue
  IDF="$f"; nid=$((nid+1))
done
[ "$nid" = 1 ] || die "expected ONE identity $TESTING/json/$C/job_identity_bundle_*.txt with run_date $ORIG_DATE / run_time $ORIG_TIME (found $nid)"
LOG0="$TESTING/log/$C/job_$ORIG_JOB"
[ "$(sed -n 's/^scheme_rules //p' "$IDF" | tr -d '\r')" = "$RULES" ] || die "$IDF: scheme_rules is not $RULES"
[ "$(sed -n 's/^manifest_sha256 //p' "$IDF" | tr -d '\r')" = "$ORIG_MSHA" ] || die "$IDF names another bundle manifest (expected $ORIG_MSHA)"
ARMS0="$(sed -n 's/^arms //p' "$IDF" | tr -d '\r')"
[ "$(printf '%s' "$ARMS0" | tr ';' '\n' | sed 's/=.*//' | paste -sd, -)" = "base,N2loop_Drate_gate20" ] || die "$IDF arms read as '$ARMS0'"
[ -f "$LOG0/identity.txt" ] || die "job $ORIG_JOB's own identity copy is missing: $LOG0/identity.txt"
cmp -s "$IDF" "$LOG0/identity.txt" || die "$IDF differs from $LOG0/identity.txt: run $RUNF was not written by job $ORIG_JOB"
WR="$TESTING/csv/$C/all_cases_stop_trace_and_raw_runs/$RUNF"
[ -d "$WR" ] || die "no raw work folder $WR"
bad=""; PLAN=""
for c in "${CASES[@]}"; do
  n="$(ls "$WR/$c/csv"/rows_*_M*.csv 2>/dev/null | wc -l | tr -d ' ')"
  [ "$n" -gt 0 ] || bad="$bad
    $c: no csv/rows_*_M*.csv in $WR/$c"
  PLAN="$PLAN
    $c: $n rows files"
done
[ -z "$bad" ] || die "the raw work of $RUNF is incomplete:$bad"

RUN_DATE="$(date -u +%Y-%m-%d)"; RUN_TIME="$(date -u +%H%M)"
NEWRUN="run_${RUN_DATE}_${RUN_TIME}_rules_${RULES}_${SUFFIX}"
OUTD=()
for c in "${CASES[@]}"; do for a in "${ARMF[@]}"; do for t in png csv json; do OUTD+=("$TESTING/$t/$C/$c/$a/$NEWRUN"); done; done; done
for t in png csv json log; do OUTD+=("$TESTING/$t/$C/$XCASE/$NEWRUN"); done
for d in "${OUTD[@]}"; do [ -e "$d" ] && die "the run folder $d exists already (never overwritten; resubmit in a minute)"; done
LOGD="$TESTING/log/$C/$XCASE/$NEWRUN"
echo "=================================================================="
echo "nn2_hqthr_curves: PLOTS ONLY, curves over all Nt rungs (ib.q, -pe smp 4); job $JID; new run folder $NEWRUN"
echo "  supersedes                  : HOI_nn2_high_q_throughout_plots_rerun_20261026 (do not run that one)"
echo "  bundle (code)               : $BUNDLE   commit ${COMMIT:-<no DEPLOYED_COMMIT.txt>}"
echo "  guards                      : manifest $MN files OK (sha256 $MSHA), no unlisted .py, no CRLF, imports from the bundle"
echo "  run read (job $ORIG_JOB)      : $RUNF  (identity $IDF == $LOG0/identity.txt)"
echo "  raw work (read only)        : $WR$PLAN"
echo "  arms                        : base -> ${ARMF[0]}; N2loop_Drate_gate20 -> ${ARMF[1]}"
echo "=================================================================="
CMD=(-m "$PYMOD" --raw "$WR" --root "$TESTING" --job-id "$JID" --run-date "$RUN_DATE" --run-time "$RUN_TIME")
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes:"
  for d in "${OUTD[@]}"; do echo "  $d/"; done
  ( py_env; "$PY" "${CMD[@]}" --dry-run ); rc=$?
  [ "$rc" = 0 ] || exit "$rc"
  echo "submit (from $BUNDLE; bash or csh):  qsub -cwd scripts/$ME"
  echo "READY (dry run: nothing drawn, nothing written, nothing submitted)"; exit 0
fi

# ------------------------------------------------------------------ job
echo "start $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JOB_ID on $(hostname) NSLOTS=${NSLOTS:-unset}"
SNAPD="$(mktemp -d "${TMPDIR:-/tmp}/nn2_hqthr_curves_${JID}_XXXX")" || die "mktemp failed"
ROOTS=(); for t in png csv json log; do ROOTS+=("$TESTING/$t/$C"); done
snap() { for d in "${ROOTS[@]}"; do [ -d "$d" ] && find "$d" -type f ! -path "*$NEWRUN*" -printf '%s %T@ %p\n'; done | LC_ALL=C sort -u; }
# allowed NEW files outside NEWRUN: only R/png/C/<case>/<arm folder>/README.txt (the arm README written when the arm folder is new)
ALLOWED_NEW="$(for c in "${CASES[@]}"; do for a in "${ARMF[@]}"; do echo "$TESTING/png/$C/$c/$a/README.txt"; done; done | LC_ALL=C sort -u)"
old_check() {   # $1 before, $2 after (lines 'size mtime path'): every old file unchanged (same size + mtime, none deleted); new: allowed list only
  CHANGED="$(LC_ALL=C comm -23 "$1" "$2")"
  NEWF="$(LC_ALL=C comm -13 <(cut -d' ' -f3- "$1" | LC_ALL=C sort -u) <(cut -d' ' -f3- "$2" | LC_ALL=C sort -u))"
  NEWBAD="$(LC_ALL=C comm -23 <(printf '%s\n' "$NEWF" | grep -v '^$' | LC_ALL=C sort -u) <(printf '%s\n' "$ALLOWED_NEW"))"
  NEWOK="$(printf '%s\n' "$NEWF" | grep -c .)"
}
tsha() { ( cd "$1" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ); }
snap > "$SNAPD/old_files_before.txt"
tsha "$WR" > "$SNAPD/raw_work_sha256_before.txt" || die "cannot hash $WR"
echo "snapshot: $(wc -l < "$SNAPD/old_files_before.txt" | tr -d ' ') old files listed; raw work $(wc -l < "$SNAPD/raw_work_sha256_before.txt" | tr -d ' ') files hashed"
( py_env; echo "+ $PY $(printf '%q ' "${CMD[@]}")"; "$PY" "${CMD[@]}" ) 2>&1 | tee "$SNAPD/job.log"; rc=${PIPESTATUS[0]}
snap > "$SNAPD/old_files_after.txt"
tsha "$WR" > "$SNAPD/raw_work_sha256_after.txt"
FAILED=""; [ "$rc" = 0 ] || FAILED="$FAILED curves(exit $rc)"
old_check "$SNAPD/old_files_before.txt" "$SNAPD/old_files_after.txt"
if [ -z "$CHANGED" ]; then OLDOK="unchanged ($(wc -l < "$SNAPD/old_files_before.txt" | tr -d ' ') files)"
else OLDOK="CHANGED or DELETED: $(printf '%s\n' "$CHANGED" | grep -c .) (see old_files_*.txt in $LOGD; first: $(printf '%s\n' "$CHANGED" | head -3 | cut -d' ' -f3- | paste -sd' ' -))"; FAILED="$FAILED old-files-changed"; fi
if [ -z "$NEWBAD" ]; then NEWMSG="$NEWOK new (only arm README.txt allowed)"
else NEWMSG="UNEXPECTED new files outside $NEWRUN: $(printf '%s\n' "$NEWBAD" | grep -c .) (first: $(printf '%s\n' "$NEWBAD" | head -3 | paste -sd' ' -))"; FAILED="$FAILED unexpected-new-files"; fi
if cmp -s "$SNAPD/raw_work_sha256_before.txt" "$SNAPD/raw_work_sha256_after.txt"; then RAWOK="unchanged (sha256 of $(wc -l < "$SNAPD/raw_work_sha256_before.txt" | tr -d ' ') files)"
else RAWOK="CHANGED (see raw_work_sha256_*.txt in $LOGD)"; FAILED="$FAILED raw-work-changed"; fi
mkdir -p "$LOGD" && cp "$SNAPD"/old_files_*.txt "$SNAPD"/raw_work_sha256_*.txt "$SNAPD/job.log" "$LOGD/" && cp -p "$0" "$LOGD/job_script.sh" && rm -rf "$SNAPD"
{
echo "=================================================================="
echo "SUMMARY nn2_hqthr_curves job $JID $(date -u '+%Y-%m-%dT%H:%M:%SZ'): plots only (curves, all rungs), new run folder $NEWRUN"
echo "  read: $RUNF of job $ORIG_JOB  ($WR)"
echo "  code: $BUNDLE  manifest sha256 $MSHA  commit ${COMMIT:-<none>}"
echo "  old files: $OLDOK"
echo "  new files outside the run folder: $NEWMSG"
echo "  raw work : $RAWOK"
echo "OUTPUTS:"
for t in png csv json log; do d="$TESTING/$t/$C/$XCASE/$NEWRUN"; echo "  $d/  ($(find "$d" -type f 2>/dev/null | wc -l | tr -d ' ') files)"; done
P="$TESTING/png/$C/$XCASE/$NEWRUN"
echo "  cross-case PNG per kind:"
for k in "$P"/*/; do [ -d "$k" ] && printf '    %-42s %4s PNG\n' "$(basename "$k")" "$(find "$k" -name '*.png' | wc -l | tr -d ' ')"; done
NX="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"; echo "    cross-case total                           $NX PNG"
N="$NX"
echo "  per (case, arm) PNG (csv / json beside them under csv/ and json/):"
for c in "${CASES[@]}"; do for a in "${ARMF[@]}"; do
  Q="$TESTING/png/$C/$c/$a/$NEWRUN"; n="$(find "$Q" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"; N=$((N+n))
  printf '    %-48s %-30s %4s PNG\n' "$c" "$a" "$n"
done; done
echo "  TOTAL PNG: $N"
[ "$N" -gt 0 ] || FAILED="$FAILED zeroPNG"
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; else echo "ALL HIGH-Q THROUGHOUT CURVES OK"; fi
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
grep -q '^ALL HIGH-Q THROUGHOUT CURVES OK$' "$LOGD/OUTPUTS.txt" || exit 1
exit 0
