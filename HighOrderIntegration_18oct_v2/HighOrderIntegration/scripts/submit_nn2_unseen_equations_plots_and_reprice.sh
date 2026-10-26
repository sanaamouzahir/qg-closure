#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_unseen_plots
#$ -q ib.q
#$ -pe smp 8
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_unseen_equations_plots_and_reprice.sh -- ONE mseas SGE job (26 Oct 2026, Sanaa approved the tree): the missing
# per-arm PNG tree of the unseen-equation campaign (Fisher-KPP, Zeldovich, Buckley-Leverett, traffic flow, cubic flux) for the rule sets
# g6 (job 1903872), g7 and g8 (job 1904010), and the g7 / g8 rows RE-PRICED on the campaign's shared tables (job 1903872's, the ones g6
# was priced on). No simulation, no price measurement. Both jobs skipped every plot because their compare at M = 256 lacked
# --allow-resolution-check-256 (docs/INCIDENT_LOG.md 2026-10-26); job 1904010 priced g7 / g8 on newly measured tables.
# Per rule set and equation:
#   g6     : rows + ledger sidecars COPIED byte for byte (they are on the shared tables already)
#   g7, g8 : benchmark/recost_rows --reprice-from-price-dir <1904010's own tables> --price-dir <shared tables>: the own tables must
#            reproduce every row's Cmeas and C_*_work exactly, the target Cmeas is checked by an independent recomputation (rel 1e-9);
#            the old costs stay in the rows as <col>_ownprice; the 1904010 rows themselves are never touched
#   then   : evaluate compare at M 256 and M 1024 (empty comparator folder, as job 1903872), recost_rows --verify-only, check-rows
#            (cost convention + rule set + every arm), cost breakdown, generalisation plots (the unchanged plot code: arm_plots vs-base
#            kinds + order / largest-stable-step canvases); 0 PNG in any arm folder = FAILED
# The g7 / g8 plots are drawn from the RE-PRICED rows (Sanaa, 26 Oct), so every cost axis of the three rule sets uses the same tables.
# BUNDLE: own folder D/HOI_nn2_unseen_equations_plots_and_reprice_20261026/; D/scripts/env.sh is READ in a subshell, never sourced.
# Reads only: the g6 rows / sidecars / shared tables (D/data/comparators/testing/NN2_generalisation_high_q_test_cases_raw_work/
#   run_2026-10-23_rules_g6_20261023/), the 1904010 rows / sidecars / own tables / references, D/models/{n2_v3,n2_v3_loop1}/manifest.json
#   (MAC per point of the nets, sha256-pinned). Writes: the tree below only; refuses when any of its folders exists already.
# OUTPUT TREE (R = D/data/comparators/testing; C = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/NN2_generalisation_high_q_test_cases;
#   RAW = R/csv/C/all_cases_stop_trace_and_raw_runs; <run> = run_2026-10-23_2222_rules_g6_20261023 | run_2026-10-25_2341_rules_g7_20261024 |
#   run_2026-10-25_2341_rules_g8_20261025):
#   RAW/run_2026-10-23_2222_rules_g6_20261023_tables_for_plots/<equation>/{csv,json}
#   RAW/run_2026-10-25_2341_rules_g7_20261024_repriced_on_g6_shared_price_tables/<equation>/{csv,json}
#   RAW/run_2026-10-25_2341_rules_g8_20261025_repriced_on_g6_shared_price_tables/<equation>/{csv,json}
#   R/{png,csv,json}/C/<equation>/<arm folder>/<run>/<kind>/<group>/...           (8 arms x 5 equations x 3 rule sets)
#   R/csv/C/<equation>/all_arms_side_by_side/<run>/cost_breakdown_by_convention.csv
#   R/log/Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/unseen_equations_plots_and_reprice/job_<id>/   (OUTPUTS.txt: paths + PNG counts)
#   R/json/Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/unseen_equations_plots_and_reprice/job_identity_bundle_<sha16>.txt
# Submit from this bundle folder (bash or csh):   qsub -cwd scripts/submit_nn2_unseen_equations_plots_and_reprice.sh
# Resume: the same line (stage markers kept). Every guard + every folder, nothing run:   bash <this> --dry-run
# Queue ib.q, -pe smp 8, qg-env; never ibamd.q, never h_vmem. Estimated wall < 1 h (tables and plots only).
# Exit: 0 every stage OK; 1 a stage FAILED (or an arm folder with 0 PNG); 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_unseen_equations_plots_and_reprice.sh
BNAME=HOI_nn2_unseen_equations_plots_and_reprice_20261026
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_unseen_equations_plots_and_reprice_manifest.sha256
REQ_CONV=nofeat_nobk_arith_v1
G6R=g6_20261023; G7R=g7_20261024; G8R=g8_20261025
G6_DATE=2026-10-23; G6_TIME=2222; GN_DATE=2026-10-25; GN_TIME=2341           # the run stamps of jobs 1903872 and 1904010 (identity files, checked)
SUB_J=unseen_equations_plots_and_reprice
NET_SHA_PIN="n2_v3/manifest.json 095832d07e7d511da016fd25d008a349b31f6e5de7b43a590635ef52d86e829a
n2_v3_loop1/manifest.json a01b5008914246cdef379ec253d8fefcfa51850487ac5bc03d3b277ce0a4e05c"
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,44p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
R="$D/data/comparators/testing"; MODEL=Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only; C="$MODEL/NN2_generalisation_high_q_test_cases"
RAW="$R/csv/$C/all_cases_stop_trace_and_raw_runs"
G6W="$R/NN2_generalisation_high_q_test_cases_raw_work/run_2026-10-23_rules_g6_20261023"; SHARED="$G6W/price_tables"
G6ID="$R/json/$C/job_identity_rules_${G6R}.txt"
OWNP="$RAW/run_${GN_DATE}_${GN_TIME}_price_tables"; REFS="$RAW/run_${GN_DATE}_${GN_TIME}_reference_solutions"
declare -A SRC=([$G6R]="$G6W" [$G7R]="$RAW/run_${GN_DATE}_${GN_TIME}_rules_$G7R" [$G8R]="$RAW/run_${GN_DATE}_${GN_TIME}_rules_$G8R")
declare -A RUNF=([$G6R]="run_${G6_DATE}_${G6_TIME}_rules_$G6R" [$G7R]="run_${GN_DATE}_${GN_TIME}_rules_$G7R" [$G8R]="run_${GN_DATE}_${GN_TIME}_rules_$G8R")
declare -A RDATE=([$G6R]="$G6_DATE" [$G7R]="$GN_DATE" [$G8R]="$GN_DATE"); declare -A RTIME=([$G6R]="$G6_TIME" [$G7R]="$GN_TIME" [$G8R]="$GN_TIME")
declare -A TD=([$G6R]="$RAW/${RUNF[$G6R]}_tables_for_plots" [$G7R]="$RAW/${RUNF[$G7R]}_repriced_on_g6_shared_price_tables" [$G8R]="$RAW/${RUNF[$G8R]}_repriced_on_g6_shared_price_tables")
NOCMP="$RAW/run_2026-10-26_unseen_plots_no_comparator_rows"
# ------------------------------------------------------------------ guards: bundle
miss=""
for f in "$MANIFEST" "$BUNDLE/DEPLOYED_COMMIT.txt" "$D/scripts/env.sh" "$G6ID"; do [ -f "$f" ] || miss="$miss $f"; done
for d in "$SHARED/csv" "$OWNP/csv" "$REFS" "${SRC[$G6R]}" "${SRC[$G7R]}" "${SRC[$G8R]}"; do [ -d "$d" ] || miss="$miss $d/"; done
for p in $(printf '%s\n' "$NET_SHA_PIN" | awk '{print $1}'); do [ -f "$D/models/$p" ] || miss="$miss $D/models/$p"; done
[ -z "$miss" ] || die "missing:$miss"
CR=$'\r'
grep -qU "$CR" "$0" && die "CRLF line endings in $0"
grep -qU "$CR" "$MANIFEST" && die "CRLF line endings in $MANIFEST"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$MANIFEST")"
mbad="$(cd "$BUNDLE" && LC_ALL=C sha256sum -c "$MANIFEST" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "bundle files do not match $MANIFEST_REL (stale or mixed deploy; nothing runs):
$mbad"
extra="$(cd "$BUNDLE" && LC_ALL=C comm -23 <(find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort) \
                                  <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -40)"
[ -z "$extra" ] || die "package .py files NOT in $MANIFEST_REL (stale extra modules):
$extra"
for f in "scripts/$ME" DEPLOYED_COMMIT.txt HighOrderIntegration/benchmark/recost_rows.py HighOrderIntegration/benchmark/generalisation.py \
         HighOrderIntegration/benchmark/arm_plots.py HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/group.py; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy scripts/$ME"
[ -d "$BUNDLE/models" ] && die "this bundle holds a models/ folder: refused"
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
COMMIT="$(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"
while read -r f want; do
  got="$(sha256sum "$D/models/$f" | cut -c1-64)"; [ "$got" = "$want" ] || die "net manifest $D/models/$f has sha256 $got, the production pin is $want"
done <<< "$NET_SHA_PIN"
[ "$(sed -n 's/^run_date //p' "$G6ID")" = "$G6_DATE" ] && [ "$(sed -n 's/^run_time //p' "$G6ID")" = "$G6_TIME" ] || die "$G6ID does not name run $G6_DATE $G6_TIME"
ENVV="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "$HOI_BACKEND $HOI_EXPECT_BACKEND $HOI_DATA_BACKEND $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS" ) 2>/dev/null | tail -1)"
[ "$ENVV" = "banded banded banded 1 1 1" ] || die "the main bundle's scripts/env.sh now sets '$ENVV' (expected 'banded banded banded 1 1 1')"
py_env() {
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || { echo "no venv"; exit 2; }; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_MODELS="$D/models" HOI_REF_DIR="$REFS" HOI_REF_NOBUILD=1 HOI_RESULTS="$RAW/run_2026-10-26_unseen_plots_package_results_scratch"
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
GEN=(-m HighOrderIntegration.benchmark.generalisation)
IG="$( (py_env; export HOI_PY_TARGET=3.11; "$PY" -m HighOrderIntegration.benchmark.import_gate $([ "$DRY_RUN" = 1 ] && echo --torch-optional) \
       && "$PY" -c 'import importlib, sys
for m in sys.argv[1:]: importlib.import_module(m)
print("stage modules import OK")' HighOrderIntegration.benchmark.generalisation HighOrderIntegration.benchmark.recost_rows HighOrderIntegration.benchmark.cost_convention_breakdown \
         HighOrderIntegration.benchmark.arm_tree HighOrderIntegration.benchmark.arm_plots HighOrderIntegration.benchmark.rejected_regime_investigation; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$IG")" = 0 ] || die "import gate FAILED: $(printf '%s\n' "$IG" | grep -v '^rc=' | tail -8)"
COST_TAG="$(pyq -c 'from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)' | tail -1)"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '$COST_TAG', required '$REQ_CONV'"
REPRICE_OK="$(pyq -c 'import inspect; from HighOrderIntegration.benchmark import recost_rows as RR; print("own_dir" in inspect.signature(RR.run).parameters)' | tail -1)"
[ "$REPRICE_OK" = True ] || die "benchmark/recost_rows.py has no re-price mode (--reprice-from-price-dir)"
mapfile -t CASE_LINES < <(pyq "${GEN[@]}" cases | grep -E '^[a-z0-9_]+ G[A-Za-z0-9]+ G[A-Za-z0-9]+hiM F[0-9]+$')
[ "${#CASE_LINES[@]}" = 5 ] || die "generalisation cases gave ${#CASE_LINES[@]} cases (expected 5)"
ARMS_TABLE="$(pyq "${GEN[@]}" arms | grep '=' | tail -1)"
declare -A ARMS=()
for t in $G6R $G7R $G8R; do ARMS[$t]="$(pyq -m HighOrderIntegration.benchmark.rejected_regime_investigation with-rules "$ARMS_TABLE" "$t" | tail -1)"; [[ "${ARMS[$t]}" == *"rules_v=$t"* ]] || die "arm string for $t unreadable"; done
KEYS_CSV="$(pyq -c 'import sys
from HighOrderIntegration.benchmark import arm_tree as AT
print(",".join(AT.arm_keys(sys.argv[1])))' "$ARMS_TABLE" | tail -1)"
IFS=',' read -r -a KEYS <<< "$KEYS_CSV"; [ "${#KEYS[@]}" = 8 ] || die "expected 8 arms, got [$KEYS_CSV]"
FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS_TABLE")"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }
# every source rows file present with its sidecars; the g7 / g8 rows carry their own tables' sha (checked per row by recost_rows)
for t in $G6R $G7R $G8R; do
  for l in "${CASE_LINES[@]}"; do set -- $l
    for gm in "$2:256" "$3:1024"; do f="${SRC[$t]}/$1/csv/rows_${gm%%:*}_M${gm##*:}.csv"; [ -s "$f" ] || die "missing source rows $f"; done
    [ -d "${SRC[$t]}/$1/json/ledger" ] || die "missing ledger sidecars ${SRC[$t]}/$1/json/ledger"
  done
done
# nothing of the tree may exist yet (a resume excepted: the identity file of THIS bundle)
IDF="$R/json/$MODEL/$SUB_J/job_identity_bundle_${MSHA:0:16}.txt"; DONE="$RAW/run_2026-10-26_unseen_plots_stage_done"; LOGD="$R/log/$MODEL/$SUB_J/job_$JID"
IDENT="manifest_sha256 $MSHA
shared_prices $SHARED $(cd "$SHARED" && find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64)
own_prices $OWNP $(cd "$OWNP" && find . -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64)
runs ${RUNF[$G6R]} ${RUNF[$G7R]} ${RUNF[$G8R]}
arms $ARMS_TABLE"
if [ -f "$IDF" ]; then [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs (diff it)"; RESUME=1
else
  RESUME=0; ex=""
  for t in $G6R $G7R $G8R; do
    [ -e "${TD[$t]}" ] && ex="$ex ${TD[$t]}"
    for l in "${CASE_LINES[@]}"; do set -- $l
      [ -e "$R/csv/$C/$1/all_arms_side_by_side/${RUNF[$t]}" ] && ex="$ex $R/csv/$C/$1/all_arms_side_by_side/${RUNF[$t]}"
      for k in "${KEYS[@]}"; do for ty in png csv json; do d="$R/$ty/$C/$1/$(afolder "$k")/${RUNF[$t]}"; [ -e "$d" ] && ex="$ex $d"; done; done
    done
  done
  [ -z "$ex" ] || die "folders of this job's tree exist already (never overwritten):$ex"
fi
echo "=================================================================="
echo "nn2_unseen_plots job $JID  (ONE job: ib.q, -pe smp ${NSLOTS:-8}, qg-env; no simulation, no price measurement)"
echo "  bundle  : $BUNDLE   commit $COMMIT"
echo "  guards  : manifest $MN files OK (sha256 $MSHA), no unlisted .py, no models/ here; nets' manifests pinned; env.sh values read"
echo "  shared tables (target, read only): $SHARED"
echo "  1904010 own tables (source of the re-price, read only): $OWNP"
for t in $G6R $G7R $G8R; do echo "  $t: rows ${SRC[$t]} -> tables ${TD[$t]}  -> run folder ${RUNF[$t]}"; done
echo "  arms    : $(for k in "${KEYS[@]}"; do printf '%s ' "$(afolder "$k")"; done)"
echo "  resume  : $([ "$RESUME" = 1 ] && echo YES || echo no)"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$DONE" "$NOCMP" "${TD[$G6R]}" "${TD[$G7R]}" "${TD[$G8R]}"; do echo "  $d"; done
  for t in $G6R $G7R $G8R; do for l in "${CASE_LINES[@]}"; do set -- $l
    echo "  ${TD[$t]}/$1/{csv,json}"; echo "  $R/csv/$C/$1/all_arms_side_by_side/${RUNF[$t]}"
    for k in "${KEYS[@]}"; do for ty in png csv json; do echo "  $R/$ty/$C/$1/$(afolder "$k")/${RUNF[$t]}"; done; done
  done; done
  echo "re-price dry run of every g7 / g8 equation (all checks, nothing written):"
  for t in $G7R $G8R; do for l in "${CASE_LINES[@]}"; do set -- $l
    out="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.recost_rows --src "${SRC[$t]}/$1" --dst "${TD[$t]}/$1" --price-dir "$SHARED" --reprice-from-price-dir "$OWNP" --dry-run; echo "rc=$?") 2>&1 | tr -d '\r')"
    [ "$(gate_rc "$out")" = 0 ] || die "re-price dry run $t $1 FAILED: $(printf '%s\n' "$out" | grep -v '^rc=' | tail -2)"
    printf '  %s %s: %s\n' "$t" "$1" "$(printf '%s\n' "$out" | grep 'rows on' | sed 's/^recost: //')"
  done; done
  echo "submit (from $BUNDLE; bash or csh):  qsub -cwd scripts/$ME"
  echo "READY (dry run: guards passed; nothing written, nothing submitted)"; exit 0
fi
# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
set +m 2>/dev/null
echo "start   : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JID on $(hostname)"
mkdir -p "$LOGD" "$DONE" "$NOCMP" "$(dirname "$IDF")" || die "cannot create the output folders"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
cp -p "$0" "$LOGD/job_script.sh" 2>/dev/null; printf '%s\n' "$IDENT" > "$LOGD/identity.txt"
FAILF="$LOGD/failed_stages.txt"; : >> "$FAILF"
stage() {
  local name="$1" log="$2"; shift 2
  if [ -f "$DONE/$name.ok" ]; then echo "---------------- stage $name: DONE-EARLIER"; return 0; fi
  echo "---------------- stage $name: $(date -u '+%H:%M:%SZ') python $*"
  ( py_env; "$PY" "$@" ) > "$LOGD/$log" 2>&1; local rc=$?
  tail -2 "$LOGD/$log" | sed "s/^/    [$name] /"
  if [ "$rc" = 0 ]; then date -u > "$DONE/$name.ok"; echo "  stage $name OK"; else echo "  stage $name FAILED (rc $rc; log $LOGD/$log)"; echo "$name" >> "$FAILF"; fi
  return "$rc"
}
for t in $G6R $G7R $G8R; do
  for l in "${CASE_LINES[@]}"; do
    set -- $l; CASE="$1"; LO="$2"; HI="$3"; S="${SRC[$t]}/$CASE"; T="${TD[$t]}/$CASE"; ok=1
    # tables: g6 copied byte for byte; g7 / g8 re-priced on the shared tables
    if [ "$t" = "$G6R" ]; then
      if [ ! -f "$DONE/copy_${t}_$CASE.ok" ]; then
        mkdir -p "$T/csv" "$T/json" && cp -p "$S"/csv/rows_*.csv "$T/csv/" && cp -rp "$S/json/ledger" "$T/json/" \
          && ( cd "$S" && ls csv/rows_*.csv | xargs sha256sum; find json/ledger -type f | LC_ALL=C sort | xargs sha256sum ) > "$LOGD/copy_${t}_$CASE.sha256" \
          && ( cd "$T" && sha256sum -c --quiet "$LOGD/copy_${t}_$CASE.sha256" ) && date -u > "$DONE/copy_${t}_$CASE.ok" \
          || { echo "  copy $t $CASE FAILED"; echo "copy_${t}_$CASE" >> "$FAILF"; ok=0; }
      fi
    else
      stage "reprice_${t}_$CASE" "reprice_${t}_$CASE.log" -m HighOrderIntegration.benchmark.recost_rows --src "$S" --dst "$T" --price-dir "$SHARED" \
            --reprice-from-price-dir "$OWNP" || ok=0
    fi
    [ "$ok" = 1 ] || continue
    for gm in "$LO:256" "$HI:1024"; do
      g="${gm%%:*}"; m="${gm##*:}"; x=(); [ "$m" = 256 ] && x=(--allow-resolution-check-256)
      stage "compare_${t}_${g}_M$m" "compare_${t}_${g}_M$m.log" "${GEN[@]}" evaluate compare "$T/csv/rows_${g}_M${m}.csv" --group "$g" --M "$m" "${x[@]}" \
            --comparators "$NOCMP" --csv-prefix "$T/csv/compare_${g}_M${m}" || ok=0
    done
    [ "$ok" = 1 ] || { echo "$t $CASE: a compare failed: verify / plots skipped"; echo "skipped_${t}_$CASE" >> "$FAILF"; continue; }
    BK="$R/csv/$C/$CASE/all_arms_side_by_side/${RUNF[$t]}"; mkdir -p "$BK"
    stage "verify_${t}_$CASE" "verify_${t}_$CASE.log" -m HighOrderIntegration.benchmark.recost_rows --dst "$T" --verify-only || continue
    stage "check_rows_${t}_$CASE" "check_rows_${t}_$CASE.log" "${GEN[@]}" check-rows "$T/csv" "${ARMS[$t]}" "$REQ_CONV" "$t" || continue
    stage "breakdown_${t}_$CASE" "breakdown_${t}_$CASE.log" -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$T/csv" --out "$BK/cost_breakdown_by_convention.csv"
    stage "plots_${t}_$CASE" "plots_${t}_$CASE.log" "${GEN[@]}" plots --tables "$T/csv" --case "$CASE" --root "$R" --job-id "$JID" \
          --run-date "${RDATE[$t]}" --run-time "${RTIME[$t]}" --arms "${ARMS[$t]}"
  done
done
PNGL=""
for t in $G6R $G7R $G8R; do for l in "${CASE_LINES[@]}"; do set -- $l
  for k in "${KEYS[@]}"; do
    P="$R/png/$C/$1/$(afolder "$k")/${RUNF[$t]}"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
    PNGL="$PNGL
  [$t] $1  $(afolder "$k"): $n PNG  $P"; [ "$n" -gt 0 ] || echo "zeroPNG:$t/$1/$(afolder "$k")" >> "$FAILF"
  done
done; done
FAILED="$(sort -u "$FAILF" | paste -sd' ' -)"
{
echo "=================================================================="
echo "SUMMARY job $JID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "OUTPUTS:"
for d in "$IDF" "$LOGD" "${TD[$G6R]}" "${TD[$G7R]}" "${TD[$G8R]}"; do echo "  $d"; done
for t in $G6R $G7R $G8R; do for l in "${CASE_LINES[@]}"; do set -- $l; echo "  $R/csv/$C/$1/all_arms_side_by_side/${RUNF[$t]}"; done; done
echo "per-arm plot folders (png; csv / json beside them):$PNGL"
[ -z "$FAILED" ] && echo "ALL STAGES OK" || echo "FAILED: $FAILED"
echo "code folder (never touch while running): $BUNDLE"
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
[ -z "$FAILED" ] && exit 0
exit 1
