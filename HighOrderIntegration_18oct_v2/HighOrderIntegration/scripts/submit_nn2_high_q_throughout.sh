#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_highq_thr
#$ -q ib.q
#$ -pe smp 48
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_high_q_throughout.sh -- ONE mseas SGE job (26 Oct 2026, Sanaa approved the cases of PLAN_1D_HIGH_Q_THROUGHOUT_20261025):
# full-T simulations of the HIGH-q-THROUGHOUT test cases (benchmark/high_q_throughout.py; groups ml/training/splits.HQ_CASES), where the
# Picard contraction rate q is predicted to stay high on every rung of the ladder and all through the run:
#   1 Buckley-Leverett, dense step ladder (M 1024 + M 256)        2 Buckley-Leverett, longer window T = 0.5 (M 1024)
#   3 Buckley-Leverett, low diffusion, sharper fronts (M 1024)   4 bistable Burgers from two fronts (M 1024 + M 256)
#   4b the same, more diffusive (M 1024)                         5 Burgers steep shock (M 512 + M 1024)
#   6 Zeldovich r = 40, reaction-only NEGATIVE CONTROL (M 256)
# TWO arms, the g6 best: base_picard_no_net (Plain Picard) and inloop_net_Dk_stop_gate_q0p2 (n2_v3_loop1, D_k stop, gate q_Phi > 0.2),
# both with rules_v=g6_20261023 appended to the arm_tree.py table spec; cost convention nofeat_nobk_arith_v1; nets = the production
# n2_v3_loop1 (sha256 pinned, read on mseas 26 Oct). No retraining, no comparator rows (every canvas is arm vs base).
# PRICES: every (family, M) this job needs already has a SHARED table: F3 M512/M1024 and F4 M256/M1024 in the main campaign's tables
#   (R/Step1_NoML_Step2_NNcorrection_Step3_NNest/prices), F8 M256/M1024 and F9 M256 in the unseen-equation campaign's tables (job 1903872,
#   R/NN2_generalisation_high_q_test_cases_raw_work/run_2026-10-23_rules_g6_20261023/price_tables). Both folders are COPIED once into this
#   job's own folder (file-name collision = refused), sha256-checked before and after; evaluate prices --no-new-tables (a missing table =
#   refused, never measured; only missing net keys of the arms may be appended to the COPY). The shared folders are never written.
# REFERENCES: Radau (refcache.build, the generalisation campaign's path), every setting, into this job's own reference folder.
# OUTPUT TREE (R = D/data/comparators/testing; C = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/high_q_throughout_test_cases;
#   <run> = run_<UTC date>_<HHMM>_rules_g6_20261023 of the first job; <stamp> = <UTC date>_<HHMM>):
#   R/{png,csv,json}/C/<case words>/<arm folder>/<run>/<kind>/<group words>/...      plots + per-arm tables (generalisation's plot code)
#   R/csv/C/<case words>/all_arms_side_by_side/<run>/{q_per_rung_and_time_thirds,equal_error_per_rung}.{csv,md}, cost_breakdown_by_convention.csv
#   R/csv/C/all_cases_side_by_side/<run>/per_pass_stop_trace/{csv,json}               per-pass trace (q over time), every cell x 2 arms
#   R/csv/C/all_cases_stop_trace_and_raw_runs/<run>/{<case words>/csv,no_comparator_rows}   raw rows, ledger sidecars, compare tables
#   R/csv/C/all_cases_stop_trace_and_raw_runs/run_<stamp>_{reference_solutions,price_tables_shared_copy}/
#   R/log/C/job_<id>/  every stage log, OUTPUTS.txt (paths + PNG count per (case, arm) folder)
#   R/json/C/job_identity_bundle_<manifest sha 16>.txt   resume identity
# BUNDLE: own folder D/HOI_nn2_high_q_throughout_20261026/ inside the main bundle root D; D/scripts/env.sh is READ in a subshell, never sourced.
# Submit from this bundle folder (bash or csh):   qsub -cwd scripts/submit_nn2_high_q_throughout.sh
# Resume: the same line (stage markers kept; ladders skip written rows). Every guard + every folder, nothing run:   bash <this> --dry-run
# Queue ib.q, -pe smp 48, qg-env; never ibamd.q, never h_vmem. Estimated wall ~1.5 h (references ~0.3 h, prices ~0.1 h, trace ~0.4 h,
#   full-T ~0.5 h, tables + plots ~0.2 h).
# Exit: 0 every stage OK; 1 a stage FAILED (or a (case, arm) folder with 0 PNG); 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_high_q_throughout.sh
BNAME=HOI_nn2_high_q_throughout_20261026
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_high_q_throughout_manifest.sha256
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
REQ_CONV=nofeat_nobk_arith_v1
REQ_RULES=g6_20261023
CAMPAIGN=high_q_throughout_test_cases
CELLS_REL=HighOrderIntegration/benchmark/high_q_throughout_cells_20261026.json
EXPECT_KEYS="base,N2loop_Drate_gate20"
NET_SHA_PIN="n2_v3_loop1/manifest.json a01b5008914246cdef379ec253d8fefcfa51850487ac5bc03d3b277ce0a4e05c
n2_v3_loop1/weights.pt 4d4b8858b6900bb1a4ec62b1ba86a9c22c1b7faeffce93aadd30c04c589ecff2"
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,42p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
NS="${NSLOTS:-48}"
MANIFEST="$BUNDLE/$MANIFEST_REL"
TESTING="$D/data/comparators/testing"
PRICES_MAIN0="$TESTING/$RUN/prices"
PRICES_UNSEEN0="$TESTING/NN2_generalisation_high_q_test_cases_raw_work/run_2026-10-23_rules_g6_20261023/price_tables"
# ------------------------------------------------------------------ guards: this bundle's files
miss=""
for f in "$MANIFEST" "$BUNDLE/DEPLOYED_COMMIT.txt" "$D/scripts/env.sh" "$BUNDLE/$CELLS_REL"; do [ -f "$f" ] || miss="$miss $f"; done
for p in $(printf '%s\n' "$NET_SHA_PIN" | awk '{print $1}'); do [ -f "$D/models/$p" ] || miss="$miss $D/models/$p"; done
[ -d "$TESTING" ] || miss="$miss $TESTING/"
[ -d "$PRICES_MAIN0/csv" ] || miss="$miss $PRICES_MAIN0/csv/"
[ -d "$PRICES_UNSEEN0/csv" ] || miss="$miss $PRICES_UNSEEN0/csv/"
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
for f in "scripts/$ME" "$CELLS_REL" DEPLOYED_COMMIT.txt HighOrderIntegration/benchmark/high_q_throughout.py HighOrderIntegration/ml/training/splits.py \
         HighOrderIntegration/equations/burgers.py HighOrderIntegration/equations/reaction_transport.py HighOrderIntegration/integrators/sanaa/rhem3.py \
         HighOrderIntegration/benchmark/group.py HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/arm_plots.py \
         HighOrderIntegration/benchmark/arm_guard.py HighOrderIntegration/benchmark/generalisation.py HighOrderIntegration/ml/validation/fullT.py; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy scripts/$ME (edited after packaging?)"
[ -d "$BUNDLE/models" ] && die "this bundle holds a models/ folder: refused (the nets are read from $D/models only)"
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
COMMIT="$(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"
while read -r f want; do
  got="$(sha256sum "$D/models/$f" | cut -c1-64)"
  [ "$got" = "$want" ] || die "net file $D/models/$f has sha256 $got, the production pin is $want: refused"
done <<< "$NET_SHA_PIN"
NETSHA="$(printf '%s\n' "$NET_SHA_PIN" | awk '{print $2}' | paste -sd, -)"
ENVV="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "$HOI_BACKEND $HOI_EXPECT_BACKEND $HOI_DATA_BACKEND $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS" ) 2>/dev/null | tail -1)"
[ "$ENVV" = "banded banded banded 1 1 1" ] || die "the main bundle's scripts/env.sh now sets '$ENVV' (expected 'banded banded banded 1 1 1'): update this script first"
REFD_CUR="$BUNDLE/reference_scratch"; RES_CUR="$BUNDLE/package_results_scratch"      # stage environment (set below)
py_env() {
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || { echo "no venv: $VENV/bin/activate"; exit 2; }; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_MODELS="$D/models" HOI_REF_DIR="$REFD_CUR" HOI_REF_NOBUILD=1 HOI_RESULTS="$RES_CUR"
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
GEN=(-m HighOrderIntegration.benchmark.generalisation)
IG="$( (py_env; export HOI_PY_TARGET=3.11; "$PY" -m HighOrderIntegration.benchmark.import_gate $([ "$DRY_RUN" = 1 ] && echo --torch-optional) \
       && "$PY" -c 'import importlib, sys
for m in sys.argv[1:]: importlib.import_module(m)
print("stage modules import OK")' HighOrderIntegration.benchmark.high_q_throughout HighOrderIntegration.benchmark.generalisation HighOrderIntegration.ml.validation.fullT \
         HighOrderIntegration.ml.$RUN.evaluate HighOrderIntegration.benchmark.recost_rows HighOrderIntegration.benchmark.cost_convention_breakdown \
         HighOrderIntegration.benchmark.arm_tree HighOrderIntegration.benchmark.arm_plots HighOrderIntegration.benchmark.arm_guard \
         HighOrderIntegration.benchmark.rejected_regime_investigation; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$IG")" = 0 ] || die "import gate FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | grep -iv '^warning' | tail -12)"
COST_TAG="$(pyq -c 'from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)' | tail -1)"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required '$REQ_CONV'"
RV="$(pyq -c 'import sys
from HighOrderIntegration.integrators.sanaa import rhem3 as R
print(sys.argv[1] in R.RULES_V)' "$REQ_RULES" | tail -1)"
[ "$RV" = True ] || die "rhem3.RULES_V does not hold $REQ_RULES (read '$RV')"
MODEL="$(pyq -c 'from HighOrderIntegration.benchmark import arm_tree as AT; print(AT.MODEL)' | tail -1)"
[ "$MODEL" = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only ] || die "arm_tree.MODEL read as '$MODEL'"
C="$(pyq "${HQ[@]}" campaign | tail -1)"
[ "$C" = "$MODEL/$CAMPAIGN" ] || die "high_q_throughout campaign gave '$C', expected '$MODEL/$CAMPAIGN'"
# ---- arms: the two table arms + rules_v=g6_20261023, constructed through the production path under g6
ARMS_RUN="$(pyq "${HQ[@]}" arms | grep '=' | tail -1)"
KEYS_CSV="$(printf '%s' "$ARMS_RUN" | tr ';' '\n' | sed 's/=.*//' | paste -sd, -)"
[ "$KEYS_CSV" = "$EXPECT_KEYS" ] || die "arms read as [$KEYS_CSV] ($ARMS_RUN), expected [$EXPECT_KEYS]"
[ "$(printf '%s' "$ARMS_RUN" | grep -o "rules_v=$REQ_RULES" | wc -l | tr -d ' ')" = 2 ] || die "every arm must carry rules_v=$REQ_RULES: $ARMS_RUN"
printf '%s' "$ARMS_RUN" | grep -q 'pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_gate=0.2' || die "the in-loop gated arm spec changed: $ARMS_RUN"
IFS=',' read -r -a KEYS <<< "$KEYS_CSV"
AG="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard arms --arms "$ARMS_RUN" --rules "$REQ_RULES"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$AG")" = 0 ] || die "arm guard refused under $REQ_RULES:
$(printf '%s\n' "$AG" | grep -v '^rc=' | tail -12)"
GA="$( (py_env; "$PY" "${GEN[@]}" check-arms "$ARMS_RUN" "$REQ_RULES"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$GA")" = 0 ] || die "check-arms refused under $REQ_RULES: $(printf '%s\n' "$GA" | grep -v '^rc=' | tail -5)"
FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS_RUN")"
[ "$(printf '%s\n' "$FOLDERS" | grep -c ' -> ')" = "${#KEYS[@]}" ] || die "arm_tree --check did not give one folder per arm: $FOLDERS"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }
# ---- cases, groups, cells, price tables
mapfile -t CASE_LINES < <(pyq "${HQ[@]}" cases | grep -E '^[A-Za-z0-9_]+ (Q[A-Za-z0-9]+|-) (Q[A-Za-z0-9]+hiM|-) F[0-9]+ ([0-9]+|-) ([0-9,]+|-)$')
[ "${#CASE_LINES[@]}" = 7 ] || die "high_q_throughout cases gave ${#CASE_LINES[@]} cases (expected 7)"
mapfile -t GM_LINES < <(pyq "${HQ[@]}" group-ms | grep -E '^[A-Za-z0-9_]+ Q[A-Za-z0-9]+ [0-9]+$')
[ "${#GM_LINES[@]}" = 10 ] || die "high_q_throughout group-ms gave ${#GM_LINES[@]} (case, group, M) lines (expected 10)"
HI_GROUPS="$(pyq "${HQ[@]}" groups | sed -n 's/^high //p' | tail -1)"
[ -n "$HI_GROUPS" ] || die "no high groups"
NC="$(grep -c '"label"' "$BUNDLE/$CELLS_REL")"
NCW="$(pyq -c 'import sys, json
from HighOrderIntegration.benchmark import high_q_throughout as H
a = H.cells(); b = json.load(open(sys.argv[1]))
print(len(a) if a == b else "DIFFERS")' "$BUNDLE/$CELLS_REL" | tail -1)"
[ "$NCW" = "$NC" ] || die "$CELLS_REL is not what high_q_throughout.cells() gives now ($NCW vs $NC cells): rewrite it (write-cells) and repackage"
CC="$( (py_env; "$PY" "${HQ[@]}" evaluate check-cells --cells "$CELLS_REL" --groups "$HI_GROUPS" --M 512,1024 --allow-resolution-check-256; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$CC")" = 0 ] || die "the cells do not resolve: $(printf '%s\n' "$CC" | grep -v '^rc=' | tail -3)"
NEEDS="$(pyq "${HQ[@]}" price-needs | grep -E '^(main|unseen) prices_F[0-9]+_M[0-9]+\.csv$')"
[ -n "$NEEDS" ] || die "price-needs gave nothing"
pmiss=""
while read -r src t; do
  s="$PRICES_MAIN0"; [ "$src" = unseen ] && s="$PRICES_UNSEEN0"
  [ -f "$s/csv/$t" ] || pmiss="$pmiss $s/csv/$t"
done <<< "$NEEDS"
[ -z "$pmiss" ] || die "shared price table(s) missing (this job never measures a table):$pmiss"
coll="$(LC_ALL=C comm -12 <(cd "$PRICES_MAIN0" && find . -type f | LC_ALL=C sort) <(cd "$PRICES_UNSEEN0" && find . -type f | LC_ALL=C sort) | head -5)"
[ -z "$coll" ] || die "the two shared price folders hold the same file name(s) (a merged copy would overwrite one): $coll"
# ---- run stamp (identity file on resume) and the tree
IDF="$TESTING/json/$C/job_identity_bundle_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then RUN_DATE="$(sed -n 's/^run_date //p' "$IDF")"; RUN_TIME="$(sed -n 's/^run_time //p' "$IDF")"
else RUN_DATE="$(date -u +%Y-%m-%d)"; RUN_TIME="$(date -u +%H%M)"; fi
[[ "$RUN_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ && "$RUN_TIME" =~ ^[0-2][0-9][0-5][0-9]$ ]] || die "run date / time '$RUN_DATE' '$RUN_TIME' unreadable ($IDF)"
STAMP="${RUN_DATE}_${RUN_TIME}"; RUNF="run_${STAMP}_rules_${REQ_RULES}"
RAW="$TESTING/csv/$C/all_cases_stop_trace_and_raw_runs"; WR="$RAW/$RUNF"
REFD="$RAW/run_${STAMP}_reference_solutions"; PRC="$RAW/run_${STAMP}_price_tables_shared_copy"; NOCMP="$WR/no_comparator_rows"
TR="$TESTING/csv/$C/all_cases_side_by_side/$RUNF/per_pass_stop_trace"
DONE="$TESTING/csv/$C/stage_done/run_${STAMP}"; LOGD="$TESTING/log/$C/job_$JID"
IDENT="manifest_sha256 $MSHA
run_date $RUN_DATE
run_time $RUN_TIME
cost_convention $COST_TAG
scheme_rules $REQ_RULES
nets $NETSHA
cells $(sha256sum "$BUNDLE/$CELLS_REL" | cut -c1-64)
shared_prices $PRICES_MAIN0 $PRICES_UNSEEN0
arms $ARMS_RUN"
if [ -f "$IDF" ]; then
  [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs from this bundle / arms / nets (diff it); for a NEW run move that file aside"
  RESUME=1
else
  for d in "$WR" "$REFD" "$PRC" "$TR" "$DONE"; do [ ! -e "$d" ] || die "$d exists but $IDF is missing (outputs of unknown provenance; move it aside)"; done
  RESUME=0
fi
CMD_R=("${HQ[@]}" refs --workers "$NS")
CMD_P=("${HQ[@]}" evaluate prices --groups "$HI_GROUPS" --M 512,1024 --price-dir "$PRC" --arms "$ARMS_RUN" --allow-resolution-check-256 --no-new-tables)
CMD_T=("${HQ[@]}" trace-cells --arms "$ARMS_RUN" --cells "$CELLS_REL" --rows-cells "$CELLS_REL" --out "$TR" --workers "$NS")
CMD_TV=("${GEN[@]}" check-trace "$TR" "$ARMS_RUN" "$REQ_RULES")
echo "=================================================================="
echo "nn2_highq_thr job $JID  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE   commit $COMMIT   (main bundle root $D)"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF, no models/ here; env.sh values read (not sourced)"
echo "             cost convention $COST_TAG; rules $REQ_RULES; net n2_v3_loop1 matches the production pin; $NC cells resolve"
echo "  arms     : ${#KEYS[@]}"
for e in ${ARMS_RUN//;/ }; do k="${e%%=*}"; printf '             %-20s -> %-34s %s\n' "$k" "$(afolder "$k")" "${e#*=}"; done
echo "  cases    : folder | M 256 group | M >= 512 group | family | M low | M high"
for l in "${CASE_LINES[@]}"; do echo "             $l"; done
echo "  prices   : copies of the shared tables (never measured here; --no-new-tables):"
while read -r src t; do echo "             $src $t"; done <<< "$NEEDS"
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches" || echo "no (first job; $IDF is written)")"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "case table (predicted q per rung = pass-map spectral radius at u0):"
  pyq "${HQ[@]}" case-table | sed 's/^/  /'
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$DONE" "$REFD" "$PRC" "$TR" "$NOCMP"; do echo "  $d"; done
  for l in "${CASE_LINES[@]}"; do set -- $l
    echo "  $WR/$1/csv"
    echo "  $TESTING/csv/$C/$1/all_arms_side_by_side/$RUNF/{q_per_rung_and_time_thirds,equal_error_per_rung}.{csv,md} cost_breakdown_by_convention.csv"
    for k in "${KEYS[@]}"; do for t in png csv json; do echo "  $TESTING/$t/$C/$1/$(afolder "$k")/$RUNF"; done; done
  done
  echo "plot kinds per arm folder (generalisation's plot code, unchanged): cost_vs_error_vs_base, passes_per_step_vs_base, net_calls_per_step,"
  echo "  fallbacks_vs_base, cost_breakdown, order_of_accuracy_vs_base, largest_stable_step_vs_base; base folder: *_base_only kinds"
  echo "job-side commands (python = the qg-env python3, cwd $BUNDLE):"
  for c in R P T TV; do eval "printf '  [%s] python ' $c; printf '%q ' \"\${CMD_$c[@]}\"; echo"; done
  echo "  [per (case, group, M)] high_q_throughout evaluate ladder <rows> --M M --group G --arms <2 arms> --cells $CELLS_REL --price-dir $PRC [--allow-resolution-check-256 at M 256]"
  echo "                          high_q_throughout evaluate compare <rows> --group G --M M [--allow-resolution-check-256] --comparators $NOCMP"
  for l in "${GM_LINES[@]}"; do echo "      $l"; done
  echo "  [per case] recost_rows --verify-only, generalisation check-rows, cost_convention_breakdown, high_q_throughout q-tables, high_q_throughout plots"
  echo "submit (from $BUNDLE; bash or csh):  qsub -cwd scripts/$ME"
  echo "READY (dry run: guards passed; nothing run, nothing submitted)"; exit 0
fi
# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JID on $(hostname) NSLOTS=${NSLOTS:-unset}"
mkdir -p "$LOGD" "$DONE" "$WR" "$NOCMP" "$REFD" "$(dirname "$IDF")" || die "cannot create the output folders under $TESTING"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
[ "$(cat "$IDF")" = "$IDENT" ] || die "internal: $IDF does not hold this job's identity"
cp -p "$0" "$LOGD/job_script.sh" 2>/dev/null; printf '%s\n' "$IDENT" > "$LOGD/identity.txt"
( cd "$BUNDLE" && printf '%s\n' "$LISTED" | while IFS= read -r f; do sha256sum "$f"; done ) > "$LOGD/bundle_sha256.txt" || die "provenance stamp failed"
FAILF="$LOGD/failed_stages.txt"; : >> "$FAILF"
REFD_CUR="$REFD"; RES_CUR="$WR/package_results_scratch"
stage() {   # stage <name> <log> <python args...>: skipped when its marker exists; else run, marker on rc 0
  local name="$1" log="$2"; shift 2
  if [ -f "$DONE/$name.ok" ]; then echo "---------------- stage $name: DONE-EARLIER"; return 0; fi
  echo "---------------- stage $name: $(date -u '+%Y-%m-%dT%H:%M:%SZ') python $*"
  ( py_env; "$PY" "$@" ) > "$LOGD/$log" 2>&1; local rc=$?
  tail -3 "$LOGD/$log" | sed "s/^/    [$name] /"
  if [ "$rc" = 0 ]; then date -u > "$DONE/$name.ok"; echo "  stage $name OK"; else echo "  stage $name FAILED (rc $rc; log $LOGD/$log)"; echo "$name" >> "$FAILF"; fi
  return "$rc"
}
psha() { ( cd "$1" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ); }
stage R references.log "${CMD_R[@]}" || { echo "references failed: nothing else runs"; exit 1; }
if [ ! -f "$DONE/P_copy.ok" ]; then     # the two shared table folders merged into ONE copy (never measured anew: --no-new-tables)
  [ ! -e "$PRC" ] || mv "$PRC" "$PRC.incomplete_$JID" || die "cannot move an unfinished price copy aside"
  { psha "$PRICES_MAIN0" > "$LOGD/shared_prices_main_sha256.txt" && psha "$PRICES_UNSEEN0" > "$LOGD/shared_prices_unseen_sha256.txt" \
    && cp -rp "$PRICES_MAIN0" "$PRC" && cp -rpn "$PRICES_UNSEEN0/." "$PRC/" \
    && LC_ALL=C sort -k2 "$LOGD/shared_prices_main_sha256.txt" "$LOGD/shared_prices_unseen_sha256.txt" > "$LOGD/shared_prices_merged_expected.txt" \
    && psha "$PRC" | LC_ALL=C sort -k2 | cmp -s - "$LOGD/shared_prices_merged_expected.txt" && date -u > "$DONE/P_copy.ok"; } \
    || { echo "  price copy FAILED (the copy is not byte-identical to the two shared folders)"; echo P_copy >> "$FAILF"; exit 1; }
fi
stage P prices.log "${CMD_P[@]}" || { echo "prices failed (a needed table missing from the copy, or a net key could not be priced): nothing else runs"; exit 1; }
psha "$PRICES_MAIN0" | cmp -s - "$LOGD/shared_prices_main_sha256.txt" || { echo "ERROR: the SHARED main price tables changed during this job: stop"; exit 1; }
psha "$PRICES_UNSEEN0" | cmp -s - "$LOGD/shared_prices_unseen_sha256.txt" || { echo "ERROR: the SHARED unseen-equation price tables changed during this job: stop"; exit 1; }
stage T trace.log "${CMD_T[@]}" && stage TV trace_guard.log "${CMD_TV[@]}"
for l in "${CASE_LINES[@]}"; do
  set -- $l; CASE="$1"; CW="$WR/$CASE"; mkdir -p "$CW/csv"; ok=1
  for gl in "${GM_LINES[@]}"; do
    set -- $gl; [ "$1" = "$CASE" ] || continue; g="$2"; m="$3"
    rows="$CW/csv/rows_${g}_M${m}.csv"; x=(); [ "$m" = 256 ] && x=(--allow-resolution-check-256)
    stage "F_${g}_M${m}" "fullT_${g}_M${m}.log" "${HQ[@]}" evaluate ladder "$rows" --M "$m" --group "$g" --arms "$ARMS_RUN" --workers "$NS" \
          --cells "$CELLS_REL" --price-dir "$PRC" "${x[@]}" || { ok=0; continue; }
    stage "C_${g}_M${m}" "compare_${g}_M${m}.log" "${HQ[@]}" evaluate compare "$rows" --group "$g" --M "$m" "${x[@]}" --comparators "$NOCMP" \
          --csv-prefix "$CW/csv/compare_${g}_M${m}" || ok=0
  done
  [ "$ok" = 1 ] || { echo "case $CASE: a full-T / compare stage failed: verify / tables / plots skipped"; echo "case_$CASE" >> "$FAILF"; continue; }
  BK="$TESTING/csv/$C/$CASE/all_arms_side_by_side/$RUNF"; mkdir -p "$BK"
  # ownership stamp (fix 26 Oct, job 1904083): the breakdown / q-table stages write into BK BEFORE the plots; the plot stage accepts
  # this folder only when it holds nothing but these own files and this stamp names this job (high_q_throughout.own_folders_check)
  [ -f "$BK/written_by_job.txt" ] || printf '%s\n' "$JID" > "$BK/written_by_job.txt"
  stage "V_$CASE" "verify_$CASE.log" -m HighOrderIntegration.benchmark.recost_rows --dst "$CW" --verify-only || continue
  stage "VA_$CASE" "verify_arms_$CASE.log" "${GEN[@]}" check-rows "$CW/csv" "$ARMS_RUN" "$REQ_CONV" "$REQ_RULES" || continue
  stage "B_$CASE" "breakdown_$CASE.log" -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$CW/csv" --out "$BK/cost_breakdown_by_convention.csv"
  stage "Q_$CASE" "q_tables_$CASE.log" "${HQ[@]}" q-tables --rows "$CW/csv" --trace "$TR" --case "$CASE" --out "$BK"
  adopt=(); [ "$RESUME" = 1 ] && adopt=(--adopt-job "$(head -1 "$BK/written_by_job.txt")")     # a resume (identity matched): the first job's own files
  stage "PL_$CASE" "plots_$CASE.log" "${HQ[@]}" plots --tables "$CW/csv" --case "$CASE" --root "$TESTING" --job-id "$JID" \
        --run-date "$RUN_DATE" --run-time "$RUN_TIME" --arms "$ARMS_RUN" "${adopt[@]}"
done
# ------------------------------------------------------------------ summary (PNG counts: 0 in any (case, arm) folder = FAILED)
PNGL=""
for l in "${CASE_LINES[@]}"; do set -- $l
  for k in "${KEYS[@]}"; do
    P="$TESTING/png/$C/$1/$(afolder "$k")/$RUNF"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
    PNGL="$PNGL
  $1  $(afolder "$k"): $n PNG  $P"; [ "$n" -gt 0 ] || echo "zeroPNG:$1/$(afolder "$k")" >> "$FAILF"
  done
done
FAILED="$(sort -u "$FAILF" | paste -sd' ' -)"
{
echo "=================================================================="
echo "SUMMARY job $JID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')   rules $REQ_RULES, cost $REQ_CONV, run $RUNF"
echo "  stage markers: $(ls "$DONE" 2>/dev/null | sed 's/\.ok$//' | paste -sd' ' -)"
echo "  row lines: $(cat "$WR"/*/csv/rows_*.csv 2>/dev/null | grep -vc '^label,')   ($NC cells x ${#KEYS[@]} arms = $((NC * ${#KEYS[@]})) expected)"
echo "OUTPUTS:"
for d in "$IDF" "$LOGD" "$REFD" "$PRC" "$TR" "$WR"; do echo "  $d"; done
for l in "${CASE_LINES[@]}"; do set -- $l; echo "  $TESTING/csv/$C/$1/all_arms_side_by_side/$RUNF   (q per rung + time thirds, equal error per rung, cost breakdown)"; done
echo "per-arm plot folders (png; csv / json beside them under csv/ and json/):$PNGL"
[ -z "$FAILED" ] && echo "ALL STAGES OK" || echo "FAILED: $FAILED"
echo "code folder (never touch while running): $BUNDLE"
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
[ -z "$FAILED" ] || exit 1
exit 0
