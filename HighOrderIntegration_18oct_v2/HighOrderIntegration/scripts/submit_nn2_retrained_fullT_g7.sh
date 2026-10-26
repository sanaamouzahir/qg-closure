#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_retrained_g7
#$ -q ib.q
#$ -pe smp 48
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_retrained_fullT_g7.sh -- ONE mseas SGE job (25 Oct 2026): the full-T test campaign of the two RETRAINED NN2 nets
# (ml/nn2, job HOI_nn2_training_20261024: nn2_A_sampled_w4 = design A, fixed map; nn2_B_sampled_w4 = design B, + the secant of the
# previous update; both trained OFFLINE on trajectory-independent sampled points u = u* - e, never in the loop) on the SAME 234
# full-T cells of test groups 1 and 5 as job 1903873 (benchmark/fullT_cells_20261022.json), under the adopted baseline of 24 Oct:
# scheme rules g7_20261024 (g6 + 60-pass cap rejects + floor on |D_k| after the net), cost convention nofeat_nobk_arith_v1
# (feature builds excluded, net forward at the arithmetic MAC + tanh price, no bookkeeping).
# ARMS (benchmark/arm_tree.py RETRAINED_JOB_KEYS; folder = meaning):
#   base                 base_picard_no_net                              plain Picard, no net
#   N2loop_Drate_gate20  inloop_net_Dk_stop_gate_q0p2                    current best (n2_v3_loop1, D_k stop, gate q_Phi > 0.2), rerun under g7
#   NN2A_Drate_gate20    offline_sampled_design_A_net_Dk_stop_gate_q0p2  design A net, D_k stop, gate q_Phi > 0.2 (the adopted stop rule)
#   NN2A_Drate           offline_sampled_design_A_net_Dk_stop            design A net, D_k stop, no gate
#   NN2B_Drate_gate20    offline_sampled_design_B_net_Dk_stop_gate_q0p2  design B net, D_k stop, gate q_Phi > 0.2
#   NN2B_Drate           offline_sampled_design_B_net_Dk_stop            design B net, D_k stop, no gate
# BUNDLE: the zip unpacks into its OWN folder inside the main bundle root D (D/HOI_nn2_retrained_fullT_g7_20261025/); the main
#   bundle's code is never touched. This bundle does NOT source D/scripts/env.sh (it cds to D and imports D's package): it reads
#   env.sh's values in a subshell (back-ends, threads, HOI_RESULTS, HOI_REF_DIR) and sets them itself, with THIS bundle's package.
#   Reads (never writes): D/models/{nn2_A_sampled_w4,nn2_B_sampled_w4,n2_v3_loop1} (sha256-pinned), the reference cache HOI_REF_DIR,
#   the comparator rows under HOI_RESULTS, the shared price tables D/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/prices
#   (COPIED once into the job's own folder; stage P appends the new nets' keys to the copy only). Writes: the tree below only.
# Submit from this bundle folder (bash or csh, the same line):   qsub scripts/submit_nn2_retrained_fullT_g7.sh
# Resume after a kill / time-out: the SAME line again (same bundle): finished stages are kept (markers), ladders skip written rows.
# Plan + every output folder + every guard (nothing runs):   bash scripts/submit_nn2_retrained_fullT_g7.sh --dry-run
# Queue ib.q, -pe smp 48, qg-env venv; never ibamd.q, never h_vmem. SGE log: nn2_retrained_g7.o<JOB_ID> in this bundle folder.
# OUTPUT TREE (R = D/data/comparators/testing; <C> = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2retrained_sampled/full_T_test_groups_1_and_5;
#   <run> = run_<YYYY-MM-DD>_<HHMM>_rules_g7_20261024, UTC of the first job of this bundle, kept on resume):
#   R/png/<C>/<arm folder>/<run>/<plot kind>/<group>/<setting>.png     per-arm plots (arm + base [+ comparators]); title = the arm's name
#   R/csv/<C>/<arm folder>/<run>/*.csv    R/json/<C>/<arm folder>/<run>/*.json
#   R/csv/<C>/all_arms_side_by_side/<run>/        cross-arm tables + the cost breakdown
#   R/csv/<C>/all_arms_stop_trace_and_raw_runs/<run>/{full_T_runs_raw, per_pass_stop_trace, price_tables_shared_copy_plus_retrained_net_keys,
#                                                     cost_breakdown_by_convention.csv, stage_done}
#   R/log/<C>/job_<id>/                           every stage log; OUTPUTS.txt (the path list + PNG count per arm)
#   R/json/<C>/job_identity_bundle_<manifest sha 16>.txt   resume identity
# STAGES: P prices (copy + append the new keys; ALONE, sequential) -> T trace (234 full-T cells x 6 arms, every trace cell joins a
#   full-T row: --rows-cells) -> TV trace tags -> F ladders (8 (group, M) cells, --cells) -> S summarize -> CP compare (against the
#   comparator rows) -> V verify (every row on nofeat_nobk_arith_v1 AND g7_20261024, every arm present) -> B cost breakdown -> PL
#   per-arm plots (0 PNG in an arm folder = FAILED). The stop-rule replay is NOT run (no replay rule for the new arms).
# Exit: 0 every stage OK; 1 a stage FAILED; 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_retrained_fullT_g7.sh
BNAME=HOI_nn2_retrained_fullT_g7_20261025
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_retrained_fullT_g7_manifest.sha256
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
REQ_CONV=nofeat_nobk_arith_v1
REQ_RULES=g7_20261024
SUB=full_T_test_groups_1_and_5
CELLS_REL=HighOrderIntegration/benchmark/fullT_cells_20261022.json; N_CELLS=234
GROUP_M="T1:256 T5:256 T1hiM:512 T1hiM:1024 T1hiM:2048 T5hiM:512 T5hiM:1024 T5hiM:2048"
# the nets, read only from D/models. n2_v3_loop1: the production pin of 23 Oct (scripts/submit_nn2_generalisation_high_q.sh). The two
# retrained nets: the sha256 mseas showed (read-only sha256sum) for the files job HOI_nn2_training_20261024 wrote.
NET_SHA_PIN="n2_v3_loop1/manifest.json a01b5008914246cdef379ec253d8fefcfa51850487ac5bc03d3b277ce0a4e05c
n2_v3_loop1/weights.pt 4d4b8858b6900bb1a4ec62b1ba86a9c22c1b7faeffce93aadd30c04c589ecff2
nn2_A_sampled_w4/manifest.json @PIN_A_MANIFEST@
nn2_A_sampled_w4/weights.pkl @PIN_A_WEIGHTS@
nn2_B_sampled_w4/manifest.json @PIN_B_MANIFEST@
nn2_B_sampled_w4/weights.pkl @PIN_B_WEIGHTS@"
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,52p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (only --dry-run)" >&2; exit 2 ;;
  esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
# ------------------------------------------------------------------ bundle root: the first candidate that holds this script
if [ "$DRY_RUN" != 1 ]; then
  [ -n "${JOB_ID:-}" ] || die "this is a job script. Submit it from the bundle folder:  qsub scripts/$ME   (or bash scripts/$ME --dry-run)"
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
D="$(cd "$BUNDLE/.." && pwd)"
case "$BUNDLE" in "$D/HighOrderIntegration"|"$D") die "this bundle must sit in its own folder inside the main bundle root (found $BUNDLE)";; esac
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
NS="${NSLOTS:-48}"
MANIFEST="$BUNDLE/$MANIFEST_REL"; CELLS="$BUNDLE/$CELLS_REL"
TESTING="$D/data/comparators/testing"
PRICES0="$TESTING/$RUN/prices"                  # the shared tables (read only; copied once)
DATA="$D/data/$RUN"
# ------------------------------------------------------------------ guards: this bundle's files
miss=""
for f in "$CELLS" "$MANIFEST" "$BUNDLE/DEPLOYED_COMMIT.txt" "$D/scripts/env.sh"; do [ -f "$f" ] || miss="$miss $f"; done
for p in $(printf '%s\n' "$NET_SHA_PIN" | awk '{print $1}'); do [ -f "$D/models/$p" ] || miss="$miss $D/models/$p"; done
[ -d "$TESTING" ] || miss="$miss $TESTING/"
[ -d "$PRICES0/csv" ] || miss="$miss $PRICES0/csv/"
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
for f in "scripts/$ME" "$CELLS_REL" DEPLOYED_COMMIT.txt HighOrderIntegration/integrators/sanaa/rhem3.py HighOrderIntegration/benchmark/group.py \
         HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/arm_plots.py HighOrderIntegration/benchmark/arm_guard.py \
         HighOrderIntegration/ml/nn2/train.py HighOrderIntegration/ml/nn2/features.py HighOrderIntegration/ml/validation/fullT.py; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy scripts/$ME (edited after packaging?)"
[ -d "$BUNDLE/models" ] && die "this bundle holds a models/ folder: refused (the nets are read from $D/models only)"
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
COMMIT="$(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"
NC="$(grep -c '"label"' "$CELLS")"
[ "$NC" = "$N_CELLS" ] || die "$CELLS_REL holds $NC cells, expected $N_CELLS"
# ------------------------------------------------------------------ guards: nets (sha256 pins), env.sh values
printf '%s\n' "$NET_SHA_PIN" | grep -q '@PIN_' && die "the retrained nets' sha256 pins are not filled in (packaging step): refused"
while read -r f want; do
  got="$(sha256sum "$D/models/$f" | cut -c1-64)"
  [ "$got" = "$want" ] || die "net file $D/models/$f has sha256 $got, the pin is $want: refused"
done <<< "$NET_SHA_PIN"
for v in nn2_A_sampled_w4 nn2_B_sampled_w4; do
  grep -q '"kind": "nn2"' "$D/models/$v/manifest.json" || die "$D/models/$v is not an nn2 model"
  grep -q '"velocity_convention": "transport_speed"' "$D/models/$v/manifest.json" || die "$D/models/$v: velocity convention is not transport_speed"
done
NETSHA="$(printf '%s\n' "$NET_SHA_PIN" | awk '{print $2}' | paste -sd, -)"
ENVV="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "$HOI_BACKEND $HOI_EXPECT_BACKEND $HOI_DATA_BACKEND $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS|${HOI_RESULTS:-}|${HOI_REF_DIR:-}" ) 2>/dev/null | tail -1)"
[ "${ENVV%%|*}" = "banded banded banded 1 1 1" ] || die "the main bundle's scripts/env.sh now sets '${ENVV%%|*}' (expected 'banded banded banded 1 1 1'): update this script first"
CMP_RESULTS="$(printf '%s' "$ENVV" | cut -d'|' -f2)"; REFD="$(printf '%s' "$ENVV" | cut -d'|' -f3)"
case "$CMP_RESULTS" in /*) ;; ?*) CMP_RESULTS="$D/$CMP_RESULTS" ;; esac
case "$REFD" in /*) ;; ?*) REFD="$D/$REFD" ;; esac
[ -n "$CMP_RESULTS" ] && [ -d "$CMP_RESULTS" ] || die "env.sh HOI_RESULTS '$CMP_RESULTS' (the comparator rows root) is not a folder"
[ -n "$REFD" ] && [ -d "$REFD" ] || die "env.sh HOI_REF_DIR '$REFD' (the reference cache) is not a folder"
# ------------------------------------------------------------------ the run folder (identity file on resume) and the tree
py_env() {   # the stage environment (subshell): qg-env + env.sh's values, THIS bundle's package
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || { echo "no venv: $VENV/bin/activate"; exit 2; }; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_DATA="$DATA" HOI_MODELS="$D/models" HOI_REF_DIR="$REFD" HOI_REF_NOBUILD=1
  export HOI_RESULTS="${J:-$BUNDLE}/package_results_scratch"        # never D's results: the comparator dirs are passed explicitly
  export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_DATA_BACKEND=banded HOI_GIT_HASH="$COMMIT" HOI_EXPECT_GIT="$COMMIT"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  if [ -n "${TMPDIR:-}" ]; then export MPLCONFIGDIR="$TMPDIR/mpl"; else export MPLCONFIGDIR="${LOGD:-/tmp}/mpl_cache"; fi
  PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
  if [ "$DRY_RUN" = 1 ] && ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    PY=""; for c in "$VENV/bin/python3" python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
}
pyq() { ( py_env; "$PY" "$@" ) 2>/dev/null | tr -d '\r'; }
IG="$( (py_env; export HOI_PY_TARGET=3.11; "$PY" -m HighOrderIntegration.benchmark.import_gate $([ "$DRY_RUN" = 1 ] && echo --torch-optional) \
       && "$PY" -c 'import importlib, sys
for m in sys.argv[1:]: importlib.import_module(m)
print("stage modules import OK")' HighOrderIntegration.ml.validation.fullT HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.evaluate \
         HighOrderIntegration.benchmark.recost_rows HighOrderIntegration.benchmark.cost_convention_breakdown HighOrderIntegration.ml.nn2.train \
         HighOrderIntegration.benchmark.arm_tree HighOrderIntegration.benchmark.arm_plots HighOrderIntegration.benchmark.arm_guard; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$IG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "import gate FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | grep -iv '^warning' | tail -12)"
COST_TAG="$(pyq -c 'from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)' | tail -1)"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required '$REQ_CONV'"
RULES_TAG="$(pyq -c 'from HighOrderIntegration.integrators.sanaa import rhem3 as R; print(R.RULES_DEFAULT)' | tail -1)"
[ "$RULES_TAG" = "$REQ_RULES" ] || die "rhem3.RULES_DEFAULT read as '${RULES_TAG:-<import failed>}', required '$REQ_RULES'"
MODEL="$(pyq -c 'from HighOrderIntegration.benchmark import arm_tree as AT; print(AT.MODEL_NN2_RETRAINED)' | tail -1)"
[ "$MODEL" = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2retrained_sampled ] || die "arm_tree.MODEL_NN2_RETRAINED read as '$MODEL'"
C="$MODEL/$SUB"
KEYS_CSV="$(pyq -c 'from HighOrderIntegration.benchmark import arm_tree as AT; print(",".join(AT.RETRAINED_JOB_KEYS))' | tail -1)"
[ "$KEYS_CSV" = "base,N2loop_Drate_gate20,NN2A_Drate_gate20,NN2A_Drate,NN2B_Drate_gate20,NN2B_Drate" ] || die "arm_tree.RETRAINED_JOB_KEYS read as '$KEYS_CSV'"
IFS=',' read -r -a KEYS <<< "$KEYS_CSV"
AS="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard specs --keys "$KEYS_CSV"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$AS" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "arm_guard specs refused: $(printf '%s\n' "$AS" | grep -v '^rc=' | tail -3)"
ARMS_RUN="$(printf '%s\n' "$AS" | grep -v '^rc=' | tail -1)"
AG="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard arms --arms "$ARMS_RUN" --rules "$REQ_RULES"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$AG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "arm guard refused (every arm is built through the production path, nets loaded from $D/models):
$(printf '%s\n' "$AG" | grep -v '^rc=' | tail -20)"
FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS_RUN")"
[ "$(printf '%s\n' "$FOLDERS" | grep -c ' -> ')" = "${#KEYS[@]}" ] || die "arm_tree --check did not give one folder per arm: $FOLDERS"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }
LOADS="$(pyq -c 'import sys
from HighOrderIntegration.integrators.sanaa import rhem3 as R
for n in sys.argv[1:]: print(n, "nn2" if R._is_nn2_model(n) else ("v3" if R._is_v3_model(n) else "other"))' nn2_A_sampled_w4 nn2_B_sampled_w4 n2_v3_loop1)"
[ "$LOADS" = "nn2_A_sampled_w4 nn2
nn2_B_sampled_w4 nn2
n2_v3_loop1 v3" ] || die "rhem3 loader branch per net is not (nn2, nn2, v3): $LOADS"
# comparator rows dirs: paths.rows_dir(G) under env.sh's HOI_RESULTS (read only)
declare -A CMPDIR=()
for G in T1 T5 T1hiM T5hiM; do
  CMPDIR[$G]="$( (py_env; export HOI_RESULTS="$CMP_RESULTS"; "$PY" -c 'import sys
from HighOrderIntegration import paths
print(paths.rows_dir(sys.argv[1]))' "$G") 2>/dev/null | tr -d '\r' | tail -1)"
  [ -n "${CMPDIR[$G]}" ] && [ -d "${CMPDIR[$G]}" ] || die "comparator rows dir of $G '${CMPDIR[$G]}' (paths.rows_dir under HOI_RESULTS=$CMP_RESULTS) is not a folder"
done
CC="$( (py_env; "$PY" -m HighOrderIntegration.ml.$RUN.evaluate check-cells --cells "$CELLS_REL" --groups T1hiM,T5hiM --M 512,1024,2048 --allow-resolution-check-256; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$CC" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "the cells do not resolve: $(printf '%s\n' "$CC" | grep -v '^rc=' | tail -3)"
IDF="$TESTING/json/$C/job_identity_bundle_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then RUN_DATE="$(sed -n 's/^run_date //p' "$IDF")"; RUN_TIME="$(sed -n 's/^run_time //p' "$IDF")"
else RUN_DATE="$(date -u +%Y-%m-%d)"; RUN_TIME="$(date -u +%H%M)"; fi
[[ "$RUN_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ && "$RUN_TIME" =~ ^[0-2][0-9][0-5][0-9]$ ]] || die "run date / time '$RUN_DATE' '$RUN_TIME' unreadable ($IDF)"
RUNF="run_${RUN_DATE}_${RUN_TIME}_rules_${REQ_RULES}"
J="$TESTING/csv/$C/all_arms_stop_trace_and_raw_runs/$RUNF"
ALLX="$TESTING/csv/$C/all_arms_side_by_side/$RUNF"
OUT1="$J/full_T_runs_raw"; OUT2="$J/per_pass_stop_trace"; PRICES="$J/price_tables_shared_copy_plus_retrained_net_keys"
OUT4="$J/cost_breakdown_by_convention.csv"; DONE="$J/stage_done"; LOGD="$TESTING/log/$C/job_$JID"
IDENT="manifest_sha256 $MSHA
run_date $RUN_DATE
run_time $RUN_TIME
cost_convention $COST_TAG
scheme_rules $RULES_TAG
run_folder $RUNF
cells $(sha256sum "$CELLS" | cut -c1-64) $CELLS_REL
nets $NETSHA
shared_prices $PRICES0
arms $ARMS_RUN"
if [ -f "$IDF" ]; then
  [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs from this bundle / arm set / nets (diff it); for a NEW run move that file aside"
  RESUME=1
else
  [ ! -e "$J" ] || die "$J exists but $IDF is missing (outputs of unknown provenance; move it aside)"
  RESUME=0
fi
# ------------------------------------------------------------------ plan
CMDP=(-m HighOrderIntegration.ml.$RUN.evaluate prices --groups T1hiM,T5hiM --M 512,1024,2048 --allow-resolution-check-256 --price-dir "$PRICES" --arms "$ARMS_RUN" --no-new-tables)
CMDT=(-m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$ARMS_RUN" --cells "$CELLS_REL" --rows-cells "$CELLS_REL" --out "$OUT2" --workers "$NS")
CMDTV=(-m HighOrderIntegration.benchmark.arm_guard trace --trace "$OUT2" --arms "$ARMS_RUN" --rules "$REQ_RULES")
CMDV=(-m HighOrderIntegration.benchmark.recost_rows --dst "$OUT1" --verify-only)
CMDVA=(-m HighOrderIntegration.benchmark.arm_guard rows --rows "$OUT1/csv" --arms "$ARMS_RUN" --convention "$REQ_CONV" --rules "$REQ_RULES")
CMDB=(-m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$OUT1/csv" --out "$OUT4")
CMDPL=(-m HighOrderIntegration.benchmark.arm_plots --tables "$OUT1/csv" --root "$TESTING" --job-id "$JID" --run-date "$RUN_DATE" --run-time "$RUN_TIME"
       --scheme-rules "$REQ_RULES" --campaign "$MODEL" --sub-campaign "$SUB" --arms "$KEYS_CSV" --workers 8)
gm_cmds() {   # G M -> the ladder / summarize / compare argument lists (CMDF CMDS CMDC)
  local G="$1" Mm="$2" x=(); [ "$Mm" = 256 ] && x=(--allow-resolution-check-256)
  CMDF=(-m HighOrderIntegration.ml.$RUN.evaluate ladder "$OUT1/csv/rows_${G}_M${Mm}.csv" --M "$Mm" --group "$G" "${x[@]}" --arms "$ARMS_RUN"
        --workers "$NS" --price-dir "$PRICES" --no-ref-cap rhem3 --cells "$CELLS_REL")
  CMDS=(-m HighOrderIntegration.ml.$RUN.evaluate summarize "$OUT1/csv/rows_${G}_M${Mm}.csv" --csv-prefix "$OUT1/csv/summary_${G}_M${Mm}")
  CMDC=(-m HighOrderIntegration.ml.$RUN.evaluate compare "$OUT1/csv/rows_${G}_M${Mm}.csv" --group "$G" --M "$Mm" "${x[@]}" --comparators "${CMPDIR[$G]}"
        --csv-prefix "$OUT1/csv/compare_${G}_M${Mm}")
}
echo "=================================================================="
echo "nn2_retrained_g7 job $JID  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE   commit $COMMIT   (main bundle root $D)"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF, no models/ here; env.sh values read (not sourced)"
echo "             cost convention $COST_TAG OK; scheme rules $RULES_TAG OK; $NC cells resolve; nets sha256-pinned (read only from $D/models)"
echo "             rhem3 loader: $(printf '%s\n' "$LOADS" | paste -sd';' -)"
echo "  refs     : $REFD (read only)    comparator rows: $(for G in T1 T5 T1hiM T5hiM; do printf '%s=%s ' "$G" "${CMPDIR[$G]}"; done)"
echo "  arms     : ${#KEYS[@]} (benchmark/arm_tree.py RETRAINED_JOB_KEYS)"
for e in ${ARMS_RUN//;/ }; do k="${e%%=*}"; printf '             %-20s -> %-48s %s\n' "$k" "$(afolder "$k")" "${e#*=}"; done
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches; finished stages / rows are kept" || echo "no (first job of this run; $IDF is written)")"
echo "  stage P  : copy $PRICES0 -> $PRICES (once), then evaluate prices: the new nets' keys appended to the COPY"
echo "  stage T  : trace, $NC full-T cells x ${#KEYS[@]} arms -> $OUT2   (+ TV: every traced run on $REQ_RULES)"
echo "  stage F/S/CP: per (group, M) in [$GROUP_M]: ladder --cells, summarize, compare -> $OUT1/csv"
echo "  stage V/B: verify rows ($REQ_CONV + $REQ_RULES, every arm); cost breakdown -> $OUT4"
echo "  stage PL : per-arm plots -> $TESTING/{png,csv,json}/$C/<arm folder>/$RUNF/"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$J" "$PRICES" "$OUT2" "$OUT1" "$OUT4" "$DONE" "$ALLX"; do echo "  $d"; done
  ( py_env; "$PY" -m HighOrderIntegration.benchmark.arm_tree --plan --root "$TESTING" --campaign "$MODEL" --sub-campaign "$SUB" \
      --job-id "$JID" --run-date "$RUN_DATE" --run-time "$RUN_TIME" --rules "$REQ_RULES" --arms "$KEYS_CSV" ) 2>&1 | tr -d '\r' | sed 's/^/  /'
  echo "job-side commands (python = the qg-env python3, cwd $BUNDLE):"
  for c in P T TV; do eval "printf '  [%s] python ' $c; printf '%q ' \"\${CMD$c[@]}\"; echo"; done
  for gm in $GROUP_M; do gm_cmds "${gm%%:*}" "${gm##*:}"; printf '  [F %s] python ' "$gm"; printf '%q ' "${CMDF[@]}"; echo; done
  for c in V VA B PL; do eval "printf '  [%s] python ' $c; printf '%q ' \"\${CMD$c[@]}\"; echo"; done
  echo "submit (from $BUNDLE; bash or csh):  qsub scripts/$ME"
  echo "READY (dry run: guards passed; nothing run, nothing submitted)"; exit 0
fi
# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
set +m 2>/dev/null
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JID on $(hostname) NSLOTS=${NSLOTS:-unset}"
mkdir -p "$LOGD" "$J" "$DONE" "$OUT1/csv" "$(dirname "$IDF")" || die "cannot create the output folders under $TESTING"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
[ "$(cat "$IDF")" = "$IDENT" ] || die "internal: $IDF does not hold this job's identity"
cp -p "$0" "$LOGD/job_script.sh" 2>/dev/null; printf '%s\n' "$IDENT" > "$LOGD/identity.txt"
( cd "$BUNDLE" && printf '%s\n' "$LISTED" | while IFS= read -r f; do sha256sum "$f"; done ) > "$LOGD/bundle_sha256.txt" || die "provenance stamp failed"
FAILED=""
stage() {   # stage <name> <log> <python args...>: skipped when its marker exists; else run (tee), marker on rc 0
  local name="$1" log="$2"; shift 2
  if [ -f "$DONE/$name.ok" ]; then echo "---------------- stage $name: DONE-EARLIER ($DONE/$name.ok)"; return 0; fi
  echo "---------------- stage $name: $(date -u '+%Y-%m-%dT%H:%M:%SZ') python $*"
  ( py_env; "$PY" "$@" ) > "$LOGD/$log" 2>&1; local rc=$?
  tail -4 "$LOGD/$log" | sed 's/^/    /'
  if [ "$rc" = 0 ]; then date -u > "$DONE/$name.ok"; echo "  stage $name OK"; else echo "  stage $name FAILED (rc $rc; log $LOGD/$log)"; FAILED="$FAILED $name"; fi
  return "$rc"
}
# P: the shared tables copied ONCE (cp -p; the copy's sha256 list logged), then the new keys appended to the copy
if [ ! -f "$DONE/P_copy.ok" ]; then
  [ ! -e "$PRICES" ] || mv "$PRICES" "$PRICES.incomplete_$JID" || die "cannot move an unfinished price copy aside"
  cp -rp "$PRICES0" "$PRICES" || die "cannot copy $PRICES0 -> $PRICES"
  ( cd "$PRICES0" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ) > "$LOGD/shared_prices_sha256.txt"
  ( cd "$PRICES" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ) | cmp -s - "$LOGD/shared_prices_sha256.txt" || die "the price copy differs from the shared tables"
  date -u > "$DONE/P_copy.ok"
fi
stage P prices.log "${CMDP[@]}" || { echo "prices failed: nothing else runs"; FAILED="$FAILED P"; }
if [ -z "$FAILED" ]; then
  ( cd "$PRICES0" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ) | cmp -s - "$LOGD/shared_prices_sha256.txt" \
    || { echo "ERROR: the SHARED price tables changed during this job (never written by it): stop"; exit 1; }
  if stage T trace.log "${CMDT[@]}"; then stage TV trace_tags.log "${CMDTV[@]}"; fi
  ok=1
  for gm in $GROUP_M; do
    G="${gm%%:*}"; Mm="${gm##*:}"; gm_cmds "$G" "$Mm"
    stage "F_${G}_M${Mm}" "fullT_${G}_M${Mm}.log" "${CMDF[@]}" || { ok=0; continue; }
    stage "S_${G}_M${Mm}" "summarize_${G}_M${Mm}.log" "${CMDS[@]}" || ok=0
    stage "CP_${G}_M${Mm}" "compare_${G}_M${Mm}.log" "${CMDC[@]}" || ok=0
  done
  if [ "$ok" = 1 ]; then
    if stage V verify_cost.log "${CMDV[@]}" && stage VA verify_tags.log "${CMDVA[@]}"; then
      stage B cost_breakdown.log "${CMDB[@]}"
      if [ ! -f "$DONE/PL.ok" ]; then   # an unfinished earlier plot stage: moved aside, never deleted (arm_plots never overwrites a run folder)
        for d in "$ALLX" $(for k in "${KEYS[@]}"; do for t in png csv json; do echo "$TESTING/$t/$C/$(afolder "$k")/$RUNF"; done; done); do
          [ -e "$d" ] && { mv "$d" "$d.incomplete_$JID" || die "cannot move $d aside"; echo "plots: unfinished $d moved to $d.incomplete_$JID"; }
        done
      fi
      if stage PL arm_plots_stdout.log "${CMDPL[@]}"; then mkdir -p "$ALLX" && cp -f "$OUT4" "${OUT4%.csv}.md" "$ALLX/" 2>/dev/null; fi
    fi
  else echo "a full-T / summarize / compare stage failed: verify, breakdown and plots are skipped"; FAILED="$FAILED fullT"; fi
fi
for k in "${KEYS[@]}"; do   # 0 PNG in an arm's run folder = FAILED (counted here, outside the tee pipeline)
  n="$(find "$TESTING/png/$C/$(afolder "$k")/$RUNF" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"; [ "$n" -gt 0 ] || FAILED="$FAILED zeroPNG:$(afolder "$k")"
done
{
echo "=================================================================="
echo "SUMMARY job $JID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')   scheme rules $REQ_RULES, cost convention $REQ_CONV, run $RUNF"
echo "  stage markers: $(ls "$DONE" 2>/dev/null | sed 's/\.ok$//' | paste -sd' ' -)"
echo "  row lines: $(cat "$OUT1"/csv/rows_*.csv 2>/dev/null | grep -vc '^label,')   (234 cells x ${#KEYS[@]} arms = $((234 * ${#KEYS[@]})) expected)"
echo "OUTPUTS:"
for d in "$IDF" "$LOGD" "$J" "$PRICES" "$OUT2" "$OUT1" "$OUT4" "$ALLX"; do echo "  $d"; done
for k in "${KEYS[@]}"; do
  fd="$(afolder "$k")"; P="$TESTING/png/$C/$fd/$RUNF"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
  printf '  arm %-20s %-48s %5s PNG\n' "$k" "$fd" "$n"
  for t in png csv json; do echo "    $TESTING/$t/$C/$fd/$RUNF/"; done
done
echo "NOT RUN: the stop-rule replay (no replay rule for the new arms)."
[ -z "$FAILED" ] && echo "ALL STAGES OK" || echo "FAILED:$FAILED"
echo "code folder (never touch while running): $BUNDLE"
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
[ -z "$FAILED" ] && exit 0
exit 1
