#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_g7_g8
#$ -q ib.q
#$ -pe smp 96
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh -- ONE mseas SGE job (25 Oct 2026): the CURRENT NN2 nets (n2_v3 offline,
# n2_v3_loop1 in-loop; production sha256 pins of 23 Oct) under scheme rules g7_20261024 AND g8_20261025 (g8 = g7 + rule 8, net
# withdrawal: integrators/sanaa/rhem3.py module top), cost convention nofeat_nobk_arith_v1:
#   (a) main campaign   : the 234 full-T cells of test groups 1 and 5 (benchmark/fullT_cells_20261022.json) x the 8 arms of job 1903873,
#                         per-pass stop trace on the SAME 234 cells (--rows-cells), once per rule set
#   (b) unseen equations: Fisher-KPP, Buckley-Leverett, Zeldovich, traffic flow, cubic flux (benchmark/generalisation.py), 70 cells x 8 arms
#                         of job 1903872 (trace / full-T / compare / plots as that job), once per rule set
#   (c) failure investigation: the 8 cells where a net arm went 'rejected regime' while base did not in job 1903872
#                         (benchmark/rejected_regime_cells_20261025.json), all 8 arms, per-pass stop trace under g6, g7 AND g8 + the
#                         reduced tables (benchmark/rejected_regime_investigation.py). Tables only, no plots.
# Every arm runs with rules_v=<tag> appended to its table spec (arm_guard accepts exactly that suffix). The base arm (no net) runs once
# per tag too: g8 == g7 for it (pinned by tests/test_rhem3_rules_g8.py); each tag's tables and plots are then self-contained.
# ARMS (benchmark/arm_tree.py, folder = meaning): base_picard_no_net, offline_net_old_stop, inloop_net_old_stop, offline_net_Dk_stop,
#   inloop_net_Dk_stop, inloop_net_trust_weighted_ck_charge, inloop_net_change_in_correction_charge, inloop_net_Dk_stop_gate_q0p2.
# BUNDLE: own folder inside the main bundle root D (D/HOI_nn2_g7_and_g8_rerun_and_failure_investigation_20261025/). D/scripts/env.sh is
#   READ in a subshell (back-ends, threads, HOI_RESULTS, HOI_REF_DIR), never sourced. Reads only: D/models/{n2_v3,n2_v3_loop1} (pinned),
#   the reference cache and comparator rows of env.sh, the shared price tables (copied once). Writes: the tree below only.
# Submit from this bundle folder (bash or csh):   qsub -cwd scripts/submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh
# Resume: the same line again (stage markers kept; ladders skip written rows). Plan + every folder + every guard: bash <this> --dry-run
# Queue ib.q, -pe smp 96 (a 128-slot ibamd node; the 16-slot training job 1903876 leaves 112 free on its node), qg-env; never ibamd.q,
#   never h_vmem. The g7 and g8 halves of (a)+(b) run CONCURRENTLY, 48 workers each (as the g6 jobs 1903873 / 1903872, 63 / 71 min at
#   48 slots); estimated wall: references + prices ~0.3 h, (c) ~0.2 h, then max over the tags of (a)+(b) ~2.5 h -> ~3 h in all.
# OUTPUT TREE (R = D/data/comparators/testing; MODEL = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only; <stamp> = <UTC date>_<HHMM> of
#   the first job of this bundle; <run tag> = run_<stamp>_rules_g7_20261024 and run_<stamp>_rules_g8_20261025, side by side in every arm folder):
#   (a) R/{png,csv,json}/MODEL/full_T_test_groups_1_and_5/<arm folder>/<run tag>/<kind>/<group>/...
#       R/csv/MODEL/full_T_test_groups_1_and_5/all_arms_side_by_side/<run tag>/
#       R/csv/MODEL/full_T_test_groups_1_and_5/all_arms_stop_trace_and_raw_runs/<run tag>/{full_T_runs_raw,per_pass_stop_trace,cost_breakdown_by_convention.csv}
#       R/csv/MODEL/full_T_test_groups_1_and_5/all_arms_stop_trace_and_raw_runs/run_<stamp>_price_tables_shared_copy/   (both tags)
#   (b) R/{png,csv,json}/MODEL/NN2_generalisation_high_q_test_cases/<equation>/<arm folder>/<run tag>/...
#       R/csv/MODEL/NN2_generalisation_high_q_test_cases/<equation>/all_arms_side_by_side/<run tag>/   (cost breakdown)
#       R/csv/MODEL/NN2_generalisation_high_q_test_cases/all_cases_side_by_side/<run tag>/per_pass_stop_trace/
#       R/csv/MODEL/NN2_generalisation_high_q_test_cases/all_cases_stop_trace_and_raw_runs/<run tag>/{<equation>/csv,no_comparator_rows}
#       R/csv/MODEL/NN2_generalisation_high_q_test_cases/all_cases_stop_trace_and_raw_runs/run_<stamp>_{reference_solutions,price_tables_g6_shared_copy}/  (both tags)
#   (c) R/csv/MODEL/net_arm_rejected_regime_investigation/run_<stamp>_rules_g6_20261023_g7_20261024_g8_20261025/
#                                                      {per_pass_stop_trace_rules_<tag> x 3, tables}
#   R/log/MODEL/g7_and_g8_rerun_and_failure_investigation/job_<id>/   every stage log; OUTPUTS.txt (path list, PNG count per arm folder)
#   R/json/MODEL/g7_and_g8_rerun_and_failure_investigation/job_identity_bundle_<manifest sha 16>.txt   resume identity
# STAGE ORDER: references, prices (alone) -> (c) three traces + tables -> {g7: (a) then (b)} || {g8: (a) then (b)}.
# Exit: 0 every stage OK; 1 a stage FAILED (or an arm folder with 0 PNG); 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh
BNAME=HOI_nn2_g7_and_g8_rerun_and_failure_investigation_20261025
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_g7_and_g8_rerun_and_failure_investigation_manifest.sha256
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
REQ_CONV=nofeat_nobk_arith_v1
G6R=g6_20261023; G7R=g7_20261024; G8R=g8_20261025; TAGS="$G7R $G8R"
SUB_A=full_T_test_groups_1_and_5; SUB_B=NN2_generalisation_high_q_test_cases; SUB_C=net_arm_rejected_regime_investigation; SUB_J=g7_and_g8_rerun_and_failure_investigation
CELLS_A_REL=HighOrderIntegration/benchmark/fullT_cells_20261022.json; N_A=234
CELLS_B_REL=HighOrderIntegration/benchmark/generalisation_cells_20261023.json; N_B=70
CELLS_C_REL=HighOrderIntegration/benchmark/rejected_regime_cells_20261025.json; N_C=8
GROUP_M="T1:256 T5:256 T1hiM:512 T1hiM:1024 T1hiM:2048 T5hiM:512 T5hiM:1024 T5hiM:2048"
JOB_KEYS_EXPECT="base,N2,N2loop,N2_Drate,N2loop_Drate,N2loop_trust_charge,N2loop_drate_dc,N2loop_Drate_gate20"
# the PRODUCTION nets (sha256 read on mseas 23 Oct and again 25 Oct, read-only)
NET_SHA_PIN="n2_v3/manifest.json 095832d07e7d511da016fd25d008a349b31f6e5de7b43a590635ef52d86e829a
n2_v3/weights.pt c91b1bbaa5edf7c9d086562c3edecd3db28a24a1be41690e3ac4a73a870e8a89
n2_v3_loop1/manifest.json a01b5008914246cdef379ec253d8fefcfa51850487ac5bc03d3b277ce0a4e05c
n2_v3_loop1/weights.pt 4d4b8858b6900bb1a4ec62b1ba86a9c22c1b7faeffce93aadd30c04c589ecff2"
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
D="$(cd "$BUNDLE/.." && pwd)"
case "$BUNDLE" in "$D/HighOrderIntegration"|"$D") die "this bundle must sit in its own folder inside the main bundle root (found $BUNDLE)";; esac
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
NS="${NSLOTS:-96}"; NT2=$(( NS / 2 )); [ "$NT2" -ge 1 ] || NT2=1        # workers per rule-set half (the two halves run concurrently)
MANIFEST="$BUNDLE/$MANIFEST_REL"
TESTING="$D/data/comparators/testing"
PRICES0="$TESTING/$RUN/prices"
# the unseen-equation campaign's SHARED tables = the ones job 1903872 (g6) measured; every later rule set prices on a COPY of them
# (26 Oct, job 1904010 measured new tables here: Cmeas x0.72-1.65 against g6 for identical work)
PRICES_B0="$TESTING/NN2_generalisation_high_q_test_cases_raw_work/run_2026-10-23_rules_g6_20261023/price_tables"
DATA="$D/data/$RUN"
# ------------------------------------------------------------------ guards: this bundle's files
miss=""
for f in "$MANIFEST" "$BUNDLE/DEPLOYED_COMMIT.txt" "$D/scripts/env.sh" "$BUNDLE/$CELLS_A_REL" "$BUNDLE/$CELLS_B_REL" "$BUNDLE/$CELLS_C_REL"; do [ -f "$f" ] || miss="$miss $f"; done
for p in $(printf '%s\n' "$NET_SHA_PIN" | awk '{print $1}'); do [ -f "$D/models/$p" ] || miss="$miss $D/models/$p"; done
[ -d "$TESTING" ] || miss="$miss $TESTING/"
[ -d "$PRICES0/csv" ] || miss="$miss $PRICES0/csv/"
[ -d "$PRICES_B0/csv" ] || miss="$miss $PRICES_B0/csv/"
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
for f in "scripts/$ME" "$CELLS_A_REL" "$CELLS_B_REL" "$CELLS_C_REL" DEPLOYED_COMMIT.txt HighOrderIntegration/integrators/sanaa/rhem3.py \
         HighOrderIntegration/benchmark/group.py HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/arm_plots.py \
         HighOrderIntegration/benchmark/arm_guard.py HighOrderIntegration/benchmark/generalisation.py HighOrderIntegration/benchmark/rejected_regime_investigation.py \
         HighOrderIntegration/benchmark/run_metrics.py HighOrderIntegration/equations/reaction_transport.py HighOrderIntegration/ml/validation/fullT.py; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
[ "$DRY_RUN" = 1 ] || cmp -s "$0" "$BUNDLE/scripts/$ME" || die "the spooled job script differs from the bundle copy scripts/$ME (edited after packaging?)"
[ -d "$BUNDLE/models" ] && die "this bundle holds a models/ folder: refused (the nets are read from $D/models only)"
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
COMMIT="$(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"
for x in "A:$CELLS_A_REL:$N_A" "B:$CELLS_B_REL:$N_B" "C:$CELLS_C_REL:$N_C"; do
  IFS=: read -r t f n <<< "$x"; got="$(grep -c '"label"' "$BUNDLE/$f")"; [ "$got" = "$n" ] || die "$f holds $got cells, expected $n"
done
while read -r f want; do
  got="$(sha256sum "$D/models/$f" | cut -c1-64)"
  [ "$got" = "$want" ] || die "net file $D/models/$f has sha256 $got, the production pin is $want: refused"
done <<< "$NET_SHA_PIN"
NETSHA="$(printf '%s\n' "$NET_SHA_PIN" | awk '{print $2}' | paste -sd, -)"
ENVV="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "$HOI_BACKEND $HOI_EXPECT_BACKEND $HOI_DATA_BACKEND $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS|${HOI_RESULTS:-}|${HOI_REF_DIR:-}" ) 2>/dev/null | tail -1)"
[ "${ENVV%%|*}" = "banded banded banded 1 1 1" ] || die "the main bundle's scripts/env.sh now sets '${ENVV%%|*}' (expected 'banded banded banded 1 1 1'): update this script first"
CMP_RESULTS="$(printf '%s' "$ENVV" | cut -d'|' -f2)"; REFD_MAIN="$(printf '%s' "$ENVV" | cut -d'|' -f3)"
case "$CMP_RESULTS" in /*) ;; ?*) CMP_RESULTS="$D/$CMP_RESULTS" ;; esac
case "$REFD_MAIN" in /*) ;; ?*) REFD_MAIN="$D/$REFD_MAIN" ;; esac
[ -n "$CMP_RESULTS" ] && [ -d "$CMP_RESULTS" ] || die "env.sh HOI_RESULTS '$CMP_RESULTS' (the comparator rows root) is not a folder"
[ -n "$REFD_MAIN" ] && [ -d "$REFD_MAIN" ] || die "env.sh HOI_REF_DIR '$REFD_MAIN' (the reference cache) is not a folder"
REFD_CUR="$REFD_MAIN"; RES_CUR="$BUNDLE/package_results_scratch"      # stage environment, set per stage
py_env() {
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || { echo "no venv: $VENV/bin/activate"; exit 2; }; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_DATA="$DATA" HOI_MODELS="$D/models" HOI_REF_DIR="$REFD_CUR" HOI_REF_NOBUILD=1 HOI_RESULTS="$RES_CUR"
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
IG="$( (py_env; export HOI_PY_TARGET=3.11; "$PY" -m HighOrderIntegration.benchmark.import_gate $([ "$DRY_RUN" = 1 ] && echo --torch-optional) \
       && "$PY" -c 'import importlib, sys
for m in sys.argv[1:]: importlib.import_module(m)
print("stage modules import OK")' HighOrderIntegration.ml.validation.fullT HighOrderIntegration.ml.$RUN.evaluate HighOrderIntegration.benchmark.generalisation \
         HighOrderIntegration.benchmark.rejected_regime_investigation HighOrderIntegration.benchmark.recost_rows HighOrderIntegration.benchmark.cost_convention_breakdown \
         HighOrderIntegration.benchmark.arm_tree HighOrderIntegration.benchmark.arm_plots HighOrderIntegration.benchmark.arm_guard; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$IG")" = 0 ] || die "import gate FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | grep -iv '^warning' | tail -12)"
COST_TAG="$(pyq -c 'from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)' | tail -1)"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required '$REQ_CONV'"
RULES_TAG="$(pyq -c 'from HighOrderIntegration.integrators.sanaa import rhem3 as R; print(R.RULES_DEFAULT, R.RULES_G6, R.RULES_G7, R.RULES_G8)' | tail -1)"
[ "$RULES_TAG" = "$G7R $G6R $G7R $G8R" ] || die "rhem3 rule tags read as '${RULES_TAG:-<import failed>}', required '$G7R $G6R $G7R $G8R' (default g7)"
MV="$(pyq -c 'from HighOrderIntegration.benchmark import run_metrics as M; print(M.METRICS_VERSION, "m_net_withdrawn_steps" in M.DEFS)' | tail -1)"
[ "$MV" = "run_metrics_v3_20261025 True" ] || die "run_metrics read as '$MV' (expected run_metrics_v3_20261025 with m_net_withdrawn_steps)"
MODEL="$(pyq -c 'from HighOrderIntegration.benchmark import arm_tree as AT; print(AT.MODEL)' | tail -1)"
[ "$MODEL" = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only ] || die "arm_tree.MODEL read as '$MODEL'"
C_A="$MODEL/$SUB_A"; C_B="$MODEL/$SUB_B"; C_C="$MODEL/$SUB_C"; C_J="$MODEL/$SUB_J"
GEN=(-m HighOrderIntegration.benchmark.generalisation)
INV=(-m HighOrderIntegration.benchmark.rejected_regime_investigation)
# ---- arms: the g6 job's 8 table arms; the unseen-equation lane gives the same specs; every rule set = the spec + rules_v=<tag>
KEYS_A="$(pyq -c 'from HighOrderIntegration.benchmark import arm_tree as AT; print(",".join(AT.job_keys()))' | tail -1)"
[ "$KEYS_A" = "$JOB_KEYS_EXPECT" ] || die "arm_tree.job_keys() read as '$KEYS_A', expected '$JOB_KEYS_EXPECT'"
IFS=',' read -r -a KEYS <<< "$KEYS_A"
AS="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard specs --keys "$KEYS_A"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$AS")" = 0 ] || die "arm_guard specs refused: $(printf '%s\n' "$AS" | grep -v '^rc=' | tail -3)"
ARMS_TABLE="$(printf '%s\n' "$AS" | grep -v '^rc=' | tail -1)"
ARMS_GEN="$(pyq "${GEN[@]}" arms | grep '=' | tail -1)"
[ "$ARMS_GEN" = "$ARMS_TABLE" ] || die "the unseen-equation arms differ from the main arms:
  main: $ARMS_TABLE
  gen : $ARMS_GEN"
declare -A ARMS=()
for R in $G6R $G7R $G8R; do
  ARMS[$R]="$(pyq "${INV[@]}" with-rules "$ARMS_TABLE" "$R" | tail -1)"
  [[ "${ARMS[$R]}" == *"rules_v=$R"* ]] || die "arm string for $R unreadable: '${ARMS[$R]}'"
done
for R in $TAGS; do
  AG="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard arms --arms "${ARMS[$R]}" --rules "$R"; echo "rc=$?") 2>&1 | tr -d '\r')"
  [ "$(gate_rc "$AG")" = 0 ] || die "arm guard refused under $R:
$(printf '%s\n' "$AG" | grep -v '^rc=' | tail -12)"
  GA="$( (py_env; "$PY" "${GEN[@]}" check-arms "${ARMS[$R]}" "$R"; echo "rc=$?") 2>&1 | tr -d '\r')"
  [ "$(gate_rc "$GA")" = 0 ] || die "generalisation check-arms refused under $R: $(printf '%s\n' "$GA" | grep -v '^rc=' | tail -5)"
done
GA6="$( (py_env; "$PY" "${GEN[@]}" check-arms "${ARMS[$G6R]}" "$G6R"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$GA6")" = 0 ] || die "investigation arms do not construct under $G6R: $(printf '%s\n' "$GA6" | grep -v '^rc=' | tail -3)"
FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS_TABLE")"
[ "$(printf '%s\n' "$FOLDERS" | grep -c ' -> ')" = "${#KEYS[@]}" ] || die "arm_tree --check did not give one folder per arm: $FOLDERS"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }
# ---- cells resolve; comparator dirs (main); equations (unseen)
CC="$( (py_env; "$PY" -m HighOrderIntegration.ml.$RUN.evaluate check-cells --cells "$CELLS_A_REL" --groups T1hiM,T5hiM --M 512,1024,2048 --allow-resolution-check-256; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$CC")" = 0 ] || die "the main cells do not resolve: $(printf '%s\n' "$CC" | grep -v '^rc=' | tail -3)"
mapfile -t CASE_LINES < <(pyq "${GEN[@]}" cases | grep -E '^[a-z0-9_]+ G[A-Za-z0-9]+ G[A-Za-z0-9]+hiM F[0-9]+$')
[ "${#CASE_LINES[@]}" = 5 ] || die "generalisation cases gave ${#CASE_LINES[@]} cases (expected 5)"
HI_GROUPS="$(printf '%s\n' "${CASE_LINES[@]}" | awk '{print $3}' | paste -sd, -)"
CCB="$( (py_env; "$PY" "${GEN[@]}" evaluate check-cells --cells "$CELLS_B_REL" --groups "$HI_GROUPS" --M 1024 --allow-resolution-check-256; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$CCB")" = 0 ] || die "the unseen-equation cells do not resolve: $(printf '%s\n' "$CCB" | grep -v '^rc=' | tail -3)"
CCC="$( (py_env; "$PY" -c 'import sys
from HighOrderIntegration.benchmark import generalisation as G
G.install()
from HighOrderIntegration.ml.validation import fullT as FT
cs = FT._load_cells(sys.argv[1]); [FT._cell_setting(c) for c in cs]
g = FT._load_cells(sys.argv[2]); have = {(c["group"], int(c["M"]), int(c["Nt"]), c["label"]) for c in g}
bad = [c["label"] for c in cs if (c["group"], int(c["M"]), int(c["Nt"]), c["label"]) not in have]
assert not bad, ("investigation cells not among the unseen-equation cells", bad)
print(len(cs), "investigation cells resolve and are unseen-equation full-T cells")' "$CELLS_C_REL" "$CELLS_B_REL"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$CCC")" = 0 ] || die "the investigation cells: $(printf '%s\n' "$CCC" | grep -v '^rc=' | tail -3)"
declare -A CMPDIR=()
for G in T1 T5 T1hiM T5hiM; do
  CMPDIR[$G]="$( (py_env; export HOI_RESULTS="$CMP_RESULTS"; "$PY" -c 'import sys
from HighOrderIntegration import paths
print(paths.rows_dir(sys.argv[1]))' "$G") 2>/dev/null | tr -d '\r' | tail -1)"
  [ -n "${CMPDIR[$G]}" ] && [ -d "${CMPDIR[$G]}" ] || die "comparator rows dir of $G '${CMPDIR[$G]}' is not a folder"
done
# ---- run stamp (identity file on resume) and the tree
IDF="$TESTING/json/$C_J/job_identity_bundle_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then RUN_DATE="$(sed -n 's/^run_date //p' "$IDF")"; RUN_TIME="$(sed -n 's/^run_time //p' "$IDF")"
else RUN_DATE="$(date -u +%Y-%m-%d)"; RUN_TIME="$(date -u +%H%M)"; fi
[[ "$RUN_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ && "$RUN_TIME" =~ ^[0-2][0-9][0-5][0-9]$ ]] || die "run date / time '$RUN_DATE' '$RUN_TIME' unreadable ($IDF)"
STAMP="${RUN_DATE}_${RUN_TIME}"
runf() { echo "run_${STAMP}_rules_$1"; }
XA="$TESTING/csv/$C_A/all_arms_stop_trace_and_raw_runs"; XB="$TESTING/csv/$C_B/all_cases_stop_trace_and_raw_runs"
PRA="$XA/run_${STAMP}_price_tables_shared_copy"; REFB="$XB/run_${STAMP}_reference_solutions"; PRB="$XB/run_${STAMP}_price_tables_g6_shared_copy"
JC="$TESTING/csv/$C_C/run_${STAMP}_rules_${G6R}_${G7R}_${G8R}"; TABC="$JC/tables"
DONE="$TESTING/csv/$C_J/stage_done/run_${STAMP}"; LOGD="$TESTING/log/$C_J/job_$JID"
IDENT="manifest_sha256 $MSHA
run_date $RUN_DATE
run_time $RUN_TIME
cost_convention $COST_TAG
rule_sets $G7R $G8R (investigation also $G6R)
nets $NETSHA
cells_main $(sha256sum "$BUNDLE/$CELLS_A_REL" | cut -c1-64)
cells_unseen $(sha256sum "$BUNDLE/$CELLS_B_REL" | cut -c1-64)
cells_investigation $(sha256sum "$BUNDLE/$CELLS_C_REL" | cut -c1-64)
shared_prices $PRICES0
arms $ARMS_TABLE"
if [ -f "$IDF" ]; then
  [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs from this bundle / arms / nets (diff it); for a NEW run move that file aside"
  RESUME=1
else
  for d in "$JC" "$PRA" "$REFB" "$PRB" $(for R in $TAGS; do echo "$XA/$(runf "$R")" "$XB/$(runf "$R")"; done); do
    [ ! -e "$d" ] || die "$d exists but $IDF is missing (outputs of unknown provenance; move it aside)"
  done
  RESUME=0
fi
CMD_BR=("${GEN[@]}" refs --workers "$NS")
CMD_BP=("${GEN[@]}" evaluate prices --groups "$HI_GROUPS" --M 1024 --price-dir "$PRB" --arms "${ARMS[$G7R]}" --allow-resolution-check-256 --no-new-tables)
CMD_AP=(-m HighOrderIntegration.ml.$RUN.evaluate prices --groups T1hiM,T5hiM --M 512,1024,2048 --allow-resolution-check-256 --price-dir "$PRA" --arms "${ARMS[$G7R]}" --no-new-tables)
CMD_CS=("${INV[@]}" summarize --trace "$G6R=$JC/per_pass_stop_trace_rules_$G6R" --trace "$G7R=$JC/per_pass_stop_trace_rules_$G7R" --trace "$G8R=$JC/per_pass_stop_trace_rules_$G8R" --out "$TABC")
echo "=================================================================="
echo "nn2_g7_g8 job $JID  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem; the g7 and g8 halves concurrent, $NT2 workers each)"
echo "  bundle   : $BUNDLE   commit $COMMIT   (main bundle root $D)"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF, no models/ here; env.sh values read (not sourced)"
echo "             cost convention $COST_TAG; rule sets $G7R + $G8R (investigation also $G6R); metrics $MV; nets match the production pins"
echo "             cells: $N_A main, $N_B unseen-equation, $N_C investigation (all resolve)"
echo "  arms     : ${#KEYS[@]} (benchmark/arm_tree.py job_keys), each run with rules_v=<tag>"
for e in ${ARMS_TABLE//;/ }; do k="${e%%=*}"; printf '             %-20s -> %-40s %s\n' "$k" "$(afolder "$k")" "${e#*=}"; done
echo "  refs     : main $REFD_MAIN (read only); unseen equations built into $REFB"
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches" || echo "no (first job; $IDF is written)")"
echo "=================================================================="
plan_tag() {   # R -> the folders of one rule-set half
  local R="$1" RF; RF="$(runf "$R")"
  echo "  [$R] $XA/$RF/{full_T_runs_raw,per_pass_stop_trace,cost_breakdown_by_convention.csv}"
  echo "  [$R] $TESTING/csv/$C_A/all_arms_side_by_side/$RF"
  echo "  [$R] $XB/$RF/{<equation>/csv,no_comparator_rows}"
  echo "  [$R] $TESTING/csv/$C_B/all_cases_side_by_side/$RF/per_pass_stop_trace"
  for l in "${CASE_LINES[@]}"; do set -- $l; echo "  [$R] $TESTING/csv/$C_B/$1/all_arms_side_by_side/$RF"; done
  for k in "${KEYS[@]}"; do for t in png csv json; do echo "  [$R] $TESTING/$t/$C_A/$(afolder "$k")/$RF"; done; done
  for l in "${CASE_LINES[@]}"; do set -- $l; for k in "${KEYS[@]}"; do for t in png csv json; do echo "  [$R] $TESTING/$t/$C_B/$1/$(afolder "$k")/$RF"; done; done; done
}
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$DONE" "$REFB" "$PRB" "$PRA" "$JC/per_pass_stop_trace_rules_$G6R" "$JC/per_pass_stop_trace_rules_$G7R" "$JC/per_pass_stop_trace_rules_$G8R" "$TABC"; do echo "  $d"; done
  for R in $TAGS; do plan_tag "$R"; done
  echo "main-campaign plot kinds per arm folder (arm_plots, unchanged): cost_vs_error_vs_comparators, cost_vs_M_at_equal_error_vs_comparators, order_of_accuracy_vs_comparators,"
  echo "  largest_stable_step_vs_comparators, and for net arms cost_vs_error_vs_base, passes_per_step_vs_base, net_calls_per_step, fallbacks_vs_base, cost_breakdown"
  echo "unseen-equation plot kinds (generalisation.plots, unchanged): the vs-base kinds + order / largest-stable-step canvases"
  echo "job-side commands (python = the qg-env python3, cwd $BUNDLE):"
  for c in BR BP AP CS; do eval "printf '  [%s] python ' $c; printf '%q ' \"\${CMD_$c[@]}\"; echo"; done
  echo "  [C <tag>] python ${GEN[*]} trace-cells --arms <the 8 arms + rules_v=<tag>> --cells $CELLS_C_REL --rows-cells $CELLS_B_REL --out $JC/per_pass_stop_trace_rules_<tag> --workers $NS   (tags $G6R $G7R $G8R)"
  echo "  [A <tag>] fullT trace-cells (234 cells, --rows-cells), arm_guard trace, 8 x (evaluate ladder --cells, summarize, compare), recost_rows --verify-only, arm_guard rows, cost_convention_breakdown, arm_plots"
  echo "  [B <tag>] generalisation trace-cells (70 cells), check-trace, per equation: evaluate ladder / compare (M 256, 1024), recost_rows --verify-only, check-rows, cost_convention_breakdown, plots"
  echo "submit (from $BUNDLE; bash or csh):  qsub -cwd scripts/$ME"
  echo "READY (dry run: guards passed; nothing run, nothing submitted)"; exit 0
fi
# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
set +m 2>/dev/null
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JID on $(hostname) NSLOTS=${NSLOTS:-unset}"
mkdir -p "$LOGD" "$DONE" "$JC" "$XA" "$XB" "$(dirname "$IDF")" || die "cannot create the output folders under $TESTING"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
[ "$(cat "$IDF")" = "$IDENT" ] || die "internal: $IDF does not hold this job's identity"
cp -p "$0" "$LOGD/job_script.sh" 2>/dev/null; printf '%s\n' "$IDENT" > "$LOGD/identity.txt"
( cd "$BUNDLE" && printf '%s\n' "$LISTED" | while IFS= read -r f; do sha256sum "$f"; done ) > "$LOGD/bundle_sha256.txt" || die "provenance stamp failed"
FAILF="$LOGD/failed_stages.txt"; : >> "$FAILF"
stage() {   # stage <name> <log> <python args...>: skipped when its marker exists; else run, marker on rc 0. Env: REFD_CUR / RES_CUR
  local name="$1" log="$2"; shift 2
  if [ -f "$DONE/$name.ok" ]; then echo "---------------- stage $name: DONE-EARLIER"; return 0; fi
  echo "---------------- stage $name: $(date -u '+%Y-%m-%dT%H:%M:%SZ') python $*"
  ( py_env; "$PY" "$@" ) > "$LOGD/$log" 2>&1; local rc=$?
  tail -3 "$LOGD/$log" | sed "s/^/    [$name] /"
  if [ "$rc" = 0 ]; then date -u > "$DONE/$name.ok"; echo "  stage $name OK"; else echo "  stage $name FAILED (rc $rc; log $LOGD/$log)"; echo "$name" >> "$FAILF"; fi
  return "$rc"
}
psha() { ( cd "$1" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ); }
# ---- shared, sequential: references (unseen equations), prices (alone: no other stage runs while prices are timed)
REFD_CUR="$REFB"; RES_CUR="$XB/run_${STAMP}_package_results_scratch"; mkdir -p "$REFB"
stage B_R unseen_references.log "${CMD_BR[@]}"
if [ ! -f "$DONE/B_copy.ok" ]; then     # the g6 unseen-equation tables copied once (never measured anew: --no-new-tables)
  [ ! -e "$PRB" ] || mv "$PRB" "$PRB.incomplete_$JID" || die "cannot move an unfinished price copy aside"
  cp -rp "$PRICES_B0" "$PRB" && psha "$PRICES_B0" > "$LOGD/shared_prices_unseen_sha256.txt" && psha "$PRB" | cmp -s - "$LOGD/shared_prices_unseen_sha256.txt" \
    && date -u > "$DONE/B_copy.ok" || { echo "  unseen price copy FAILED"; echo B_copy >> "$FAILF"; }
fi
[ -f "$DONE/B_R.ok" ] && [ -f "$DONE/B_copy.ok" ] && stage B_P unseen_prices.log "${CMD_BP[@]}"
REFD_CUR="$REFD_MAIN"; RES_CUR="$XA/run_${STAMP}_package_results_scratch"
if [ ! -f "$DONE/A_copy.ok" ]; then
  [ ! -e "$PRA" ] || mv "$PRA" "$PRA.incomplete_$JID" || die "cannot move an unfinished price copy aside"
  cp -rp "$PRICES0" "$PRA" && psha "$PRICES0" > "$LOGD/shared_prices_sha256.txt" && psha "$PRA" | cmp -s - "$LOGD/shared_prices_sha256.txt" \
    && date -u > "$DONE/A_copy.ok" || { echo "  price copy FAILED"; echo A_copy >> "$FAILF"; }
fi
[ -f "$DONE/A_copy.ok" ] && stage A_P main_prices.log "${CMD_AP[@]}"
psha "$PRICES0" | cmp -s - "$LOGD/shared_prices_sha256.txt" || { echo "ERROR: the SHARED price tables changed during this job: stop"; exit 1; }
[ ! -f "$LOGD/shared_prices_unseen_sha256.txt" ] || psha "$PRICES_B0" | cmp -s - "$LOGD/shared_prices_unseen_sha256.txt" || { echo "ERROR: the SHARED unseen-equation price tables changed during this job: stop"; exit 1; }
# ---- (c) investigation: three traces (all slots), then the tables
if [ -f "$DONE/B_R.ok" ]; then
  REFD_CUR="$REFB"; RES_CUR="$XB/run_${STAMP}_package_results_scratch"
  for R in $G6R $G7R $G8R; do
    stage "C_$R" "investigation_trace_$R.log" "${GEN[@]}" trace-cells --arms "${ARMS[$R]}" --cells "$CELLS_C_REL" --rows-cells "$CELLS_B_REL" \
          --out "$JC/per_pass_stop_trace_rules_$R" --workers "$NS"
  done
  [ -f "$DONE/C_$G6R.ok" ] && [ -f "$DONE/C_$G7R.ok" ] && [ -f "$DONE/C_$G8R.ok" ] && stage C_tables investigation_tables.log "${CMD_CS[@]}"
fi
# ---- one rule-set half: (a) then (b), NT2 workers
run_tag() {
  local R="$1" RF OUT1 OUT2 OUT4 ALLA WB TRB ok G Mm x l CASE LO HI CW gm g m rows BK d k t A="${ARMS[$1]}"
  RF="$(runf "$R")"; OUT1="$XA/$RF/full_T_runs_raw"; OUT2="$XA/$RF/per_pass_stop_trace"; OUT4="$XA/$RF/cost_breakdown_by_convention.csv"
  ALLA="$TESTING/csv/$C_A/all_arms_side_by_side/$RF"; WB="$XB/$RF"; TRB="$TESTING/csv/$C_B/all_cases_side_by_side/$RF/per_pass_stop_trace"
  mkdir -p "$OUT1/csv" "$WB/no_comparator_rows"
  # (a) main campaign
  REFD_CUR="$REFD_MAIN"; RES_CUR="$XA/$RF/package_results_scratch"
  if [ -f "$DONE/A_P.ok" ]; then
    stage "A_T_$R" "main_trace_$R.log" -m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$A" --cells "$CELLS_A_REL" --rows-cells "$CELLS_A_REL" --out "$OUT2" --workers "$NT2" \
      && stage "A_TV_$R" "main_trace_tags_$R.log" -m HighOrderIntegration.benchmark.arm_guard trace --trace "$OUT2" --arms "$A" --rules "$R"
    ok=1
    for gm in $GROUP_M; do
      G="${gm%%:*}"; Mm="${gm##*:}"; x=(); [ "$Mm" = 256 ] && x=(--allow-resolution-check-256)
      stage "A_F_${R}_${G}_M${Mm}" "main_fullT_${R}_${G}_M${Mm}.log" -m HighOrderIntegration.ml.$RUN.evaluate ladder "$OUT1/csv/rows_${G}_M${Mm}.csv" --M "$Mm" --group "$G" "${x[@]}" \
            --arms "$A" --workers "$NT2" --price-dir "$PRA" --no-ref-cap rhem3 --cells "$CELLS_A_REL" || { ok=0; continue; }
      stage "A_S_${R}_${G}_M${Mm}" "main_summarize_${R}_${G}_M${Mm}.log" -m HighOrderIntegration.ml.$RUN.evaluate summarize "$OUT1/csv/rows_${G}_M${Mm}.csv" --csv-prefix "$OUT1/csv/summary_${G}_M${Mm}" || ok=0
      stage "A_C_${R}_${G}_M${Mm}" "main_compare_${R}_${G}_M${Mm}.log" -m HighOrderIntegration.ml.$RUN.evaluate compare "$OUT1/csv/rows_${G}_M${Mm}.csv" --group "$G" --M "$Mm" "${x[@]}" \
            --comparators "${CMPDIR[$G]}" --csv-prefix "$OUT1/csv/compare_${G}_M${Mm}" || ok=0
    done
    if [ "$ok" = 1 ] && stage "A_V_$R" "main_verify_cost_$R.log" -m HighOrderIntegration.benchmark.recost_rows --dst "$OUT1" --verify-only \
         && stage "A_VA_$R" "main_verify_tags_$R.log" -m HighOrderIntegration.benchmark.arm_guard rows --rows "$OUT1/csv" --arms "$A" --convention "$REQ_CONV" --rules "$R"; then
      stage "A_B_$R" "main_cost_breakdown_$R.log" -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$OUT1/csv" --out "$OUT4"
      if [ ! -f "$DONE/A_PL_$R.ok" ]; then
        for d in "$ALLA" $(for k in "${KEYS[@]}"; do for t in png csv json; do echo "$TESTING/$t/$C_A/$(afolder "$k")/$RF"; done; done); do
          [ -e "$d" ] && { mv "$d" "$d.incomplete_$JID" && echo "plots: unfinished $d moved aside"; }
        done
      fi
      stage "A_PL_$R" "main_arm_plots_$R.log" -m HighOrderIntegration.benchmark.arm_plots --tables "$OUT1/csv" --root "$TESTING" --job-id "$JID" --run-date "$RUN_DATE" \
            --run-time "$RUN_TIME" --scheme-rules "$R" --campaign "$MODEL" --sub-campaign "$SUB_A" --arms "$KEYS_A" --workers 8 \
        && mkdir -p "$ALLA" && cp -f "$OUT4" "${OUT4%.csv}.md" "$ALLA/" 2>/dev/null
    else echo "[$R] main campaign: a full-T / compare / verify stage failed: breakdown and plots skipped"; echo "A_$R" >> "$FAILF"; fi
  fi
  # (b) unseen equations
  REFD_CUR="$REFB"; RES_CUR="$WB/package_results_scratch"
  if [ -f "$DONE/B_P.ok" ]; then
    stage "B_T_$R" "unseen_trace_$R.log" "${GEN[@]}" trace-cells --arms "$A" --cells "$CELLS_B_REL" --rows-cells "$CELLS_B_REL" --out "$TRB" --workers "$NT2" \
      && stage "B_TV_$R" "unseen_trace_tags_$R.log" "${GEN[@]}" check-trace "$TRB" "$A" "$R"
    for l in "${CASE_LINES[@]}"; do
      set -- $l; CASE="$1"; LO="$2"; HI="$3"; CW="$WB/$CASE"; mkdir -p "$CW/csv"; ok=1
      for gm in "$LO:256" "$HI:1024"; do
        g="${gm%%:*}"; m="${gm##*:}"; rows="$CW/csv/rows_${g}_M${m}.csv"; x=(); [ "$m" = 256 ] && x=(--allow-resolution-check-256)
        stage "B_F_${R}_${g}_M${m}" "unseen_fullT_${R}_${g}_M${m}.log" "${GEN[@]}" evaluate ladder "$rows" --M "$m" --group "$g" --arms "$A" --workers "$NT2" \
              --cells "$CELLS_B_REL" --price-dir "$PRB" "${x[@]}" || { ok=0; continue; }
        stage "B_C_${R}_${g}_M${m}" "unseen_compare_${R}_${g}_M${m}.log" "${GEN[@]}" evaluate compare "$rows" --group "$g" --M "$m" "${x[@]}" --comparators "$WB/no_comparator_rows" \
              --csv-prefix "$CW/csv/compare_${g}_M${m}" || ok=0
      done
      [ "$ok" = 1 ] || { echo "[$R] equation $CASE: a full-T / compare stage failed: verify / plots skipped"; echo "B_${R}_$CASE" >> "$FAILF"; continue; }
      BK="$TESTING/csv/$C_B/$CASE/all_arms_side_by_side/$RF"; mkdir -p "$BK"
      stage "B_V_${R}_$CASE" "unseen_verify_${R}_$CASE.log" -m HighOrderIntegration.benchmark.recost_rows --dst "$CW" --verify-only || continue
      stage "B_VA_${R}_$CASE" "unseen_verify_arms_${R}_$CASE.log" "${GEN[@]}" check-rows "$CW/csv" "$A" "$REQ_CONV" "$R" || continue
      stage "B_B_${R}_$CASE" "unseen_breakdown_${R}_$CASE.log" -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$CW/csv" --out "$BK/cost_breakdown_by_convention.csv"
      stage "B_PL_${R}_$CASE" "unseen_plots_${R}_$CASE.log" "${GEN[@]}" plots --tables "$CW/csv" --case "$CASE" --root "$TESTING" --job-id "$JID" \
            --run-date "$RUN_DATE" --run-time "$RUN_TIME" --arms "$A"
    done
  fi
}
for R in $TAGS; do run_tag "$R" > "$LOGD/half_$R.log" 2>&1 & done
wait
for R in $TAGS; do echo "================ half $R:"; grep -E '^---------------- stage|  stage .* (OK|FAILED)' "$LOGD/half_$R.log" | tail -60; done
# ------------------------------------------------------------------ summary (PNG counts)
PNGL=""
for R in $TAGS; do RF="$(runf "$R")"
  for k in "${KEYS[@]}"; do
    P="$TESTING/png/$C_A/$(afolder "$k")/$RF"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
    PNGL="$PNGL
  [$R] main  $(afolder "$k"): $n PNG  $P"; [ "$n" -gt 0 ] || echo "zeroPNG:$R/main/$(afolder "$k")" >> "$FAILF"
  done
  for l in "${CASE_LINES[@]}"; do set -- $l
    for k in "${KEYS[@]}"; do
      P="$TESTING/png/$C_B/$1/$(afolder "$k")/$RF"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
      PNGL="$PNGL
  [$R] $1  $(afolder "$k"): $n PNG  $P"; [ "$n" -gt 0 ] || echo "zeroPNG:$R/$1/$(afolder "$k")" >> "$FAILF"
    done
  done
done
FAILED="$(sort -u "$FAILF" | paste -sd' ' -)"
{
echo "=================================================================="
echo "SUMMARY job $JID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')   rule sets $G7R + $G8R (investigation also $G6R), cost $REQ_CONV, stamp $STAMP"
echo "  stage markers: $(ls "$DONE" 2>/dev/null | sed 's/\.ok$//' | paste -sd' ' -)"
for R in $TAGS; do echo "  [$R] main row lines: $(cat "$XA/$(runf "$R")/full_T_runs_raw/csv"/rows_*.csv 2>/dev/null | grep -vc '^label,')   ($N_A cells x ${#KEYS[@]} arms = $((N_A * ${#KEYS[@]})) expected)"; done
echo "OUTPUTS:"
for d in "$IDF" "$LOGD" "$REFB" "$PRB" "$PRA" "$JC" "$TABC"; do echo "  $d"; done
for R in $TAGS; do RF="$(runf "$R")"; for d in "$XA/$RF" "$TESTING/csv/$C_A/all_arms_side_by_side/$RF" "$XB/$RF" "$TESTING/csv/$C_B/all_cases_side_by_side/$RF"; do echo "  $d"; done
  for l in "${CASE_LINES[@]}"; do set -- $l; echo "  $TESTING/csv/$C_B/$1/all_arms_side_by_side/$RF"; done; done
echo "per-arm plot folders (png; csv / json beside them under csv/ and json/):$PNGL"
echo "NOT RUN: the stop-rule replay. The investigation writes tables only (no plots)."
[ -z "$FAILED" ] && echo "ALL STAGES OK" || echo "FAILED: $FAILED"
echo "code folder (never touch while running): $BUNDLE"
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
[ -z "$FAILED" ] && exit 0
exit 1
