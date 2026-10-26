#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_g7_rerun
#$ -q ib.q
#$ -pe smp 48
#$ -cwd
#$ -V
#$ -j y
# SUPERSEDED (26 Oct): never deployed; replaced by scripts/submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh. It refuses to run.
echo "ERROR: scripts/submit_nn2_g7_rerun_and_failure_investigation.sh is SUPERSEDED by scripts/submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh" >&2; exit 2
# scripts/submit_nn2_g7_rerun_and_failure_investigation.sh -- ONE mseas SGE job (25 Oct 2026): the CURRENT NN2 nets (n2_v3 offline,
# n2_v3_loop1 in-loop; production sha256 pins of 23 Oct) rerun under scheme rules g7_20261024 (cost convention nofeat_nobk_arith_v1):
#   (a) main campaign   : the 234 full-T cells of test groups 1 and 5 (benchmark/fullT_cells_20261022.json) x the 8 arms of job 1903873,
#                         per-pass stop trace on the SAME 234 cells (--rows-cells: every trace joins a full-T row)
#   (b) unseen equations: Fisher-KPP, Buckley-Leverett, Zeldovich, traffic flow, cubic flux (benchmark/generalisation.py), the 70 cells x
#                         the 8 arms of job 1903872, references / prices / trace / full-T / compare / plots as in that job
#   (c) failure investigation: the 8 cells where a net arm went 'rejected regime' while base did not in job 1903872
#                         (benchmark/rejected_regime_cells_20261025.json), all 8 arms, per-pass stop trace under BOTH g6_20261023 and
#                         g7_20261024 (option rules_v appended to every arm, nothing else changed) + the reduced tables
#                         (benchmark/rejected_regime_investigation.py). Tables only, no plots.
# ARMS (benchmark/arm_tree.py, folder = meaning): base_picard_no_net, offline_net_old_stop, inloop_net_old_stop, offline_net_Dk_stop,
#   inloop_net_Dk_stop, inloop_net_trust_weighted_ck_charge, inloop_net_change_in_correction_charge, inloop_net_Dk_stop_gate_q0p2.
# BUNDLE: own folder inside the main bundle root D (D/HOI_nn2_g7_rerun_and_failure_investigation_20261025/). D/scripts/env.sh is READ in a
#   subshell (back-ends, threads, HOI_RESULTS, HOI_REF_DIR), never sourced. Reads only: D/models/{n2_v3,n2_v3_loop1} (pinned), the reference
#   cache and comparator rows of env.sh, the shared price tables (copied once). Writes: the tree below only.
# Submit from this bundle folder (bash or csh):   qsub -cwd scripts/submit_nn2_g7_rerun_and_failure_investigation.sh
# Resume: the same line again (stage markers kept; ladders skip written rows). Plan + every folder + every guard: bash <this> --dry-run
# Queue ib.q, -pe smp 48 (the 128-slot ibamd nodes: runs beside the 16-slot training job 1903876), qg-env; never ibamd.q, never h_vmem.
# OUTPUT TREE (R = D/data/comparators/testing; MODEL = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only; <run> = run_<date>_<HHMM>_rules_g7_20261024,
#   UTC of the first job of this bundle; the investigation's run folder is run_<date>_<HHMM>_rules_g6_20261023_and_g7_20261024):
#   (a) R/{png,csv,json}/MODEL/full_T_test_groups_1_and_5/<arm folder>/<run>/<kind>/<group>/...
#       R/csv/MODEL/full_T_test_groups_1_and_5/all_arms_side_by_side/<run>/
#       R/csv/MODEL/full_T_test_groups_1_and_5/all_arms_stop_trace_and_raw_runs/<run>/{full_T_runs_raw,per_pass_stop_trace,
#                                                      price_tables_shared_copy,cost_breakdown_by_convention.csv,stage_done}
#   (b) R/{png,csv,json}/MODEL/NN2_generalisation_high_q_test_cases/<equation>/<arm folder>/<run>/...
#       R/csv/MODEL/NN2_generalisation_high_q_test_cases/<equation>/all_arms_side_by_side/<run>/   (cost breakdown)
#       R/csv/MODEL/NN2_generalisation_high_q_test_cases/all_cases_side_by_side/<run>/per_pass_stop_trace/
#       R/csv/MODEL/NN2_generalisation_high_q_test_cases/all_cases_stop_trace_and_raw_runs/<run>/{<equation>/csv, reference_solutions,
#                                                      price_tables, no_comparator_rows, stage_done}
#   (c) R/csv/MODEL/net_arm_rejected_regime_investigation/<inv run>/{per_pass_stop_trace_rules_g6_20261023,
#                                                      per_pass_stop_trace_rules_g7_20261024, tables}
#   R/log/MODEL/g7_rerun_and_failure_investigation/job_<id>/   every stage log; OUTPUTS.txt (path list, PNG count per arm folder)
#   R/json/MODEL/g7_rerun_and_failure_investigation/job_identity_bundle_<manifest sha 16>.txt   resume identity
# STAGE ORDER: B_R references -> C investigation (g6 trace, g7 trace, tables) -> A prices, trace, full-T, verify, breakdown, plots ->
#   B prices, trace, full-T + compare per equation, verify, breakdown, plots. A failing stage skips only what depends on it.
# Exit: 0 every stage OK; 1 a stage FAILED (or an arm folder with 0 PNG); 2 a guard refused. Dry run: 0 READY, 2 guard.
ME=submit_nn2_g7_rerun_and_failure_investigation.sh
BNAME=HOI_nn2_g7_rerun_and_failure_investigation_20261025
HARD_D=/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator
MANIFEST_REL=scripts/nn2_g7_rerun_and_failure_investigation_manifest.sha256
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
REQ_CONV=nofeat_nobk_arith_v1
REQ_RULES=g7_20261024; OLD_RULES=g6_20261023
SUB_A=full_T_test_groups_1_and_5; SUB_B=NN2_generalisation_high_q_test_cases; SUB_C=net_arm_rejected_regime_investigation; SUB_J=g7_rerun_and_failure_investigation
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
    -h|--help) sed -n '9,50p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
NS="${NSLOTS:-48}"
MANIFEST="$BUNDLE/$MANIFEST_REL"
TESTING="$D/data/comparators/testing"
PRICES0="$TESTING/$RUN/prices"
DATA="$D/data/$RUN"
# ------------------------------------------------------------------ guards: this bundle's files
miss=""
for f in "$MANIFEST" "$BUNDLE/DEPLOYED_COMMIT.txt" "$D/scripts/env.sh" "$BUNDLE/$CELLS_A_REL" "$BUNDLE/$CELLS_B_REL" "$BUNDLE/$CELLS_C_REL"; do [ -f "$f" ] || miss="$miss $f"; done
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
for f in "scripts/$ME" "$CELLS_A_REL" "$CELLS_B_REL" "$CELLS_C_REL" DEPLOYED_COMMIT.txt HighOrderIntegration/integrators/sanaa/rhem3.py \
         HighOrderIntegration/benchmark/group.py HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/arm_plots.py \
         HighOrderIntegration/benchmark/arm_guard.py HighOrderIntegration/benchmark/generalisation.py HighOrderIntegration/benchmark/rejected_regime_investigation.py \
         HighOrderIntegration/equations/reaction_transport.py HighOrderIntegration/ml/validation/fullT.py; do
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
# stage environment: REFD_CUR / RES_CUR are set per stage (main campaign: env.sh's cache; unseen equations: this job's own references)
REFD_CUR="$REFD_MAIN"; RES_CUR="$BUNDLE/package_results_scratch"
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
RULES_TAG="$(pyq -c 'from HighOrderIntegration.integrators.sanaa import rhem3 as R; print(R.RULES_DEFAULT, R.RULES_G6)' | tail -1)"
[ "$RULES_TAG" = "$REQ_RULES $OLD_RULES" ] || die "rhem3.RULES_DEFAULT / RULES_G6 read as '${RULES_TAG:-<import failed>}', required '$REQ_RULES $OLD_RULES'"
MODEL="$(pyq -c 'from HighOrderIntegration.benchmark import arm_tree as AT; print(AT.MODEL)' | tail -1)"
[ "$MODEL" = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only ] || die "arm_tree.MODEL read as '$MODEL'"
C_A="$MODEL/$SUB_A"; C_B="$MODEL/$SUB_B"; C_C="$MODEL/$SUB_C"; C_J="$MODEL/$SUB_J"
GEN=(-m HighOrderIntegration.benchmark.generalisation)
INV=(-m HighOrderIntegration.benchmark.rejected_regime_investigation)
# ---- arms: (a) the g6 job's 8 table arms; (b) generalisation.arm_specs (the same 8 keys and specs); (c) those with rules_v appended
KEYS_A="$(pyq -c 'from HighOrderIntegration.benchmark import arm_tree as AT; print(",".join(AT.job_keys()))' | tail -1)"
[ "$KEYS_A" = "$JOB_KEYS_EXPECT" ] || die "arm_tree.job_keys() read as '$KEYS_A', expected '$JOB_KEYS_EXPECT'"
IFS=',' read -r -a KEYS <<< "$KEYS_A"
AS="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard specs --keys "$KEYS_A"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$AS")" = 0 ] || die "arm_guard specs refused: $(printf '%s\n' "$AS" | grep -v '^rc=' | tail -3)"
ARMS_A="$(printf '%s\n' "$AS" | grep -v '^rc=' | tail -1)"
ARMS_B="$(pyq "${GEN[@]}" arms | grep '=' | tail -1)"
[ "$ARMS_B" = "$ARMS_A" ] || die "the unseen-equations arms differ from the main arms:
  main: $ARMS_A
  gen : $ARMS_B"
AG="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard arms --arms "$ARMS_A" --rules "$REQ_RULES"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$AG")" = 0 ] || die "arm guard refused (every arm built through the production path, nets from $D/models):
$(printf '%s\n' "$AG" | grep -v '^rc=' | tail -20)"
GA="$( (py_env; "$PY" "${GEN[@]}" check-arms "$ARMS_B" "$REQ_RULES"; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$GA")" = 0 ] || die "generalisation check-arms refused: $(printf '%s\n' "$GA" | grep -v '^rc=' | tail -5)"
ARMS_C6="$(pyq "${INV[@]}" specs "$OLD_RULES" | tail -1)"; ARMS_C7="$(pyq "${INV[@]}" specs "$REQ_RULES" | tail -1)"
[[ "$ARMS_C6" == *"rules_v=$OLD_RULES"* && "$ARMS_C7" == *"rules_v=$REQ_RULES"* ]] || die "investigation arm strings unreadable: '$ARMS_C6' / '$ARMS_C7'"
for rr in "$ARMS_C6|$OLD_RULES" "$ARMS_C7|$REQ_RULES"; do
  CI="$( (py_env; "$PY" -c 'import sys
from HighOrderIntegration.benchmark import generalisation as G
G.install()
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.equations.burgers import BurgersConduction1D
for k, (sc, o) in E.parse_arms(sys.argv[1]).items():
    s = REGISTRY[sc](BurgersConduction1D(M=32), backend=KrylovRational, **o)
    assert s.rules_v == sys.argv[2], (k, s.rules_v)
print("investigation arms construct on", sys.argv[2])' "${rr%%|*}" "${rr##*|}"; echo "rc=$?") 2>&1 | tr -d '\r')"
  [ "$(gate_rc "$CI")" = 0 ] || die "investigation arms do not construct under ${rr##*|}: $(printf '%s\n' "$CI" | grep -v '^rc=' | tail -3)"
done
FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS_A")"
[ "$(printf '%s\n' "$FOLDERS" | grep -c ' -> ')" = "${#KEYS[@]}" ] || die "arm_tree --check did not give one folder per arm: $FOLDERS"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }
# ---- cells resolve; comparator dirs (main) ; equations (unseen)
CC="$( (py_env; "$PY" -m HighOrderIntegration.ml.$RUN.evaluate check-cells --cells "$CELLS_A_REL" --groups T1hiM,T5hiM --M 512,1024,2048 --allow-resolution-check-256; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$CC")" = 0 ] || die "the main cells do not resolve: $(printf '%s\n' "$CC" | grep -v '^rc=' | tail -3)"
mapfile -t CASE_LINES < <(pyq "${GEN[@]}" cases | grep -E '^[a-z0-9_]+ G[A-Za-z0-9]+ G[A-Za-z0-9]+hiM F[0-9]+$')
[ "${#CASE_LINES[@]}" = 5 ] || die "generalisation cases gave ${#CASE_LINES[@]} cases (expected 5)"
HI_GROUPS="$(printf '%s\n' "${CASE_LINES[@]}" | awk '{print $3}' | paste -sd, -)"
CCB="$( (py_env; "$PY" "${GEN[@]}" evaluate check-cells --cells "$CELLS_B_REL" --groups "$HI_GROUPS" --M 1024 --allow-resolution-check-256; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(gate_rc "$CCB")" = 0 ] || die "the unseen-equation cells do not resolve: $(printf '%s\n' "$CCB" | grep -v '^rc=' | tail -3)"
CCC="$( (py_env; "$PY" -c 'import sys, json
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
# ---- run folder (identity file on resume) and the tree
IDF="$TESTING/json/$C_J/job_identity_bundle_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then RUN_DATE="$(sed -n 's/^run_date //p' "$IDF")"; RUN_TIME="$(sed -n 's/^run_time //p' "$IDF")"
else RUN_DATE="$(date -u +%Y-%m-%d)"; RUN_TIME="$(date -u +%H%M)"; fi
[[ "$RUN_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ && "$RUN_TIME" =~ ^[0-2][0-9][0-5][0-9]$ ]] || die "run date / time '$RUN_DATE' '$RUN_TIME' unreadable ($IDF)"
RUNF="run_${RUN_DATE}_${RUN_TIME}_rules_${REQ_RULES}"; RUNC="run_${RUN_DATE}_${RUN_TIME}_rules_${OLD_RULES}_and_${REQ_RULES}"
JA="$TESTING/csv/$C_A/all_arms_stop_trace_and_raw_runs/$RUNF"; ALLA="$TESTING/csv/$C_A/all_arms_side_by_side/$RUNF"
OUT1="$JA/full_T_runs_raw"; OUT2="$JA/per_pass_stop_trace"; PRA="$JA/price_tables_shared_copy"; OUT4="$JA/cost_breakdown_by_convention.csv"
WB="$TESTING/csv/$C_B/all_cases_stop_trace_and_raw_runs/$RUNF"; REFB="$WB/reference_solutions"; PRB="$WB/price_tables"; NOCMP="$WB/no_comparator_rows"
TRB="$TESTING/csv/$C_B/all_cases_side_by_side/$RUNF/per_pass_stop_trace"
JC="$TESTING/csv/$C_C/$RUNC"; TRC6="$JC/per_pass_stop_trace_rules_$OLD_RULES"; TRC7="$JC/per_pass_stop_trace_rules_$REQ_RULES"; TABC="$JC/tables"
DONE="$TESTING/csv/$C_J/stage_done/$RUNF"; LOGD="$TESTING/log/$C_J/job_$JID"
IDENT="manifest_sha256 $MSHA
run_date $RUN_DATE
run_time $RUN_TIME
cost_convention $COST_TAG
scheme_rules $REQ_RULES (investigation also $OLD_RULES)
nets $NETSHA
cells_main $(sha256sum "$BUNDLE/$CELLS_A_REL" | cut -c1-64)
cells_unseen $(sha256sum "$BUNDLE/$CELLS_B_REL" | cut -c1-64)
cells_investigation $(sha256sum "$BUNDLE/$CELLS_C_REL" | cut -c1-64)
shared_prices $PRICES0
arms $ARMS_A"
if [ -f "$IDF" ]; then
  [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs from this bundle / arms / nets (diff it); for a NEW run move that file aside"
  RESUME=1
else
  for d in "$JA" "$WB" "$JC"; do [ ! -e "$d" ] || die "$d exists but $IDF is missing (outputs of unknown provenance; move it aside)"; done
  RESUME=0
fi
# ------------------------------------------------------------------ the commands
CMD_BR=("${GEN[@]}" refs --workers "$NS")
CMD_C6=("${GEN[@]}" trace-cells --arms "$ARMS_C6" --cells "$CELLS_C_REL" --rows-cells "$CELLS_B_REL" --out "$TRC6" --workers "$NS")
CMD_C7=("${GEN[@]}" trace-cells --arms "$ARMS_C7" --cells "$CELLS_C_REL" --rows-cells "$CELLS_B_REL" --out "$TRC7" --workers "$NS")
CMD_CS=("${INV[@]}" summarize --trace "$OLD_RULES=$TRC6" --trace "$REQ_RULES=$TRC7" --out "$TABC")
CMD_AP=(-m HighOrderIntegration.ml.$RUN.evaluate prices --groups T1hiM,T5hiM --M 512,1024,2048 --allow-resolution-check-256 --price-dir "$PRA" --arms "$ARMS_A")
CMD_AT=(-m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$ARMS_A" --cells "$CELLS_A_REL" --rows-cells "$CELLS_A_REL" --out "$OUT2" --workers "$NS")
CMD_ATV=(-m HighOrderIntegration.benchmark.arm_guard trace --trace "$OUT2" --arms "$ARMS_A" --rules "$REQ_RULES")
CMD_AV=(-m HighOrderIntegration.benchmark.recost_rows --dst "$OUT1" --verify-only)
CMD_AVA=(-m HighOrderIntegration.benchmark.arm_guard rows --rows "$OUT1/csv" --arms "$ARMS_A" --convention "$REQ_CONV" --rules "$REQ_RULES")
CMD_AB=(-m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$OUT1/csv" --out "$OUT4")
CMD_APL=(-m HighOrderIntegration.benchmark.arm_plots --tables "$OUT1/csv" --root "$TESTING" --job-id "$JID" --run-date "$RUN_DATE" --run-time "$RUN_TIME"
         --scheme-rules "$REQ_RULES" --campaign "$MODEL" --sub-campaign "$SUB_A" --arms "$KEYS_A" --workers 8)
CMD_BP=("${GEN[@]}" evaluate prices --groups "$HI_GROUPS" --M 1024 --price-dir "$PRB" --arms "$ARMS_B" --allow-resolution-check-256)
CMD_BT=("${GEN[@]}" trace-cells --arms "$ARMS_B" --cells "$CELLS_B_REL" --rows-cells "$CELLS_B_REL" --out "$TRB" --workers "$NS")
CMD_BTV=("${GEN[@]}" check-trace "$TRB" "$ARMS_B" "$REQ_RULES")
gm_cmds() {   # main campaign: G M -> CMDF CMDS CMDC
  local G="$1" Mm="$2" x=(); [ "$Mm" = 256 ] && x=(--allow-resolution-check-256)
  CMDF=(-m HighOrderIntegration.ml.$RUN.evaluate ladder "$OUT1/csv/rows_${G}_M${Mm}.csv" --M "$Mm" --group "$G" "${x[@]}" --arms "$ARMS_A"
        --workers "$NS" --price-dir "$PRA" --no-ref-cap rhem3 --cells "$CELLS_A_REL")
  CMDS=(-m HighOrderIntegration.ml.$RUN.evaluate summarize "$OUT1/csv/rows_${G}_M${Mm}.csv" --csv-prefix "$OUT1/csv/summary_${G}_M${Mm}")
  CMDC=(-m HighOrderIntegration.ml.$RUN.evaluate compare "$OUT1/csv/rows_${G}_M${Mm}.csv" --group "$G" --M "$Mm" "${x[@]}" --comparators "${CMPDIR[$G]}"
        --csv-prefix "$OUT1/csv/compare_${G}_M${Mm}")
}
echo "=================================================================="
echo "nn2_g7_rerun job $JID  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE   commit $COMMIT   (main bundle root $D)"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF, no models/ here; env.sh values read (not sourced)"
echo "             cost convention $COST_TAG; rules $REQ_RULES (investigation also $OLD_RULES); nets n2_v3, n2_v3_loop1 match the production pins"
echo "             cells: $N_A main, $N_B unseen-equation, $N_C investigation (all resolve; investigation cells are unseen-equation full-T cells)"
echo "  arms     : ${#KEYS[@]} (benchmark/arm_tree.py job_keys; the unseen-equation lane gives the same specs)"
for e in ${ARMS_A//;/ }; do k="${e%%=*}"; printf '             %-20s -> %-40s %s\n' "$k" "$(afolder "$k")" "${e#*=}"; done
echo "  investigation arms: the same 8 with rules_v=$OLD_RULES and with rules_v=$REQ_RULES"
echo "  refs     : main $REFD_MAIN (read only); unseen equations built by stage B_R into $REFB"
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches" || echo "no (first job; $IDF is written)")"
echo "  order    : B_R refs -> C6 / C7 investigation traces, CS tables -> A (prices, trace, 8 ladders + compare, verify, breakdown, plots) -> B (prices, trace, per equation ladders + compare, verify, breakdown, plots)"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$DONE" "$JC" "$TRC6" "$TRC7" "$TABC" "$JA" "$PRA" "$OUT2" "$OUT1" "$OUT4" "$ALLA" "$WB" "$REFB" "$PRB" "$NOCMP" "$TRB"; do echo "  $d"; done
  for l in "${CASE_LINES[@]}"; do set -- $l; echo "  $WB/$1/csv"; echo "  $TESTING/csv/$C_B/$1/all_arms_side_by_side/$RUNF"; done
  echo "main campaign per-arm tree:"
  ( py_env; "$PY" -m HighOrderIntegration.benchmark.arm_tree --plan --root "$TESTING" --campaign "$MODEL" --sub-campaign "$SUB_A" \
      --job-id "$JID" --run-date "$RUN_DATE" --run-time "$RUN_TIME" --rules "$REQ_RULES" --arms "$KEYS_A" ) 2>&1 | tr -d '\r' | grep -v '  log ' | sed 's/^/  /'
  for l in "${CASE_LINES[@]}"; do set -- $l
    echo "unseen equation $1 per-arm folders (plot kinds as job 1903872: generalisation.plots = arm_plots vs-base kinds + order / largest-stable-step canvases):"
    for k in "${KEYS[@]}"; do for t in png csv json; do echo "  $t  $TESTING/$t/$C_B/$1/$(afolder "$k")/$RUNF"; done; done
  done
  echo "job-side commands (python = the qg-env python3, cwd $BUNDLE):"
  for c in BR C6 C7 CS AP AT ATV; do eval "printf '  [%s] python ' $c; printf '%q ' \"\${CMD_$c[@]}\"; echo"; done
  for gm in $GROUP_M; do gm_cmds "${gm%%:*}" "${gm##*:}"; printf '  [AF %s] python ' "$gm"; printf '%q ' "${CMDF[@]}"; echo; done
  for c in AV AVA AB APL BP BT BTV; do eval "printf '  [%s] python ' $c; printf '%q ' \"\${CMD_$c[@]}\"; echo"; done
  echo "  [B per equation] generalisation evaluate ladder / compare (M 256 and 1024), recost_rows --verify-only, check-rows, cost_convention_breakdown, generalisation plots"
  echo "submit (from $BUNDLE; bash or csh):  qsub -cwd scripts/$ME"
  echo "READY (dry run: guards passed; nothing run, nothing submitted)"; exit 0
fi
# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
set +m 2>/dev/null
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job $JID on $(hostname) NSLOTS=${NSLOTS:-unset}"
mkdir -p "$LOGD" "$DONE" "$JA" "$OUT1/csv" "$WB" "$NOCMP" "$JC" "$(dirname "$IDF")" || die "cannot create the output folders under $TESTING"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
[ "$(cat "$IDF")" = "$IDENT" ] || die "internal: $IDF does not hold this job's identity"
cp -p "$0" "$LOGD/job_script.sh" 2>/dev/null; printf '%s\n' "$IDENT" > "$LOGD/identity.txt"
( cd "$BUNDLE" && printf '%s\n' "$LISTED" | while IFS= read -r f; do sha256sum "$f"; done ) > "$LOGD/bundle_sha256.txt" || die "provenance stamp failed"
FAILED=""
stage() {   # stage <name> <log> <python args...>: skipped when its marker exists; else run, marker on rc 0. Env: REFD_CUR / RES_CUR
  local name="$1" log="$2"; shift 2
  if [ -f "$DONE/$name.ok" ]; then echo "---------------- stage $name: DONE-EARLIER"; return 0; fi
  echo "---------------- stage $name: $(date -u '+%Y-%m-%dT%H:%M:%SZ') python $*"
  ( py_env; "$PY" "$@" ) > "$LOGD/$log" 2>&1; local rc=$?
  tail -4 "$LOGD/$log" | sed 's/^/    /'
  if [ "$rc" = 0 ]; then date -u > "$DONE/$name.ok"; echo "  stage $name OK"; else echo "  stage $name FAILED (rc $rc; log $LOGD/$log)"; FAILED="$FAILED $name"; fi
  return "$rc"
}
psha() { ( cd "$1" && find . -type f | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done ); }
# ---- B_R: references of the unseen equations (needed by (b) and (c))
REFD_CUR="$REFB"; RES_CUR="$WB"
mkdir -p "$REFB"
stage B_R unseen_references.log "${CMD_BR[@]}" || echo "  references failed: (b) and (c) are skipped"
# ---- (c) investigation: g6 trace, g7 trace, tables
if [ -f "$DONE/B_R.ok" ]; then
  stage C6 investigation_trace_g6.log "${CMD_C6[@]}"; stage C7 investigation_trace_g7.log "${CMD_C7[@]}"
  if [ -f "$DONE/C6.ok" ] && [ -f "$DONE/C7.ok" ]; then stage CS investigation_tables.log "${CMD_CS[@]}"; fi
fi
# ---- (a) main campaign
REFD_CUR="$REFD_MAIN"; RES_CUR="$JA/package_results_scratch"
if [ ! -f "$DONE/A_copy.ok" ]; then
  [ ! -e "$PRA" ] || mv "$PRA" "$PRA.incomplete_$JID" || die "cannot move an unfinished price copy aside"
  cp -rp "$PRICES0" "$PRA" && psha "$PRICES0" > "$LOGD/shared_prices_sha256.txt" && psha "$PRA" | cmp -s - "$LOGD/shared_prices_sha256.txt" \
    && date -u > "$DONE/A_copy.ok" || { echo "  price copy FAILED"; FAILED="$FAILED A_copy"; }
fi
if [ -f "$DONE/A_copy.ok" ] && stage AP main_prices.log "${CMD_AP[@]}"; then
  psha "$PRICES0" | cmp -s - "$LOGD/shared_prices_sha256.txt" || { echo "ERROR: the SHARED price tables changed during this job: stop"; exit 1; }
  if stage AT main_trace.log "${CMD_AT[@]}"; then stage ATV main_trace_tags.log "${CMD_ATV[@]}"; fi
  ok=1
  for gm in $GROUP_M; do
    G="${gm%%:*}"; Mm="${gm##*:}"; gm_cmds "$G" "$Mm"
    stage "AF_${G}_M${Mm}" "main_fullT_${G}_M${Mm}.log" "${CMDF[@]}" || { ok=0; continue; }
    stage "AS_${G}_M${Mm}" "main_summarize_${G}_M${Mm}.log" "${CMDS[@]}" || ok=0
    stage "AC_${G}_M${Mm}" "main_compare_${G}_M${Mm}.log" "${CMDC[@]}" || ok=0
  done
  if [ "$ok" = 1 ] && stage AV main_verify_cost.log "${CMD_AV[@]}" && stage AVA main_verify_tags.log "${CMD_AVA[@]}"; then
    stage AB main_cost_breakdown.log "${CMD_AB[@]}"
    if [ ! -f "$DONE/APL.ok" ]; then
      for d in "$ALLA" $(for k in "${KEYS[@]}"; do for t in png csv json; do echo "$TESTING/$t/$C_A/$(afolder "$k")/$RUNF"; done; done); do
        [ -e "$d" ] && { mv "$d" "$d.incomplete_$JID" || die "cannot move $d aside"; echo "plots: unfinished $d moved aside"; }
      done
    fi
    if stage APL main_arm_plots.log "${CMD_APL[@]}"; then mkdir -p "$ALLA" && cp -f "$OUT4" "${OUT4%.csv}.md" "$ALLA/" 2>/dev/null; fi
  else echo "main campaign: a full-T / compare / verify stage failed: breakdown and plots skipped"; FAILED="$FAILED main"; fi
fi
# ---- (b) unseen equations
REFD_CUR="$REFB"; RES_CUR="$WB"
if [ -f "$DONE/B_R.ok" ] && stage BP unseen_prices.log "${CMD_BP[@]}"; then
  if stage BT unseen_trace.log "${CMD_BT[@]}"; then stage BTV unseen_trace_tags.log "${CMD_BTV[@]}"; fi
  for l in "${CASE_LINES[@]}"; do
    set -- $l; CASE="$1"; LO="$2"; HI="$3"; CW="$WB/$CASE"; mkdir -p "$CW/csv"; ok=1
    for gm in "$LO:256" "$HI:1024"; do
      g="${gm%%:*}"; m="${gm##*:}"; rows="$CW/csv/rows_${g}_M${m}.csv"; x=(); [ "$m" = 256 ] && x=(--allow-resolution-check-256)
      stage "BF_${g}_M${m}" "unseen_fullT_${g}_M${m}.log" "${GEN[@]}" evaluate ladder "$rows" --M "$m" --group "$g" --arms "$ARMS_B" --workers "$NS" \
            --cells "$CELLS_B_REL" --price-dir "$PRB" "${x[@]}" || { ok=0; continue; }
      stage "BC_${g}_M${m}" "unseen_compare_${g}_M${m}.log" "${GEN[@]}" evaluate compare "$rows" --group "$g" --M "$m" "${x[@]}" --comparators "$NOCMP" \
            --csv-prefix "$CW/csv/compare_${g}_M${m}" || ok=0
    done
    [ "$ok" = 1 ] || { echo "equation $CASE: a full-T / compare stage failed: verify / plots skipped for it"; FAILED="$FAILED unseen_$CASE"; continue; }
    BK="$TESTING/csv/$C_B/$CASE/all_arms_side_by_side/$RUNF"; mkdir -p "$BK"
    stage "BV_$CASE" "unseen_verify_$CASE.log" -m HighOrderIntegration.benchmark.recost_rows --dst "$CW" --verify-only || continue
    stage "BVA_$CASE" "unseen_verify_arms_$CASE.log" "${GEN[@]}" check-rows "$CW/csv" "$ARMS_B" "$REQ_CONV" "$REQ_RULES" || continue
    stage "BB_$CASE" "unseen_breakdown_$CASE.log" -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$CW/csv" --out "$BK/cost_breakdown_by_convention.csv"
    stage "BPL_$CASE" "unseen_plots_$CASE.log" "${GEN[@]}" plots --tables "$CW/csv" --case "$CASE" --root "$TESTING" --job-id "$JID" \
          --run-date "$RUN_DATE" --run-time "$RUN_TIME" --arms "$ARMS_B"
  done
fi
# ------------------------------------------------------------------ summary (PNG counts outside the tee pipeline)
PNGL=""
for k in "${KEYS[@]}"; do
  P="$TESTING/png/$C_A/$(afolder "$k")/$RUNF"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
  PNGL="$PNGL
  main  $(afolder "$k"): $n PNG  $P"; [ "$n" -gt 0 ] || FAILED="$FAILED zeroPNG:main/$(afolder "$k")"
done
for l in "${CASE_LINES[@]}"; do set -- $l
  for k in "${KEYS[@]}"; do
    P="$TESTING/png/$C_B/$1/$(afolder "$k")/$RUNF"; n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
    PNGL="$PNGL
  $1  $(afolder "$k"): $n PNG  $P"; [ "$n" -gt 0 ] || FAILED="$FAILED zeroPNG:$1/$(afolder "$k")"
  done
done
{
echo "=================================================================="
echo "SUMMARY job $JID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')   rules $REQ_RULES (investigation also $OLD_RULES), cost $REQ_CONV, run $RUNF"
echo "  stage markers: $(ls "$DONE" 2>/dev/null | sed 's/\.ok$//' | paste -sd' ' -)"
echo "  main row lines: $(cat "$OUT1"/csv/rows_*.csv 2>/dev/null | grep -vc '^label,')   ($N_A cells x ${#KEYS[@]} arms = $((N_A * ${#KEYS[@]})) expected)"
echo "OUTPUTS:"
for d in "$IDF" "$LOGD" "$JC" "$TRC6" "$TRC7" "$TABC" "$JA" "$PRA" "$OUT2" "$OUT1" "$OUT4" "$ALLA" "$WB" "$REFB" "$PRB" "$TRB"; do echo "  $d"; done
for l in "${CASE_LINES[@]}"; do set -- $l; echo "  $WB/$1/csv"; echo "  $TESTING/csv/$C_B/$1/all_arms_side_by_side/$RUNF"; done
echo "per-arm plot folders (png; csv / json beside them under csv/ and json/):$PNGL"
echo "NOT RUN: the stop-rule replay. The investigation writes tables only (no plots)."
[ -z "$FAILED" ] && echo "ALL STAGES OK" || echo "FAILED:$FAILED"
echo "code folder (never touch while running): $BUNDLE"
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
[ -z "$FAILED" ] && exit 0
exit 1
