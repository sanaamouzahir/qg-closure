#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_gen
#$ -q ib.q
#$ -pe smp 48
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_generalisation_high_q.sh -- ONE mseas SGE job (Sanaa, 23 Oct 2026): the NN2 pass net on five NEVER-SEEN local
# equations at high q (benchmark/generalisation.py: Fisher-KPP, Zeldovich combustion, Buckley-Leverett, traffic flow with a variable
# road speed, cubic-flux transport; F5 parked), the 9 arms of the main job (benchmark/arm_tree.py ARMS, base included) under the
# six global scheme rules (tag REQ_RULES), full-T on all 70 cells + the per-pass stop trace (shadow u*) on all 70 cells, cost
# convention nofeat_nobk_arith_v1, the full metric set, the per-arm plots vs base (no comparator rows exist for these equations).
# NO retraining: the nets are the production n2_v3 / n2_v3_loop1 of the main bundle, read only.
#
# BUNDLE: this zip unpacks into its OWN folder inside the main bundle root D (D/HOI_nn2_generalisation_20261023/), so the main job's
# manifest guard (every .py under D/HighOrderIntegration listed) never sees these files. Outputs go to the main tree
# D/data/comparators/testing (R of the output-tree spec); nets are read from D/models; nothing is written outside R.
# Submit from this bundle folder (bash or csh, the same line):     qsub scripts/submit_nn2_generalisation_high_q.sh
# Print the plan + every output folder + run every guard (nothing runs):   bash scripts/submit_nn2_generalisation_high_q.sh --dry-run
# Resume after a kill / time-out: the SAME qsub line (finished stages are skipped, evaluate skips rows already written).
# Queue ib.q, -pe smp 48, qg-env venv; never ibamd.q, never h_vmem. SGE log: nn2_gen.o<JOB_ID> in this bundle folder.
#
# GUARDS (job and dry run; any failure = exit 2 before anything runs):
#   - per-file manifest scripts/nn2_generalisation_manifest.sha256 (written at packaging by scripts/make_nn2_generalisation_manifest.sh):
#     every listed file matches; every package .py on disk is listed; no CRLF in any listed text file.
#   - group.COST_CONVENTION == nofeat_nobk_arith_v1 and rhem3.RULES_DEFAULT == REQ_RULES (read from the code, job python).
#   - arms: benchmark/arm_tree.py --specs (no placeholder), exactly EXPECT_N_ARMS keys incl. 'base', keys ^[A-Za-z0-9_]+$, unique;
#     benchmark/arm_guard.py arms (every option read by the package, every arm constructed, rules + picard_rate = stop cap).
#   - nets: D/models/n2_v3, n2_v3_loop1 present; their sha256 go into the resume identity.
#   - the cells file holds 70 cells and every one resolves (evaluate check-cells through generalisation.install).
#   - environment: the main bundle's scripts/env.sh exports (back-ends banded, 1 thread) are read in a subshell and must equal the
#     values this script sets (this bundle does not source env.sh: it would cd to the main bundle and import ITS package).
#   - spooled job script == bundle copy (job only); RESUME IDENTITY json/<campaign>/job_identity_<run>.txt (manifest sha, arms,
#     cells, nets, conventions): first job writes it, a later job must match byte for byte.
# STAGES (in this order; DONE-EARLIER when its marker exists):
#   R  references   generalisation refs: every setting's Radau reference (refcache.build, the production path) -> <W>/reference_solutions
#   P  prices       evaluate prices (stage 0, ALONE, sequential, single thread): the 10 (family, M) tables + the nets' keys -> <W>/price_tables
#   T  trace        fullT trace-cells, 70 cells x 9 arms -> R/csv/<campaign>/all_cases_side_by_side/<run>/per_pass_stop_trace; arm_guard trace
#   F  full-T       per case, per (group, M): evaluate ladder --cells (rows + ledger sidecars) -> <W>/<case>/csv/rows_<g>_M<M>.csv
#   C  compare      evaluate compare against an EMPTY comparator folder: cells / order / largest-stable-step tables of the arms
#   V  verify       recost_rows --verify-only + arm_guard rows (every row on the convention AND the rules, every arm present)
#   B  breakdown    cost_convention_breakdown per case -> R/csv/<campaign>/<case>/all_arms_side_by_side/<run>/cost_breakdown_by_convention.csv
#   PL plots        generalisation plots per case -> R/<type>/<campaign>/<case>/<arm folder>/<run>/...; 0 PNG in an arm folder = FAILED
#   <W> = R/NN2_generalisation_high_q_test_cases_raw_work/<run> (raw rows, ledgers, references, prices); <run> = run_<date>_rules_<tag>
# The log ends with OUTPUTS: every folder written + the PNG count per (case, arm) folder.
# Exit: 0 every stage OK; 1 a stage FAILED; 2 a guard refused. Dry run: 0 READY, 3 NOT READY (e.g. an arm still a placeholder), 2 guard.
CAMPAIGN=NN2_generalisation_high_q_test_cases
REQ_CONV=nofeat_nobk_arith_v1
REQ_RULES=g6_20261023
RUN_DATE=2026-10-23                            # fixed: a resume on another day writes the same folders
RUNF="run_${RUN_DATE}_rules_${REQ_RULES}"
EXPECT_N_ARMS=9
MANIFEST_REL=scripts/nn2_generalisation_manifest.sha256
CELLS_REL=HighOrderIntegration/benchmark/generalisation_cells_20261023.json; N_CELLS=70
NETS="n2_v3 n2_v3_loop1"
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,52p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (only --dry-run)" >&2; exit 2 ;;
  esac
done
if [ "$DRY_RUN" = 1 ]; then
  BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"; JID=JOBID
else
  [ -n "${JOB_ID:-}" ] || { echo "ERROR: this is a job script. Submit it from the bundle folder:  qsub scripts/submit_nn2_generalisation_high_q.sh   (or --dry-run)" >&2; exit 2; }
  BUNDLE="${SGE_O_WORKDIR:-$PWD}"; JID="$JOB_ID"
fi
D="$(cd "$BUNDLE/.." && pwd)"                  # the main bundle root (nets, env.sh, the output tree)
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
NS="${NSLOTS:-48}"
MANIFEST="$BUNDLE/$MANIFEST_REL"; CELLS="$BUNDLE/$CELLS_REL"
TESTING="$D/data/comparators/testing"          # R of the output-tree spec (the main tree)
W="$TESTING/${CAMPAIGN}_raw_work/$RUNF"
REFD="$W/reference_solutions"; PRICES="$W/price_tables"; NOCMP="$W/no_comparator_rows"; DONE="$W/stage_done"
TR="$TESTING/csv/$CAMPAIGN/all_cases_side_by_side/$RUNF/per_pass_stop_trace"
LOGD="$TESTING/log/$CAMPAIGN/job_$JID"
IDF="$TESTING/json/$CAMPAIGN/job_identity_${RUNF}.txt"

die() { echo "ERROR: $*" >&2; exit 2; }
# ------------------------------------------------------------------ guards (hard: exit 2)
miss=""
for f in "$CELLS" "$MANIFEST" "$BUNDLE/DEPLOYED_COMMIT.txt" "$BUNDLE/HighOrderIntegration/benchmark/generalisation.py" \
         "$BUNDLE/HighOrderIntegration/equations/reaction_transport.py" "$BUNDLE/HighOrderIntegration/ml/validation/fullT.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/arm_tree.py" "$BUNDLE/HighOrderIntegration/benchmark/arm_plots.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/arm_guard.py" "$D/scripts/env.sh"; do
  [ -f "$f" ] || miss="$miss $f"
done
for n in $NETS; do for x in manifest.json weights.pt; do [ -f "$D/models/$n/$x" ] || miss="$miss $D/models/$n/$x"; done; done
[ -d "$TESTING" ] || miss="$miss $TESTING/"
[ -z "$miss" ] || die "missing:$miss"
case "$BUNDLE" in "$D/HighOrderIntegration"|"$D") die "this bundle must sit in its own folder inside the main bundle root (found $BUNDLE)";; esac
CR=$'\r'
[ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
grep -qU "$CR" "$0" && die "CRLF line endings in $0"
grep -qU "$CR" "$MANIFEST" && die "CRLF line endings in $MANIFEST"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$MANIFEST")"
crlf=""
while IFS= read -r f; do [ -f "$BUNDLE/$f" ] && grep -qU "$CR" "$BUNDLE/$f" && crlf="$crlf $f"; done <<< "$LISTED"
[ -z "$crlf" ] || die "CRLF line endings in:$crlf"
mbad="$(cd "$BUNDLE" && sha256sum -c "$MANIFEST" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "bundle files do not match $MANIFEST_REL (stale or mixed deploy; nothing runs):
$mbad"
extra="$(cd "$BUNDLE" && comm -23 <(find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort) \
                                  <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -40)"
[ -z "$extra" ] || die "package .py files NOT in $MANIFEST_REL (stale extra modules):
$extra"
for f in scripts/submit_nn2_generalisation_high_q.sh scripts/make_nn2_generalisation_manifest.sh "$CELLS_REL" DEPLOYED_COMMIT.txt \
         HighOrderIntegration/benchmark/generalisation.py HighOrderIntegration/equations/reaction_transport.py \
         HighOrderIntegration/integrators/sanaa/rhem3.py HighOrderIntegration/benchmark/arm_tree.py; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
if [ "$DRY_RUN" != 1 ]; then cmp -s "$0" "$BUNDLE/scripts/submit_nn2_generalisation_high_q.sh" || die "the spooled job script differs from the bundle copy (edited after packaging?)"; fi
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
NC="$(grep -c '"label"' "$CELLS")"
[ "$NC" = "$N_CELLS" ] || die "$CELLS_REL holds $NC cells, expected $N_CELLS"
NETSHA="$(for n in $NETS; do sha256sum "$D/models/$n/manifest.json" "$D/models/$n/weights.pt"; done | awk '{print $1}' | paste -sd, -)"

# the environment of the main bundle's env.sh, set here (this bundle's own package must be the one imported)
ENVCHK="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "$HOI_BACKEND $HOI_EXPECT_BACKEND $HOI_DATA_BACKEND $OMP_NUM_THREADS $MKL_NUM_THREADS $OPENBLAS_NUM_THREADS" ) 2>/dev/null | tail -1)"
[ "$ENVCHK" = "banded banded banded 1 1 1" ] || die "the main bundle's scripts/env.sh now sets '$ENVCHK' (expected 'banded banded banded 1 1 1'): update this script first"
py_env() {   # the stage environment (subshell)
  unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_PRICE_FAMILY_KEY
  if [ "$DRY_RUN" != 1 ]; then [ -f "$VENV/bin/activate" ] || exit 2; source "$VENV/bin/activate"; fi
  cd "$BUNDLE" || exit 2
  export HOI_BUNDLE="$BUNDLE" HOI_ROOT="$BUNDLE" HOI_RESULTS="$W" HOI_REF_DIR="$REFD" HOI_MODELS="$D/models"
  export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_DATA_BACKEND=banded HOI_REF_NOBUILD=1
  export HOI_GIT_HASH="$(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"; export HOI_EXPECT_GIT="$HOI_GIT_HASH"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
  if [ "$DRY_RUN" = 1 ] && ! "$PY" -c 'import sys' >/dev/null 2>&1; then
    PY=""; for c in "$VENV/bin/python3" python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
}
pyq() { ( py_env; "$PY" "$@" ) 2>/dev/null | tr -d '\r'; }
GEN=(-m HighOrderIntegration.benchmark.generalisation)
IG="$( (py_env; export HOI_PY_TARGET=3.11; "$PY" -m HighOrderIntegration.benchmark.import_gate $([ "$DRY_RUN" = 1 ] && echo --torch-optional) \
       && "$PY" -c 'import importlib, sys
for m in sys.argv[1:]: importlib.import_module(m)
print("stage modules import OK")' HighOrderIntegration.benchmark.generalisation HighOrderIntegration.ml.validation.fullT \
         HighOrderIntegration.benchmark.recost_rows HighOrderIntegration.benchmark.cost_convention_breakdown \
         HighOrderIntegration.benchmark.arm_tree HighOrderIntegration.benchmark.arm_plots HighOrderIntegration.benchmark.arm_guard; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$IG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "import gate FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | grep -iv '^warning' | tail -12)"
COST_TAG="$(pyq -c 'from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)' | tail -1)"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required '$REQ_CONV'"
RULES_TAG="$(pyq -c 'from HighOrderIntegration.integrators.sanaa import rhem3 as R; print(R.RULES_DEFAULT)' | tail -1)"
[ "$RULES_TAG" = "$REQ_RULES" ] || die "rhem3.RULES_DEFAULT read as '${RULES_TAG:-<import failed>}', required '$REQ_RULES'"

# cases: 'folder low_group high_group family' lines
CASES_TXT="$(pyq "${GEN[@]}" cases)"
mapfile -t CASE_LINES < <(printf '%s\n' "$CASES_TXT" | grep -E '^[a-z0-9_]+ G[A-Za-z0-9]+ G[A-Za-z0-9]+hiM F[0-9]+$')
[ "${#CASE_LINES[@]}" = 5 ] || die "generalisation cases gave ${#CASE_LINES[@]} cases (expected 5): $CASES_TXT"
HI_GROUPS="$(printf '%s\n' "${CASE_LINES[@]}" | awk '{print $3}' | paste -sd, -)"

# arms
NOTREADY=""
ARMS_RUN="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_tree --specs; echo "rc=$?") 2>&1 | tr -d '\r')"
src="$(printf '%s\n' "$ARMS_RUN" | sed -n 's/^rc=//p' | tail -1)"
ph="$(printf '%s\n' "$ARMS_RUN" | grep 'NOT READY' | head -1)"
ARMS_RUN="$(printf '%s\n' "$ARMS_RUN" | grep -v '^rc=' | grep -v 'NOT READY' | grep '=' | tail -1)"
case "$src" in 0) ;; 3) NOTREADY="$NOTREADY
    - $ph" ;; *) die "arm_tree --specs failed (rc ${src:-?}): $ARMS_RUN" ;; esac
IFS=';' read -r -a AL <<< "$ARMS_RUN"
KEYS=(); badk=""
for e in "${AL[@]}"; do k="${e%%=*}"; KEYS+=("$k"); [[ "$k" =~ ^[A-Za-z0-9_]+$ ]] || badk="$badk '$k'"; done
[ -z "$badk" ] || die "arm key(s)$badk: only [A-Za-z0-9_]"
dupk="$(printf '%s\n' "${KEYS[@]}" | sort | uniq -d | tr '\n' ' ')"
[ -z "$dupk" ] || die "duplicate arm key(s): $dupk"
KEYS_CSV="$(printf '%s\n' "${KEYS[@]}" | paste -sd, -)"
if [ -z "$NOTREADY" ]; then
  [ "${#KEYS[@]}" = "$EXPECT_N_ARMS" ] || die "the arm table gives ${#KEYS[@]} arms [$KEYS_CSV], this job expects $EXPECT_N_ARMS (the main job's set)"
  printf '%s\n' "${KEYS[@]}" | grep -qx base || die "no 'base' arm in [$KEYS_CSV]"
  AG="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard arms --arms "$ARMS_RUN" --rules "$REQ_RULES"; echo "rc=$?") 2>&1 | tr -d '\r')"
  [ "$(printf '%s\n' "$AG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "arm guard refused:
$(printf '%s\n' "$AG" | grep -v '^rc=' | tail -20)"
  FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS_RUN")"
  [ "$(printf '%s\n' "$FOLDERS" | grep -c ' -> ')" = "${#KEYS[@]}" ] || die "arm_tree --check did not give one folder per arm: $FOLDERS"
fi
[ "$DRY_RUN" = 1 ] || [ -z "$NOTREADY" ] || die "NOT READY:$NOTREADY"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }
CC="$( (py_env; "$PY" "${GEN[@]}" evaluate check-cells --cells "$CELLS_REL" --groups "$HI_GROUPS" --M 1024 --allow-resolution-check-256; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$CC" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "the cells do not resolve: $(printf '%s\n' "$CC" | tail -3)"

IDENT="manifest_sha256 $MSHA
cost_convention $COST_TAG
scheme_rules $RULES_TAG
run_folder $RUNF
cells $(sha256sum "$CELLS" | cut -c1-64) $CELLS_REL
nets $NETSHA
arms $ARMS_RUN"
if [ -f "$IDF" ]; then
  [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs from this bundle / arm set / nets (diff it); a changed run needs a new RUN_DATE"
  RESUME=1
else
  [ ! -d "$W" ] || [ -z "$(ls -A "$W" 2>/dev/null)" ] || die "$W holds files but $IDF is missing: unknown provenance, nothing is mixed (move it aside)"
  RESUME=0
fi

# ------------------------------------------------------------------ the commands
CMDR=(python "${GEN[@]}" refs --workers "$NS")
CMDP=(python "${GEN[@]}" evaluate prices --groups "$HI_GROUPS" --M 1024 --price-dir "$PRICES" --arms "$ARMS_RUN" --allow-resolution-check-256)
CMDT=(python -m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$ARMS_RUN" --cells "$CELLS_REL" --out "$TR" --workers "$NS")
CMDTV=(python -m HighOrderIntegration.benchmark.arm_guard trace --trace "$TR" --arms "$ARMS_RUN" --rules "$REQ_RULES")
echo "=================================================================="
echo "nn2_gen  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')   (main bundle root $D)"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF; env.sh exports match"
echo "             cost convention $COST_TAG OK; scheme rules $RULES_TAG OK; $NC cells resolve; nets $NETS (read only from $D/models)"
echo "  arms     : ${#KEYS[@]} (benchmark/arm_tree.py)"
for e in "${AL[@]}"; do k="${e%%=*}"; printf '             %-24s -> %-42s %s\n' "$k" "$(afolder "$k")" "${e#*=}"; done
echo "  cases    :"; for l in "${CASE_LINES[@]}"; do set -- $l; printf '             %-46s groups %s (M 256), %s (M 1024), family %s\n' "$1" "$2" "$3" "$4"; done
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches; finished stages / rows are kept" || echo "no (first job of this run; $IDF is written)")"
echo "  stage R  : references -> $REFD"
echo "  stage P  : prices (alone, sequential) -> $PRICES"
echo "  stage T  : trace, $NC cells x ${#KEYS[@]} arms -> $TR"
echo "  stage F/C: full-T + compare tables -> $W/<case>/csv"
echo "  stage V/B: verify rows; cost breakdown -> $TESTING/csv/$CAMPAIGN/<case>/all_arms_side_by_side/$RUNF/"
echo "  stage PL : per-arm plots -> $TESTING/{png,csv,json}/$CAMPAIGN/<case>/<arm folder>/$RUNF/"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$W" "$REFD" "$PRICES" "$TR"; do echo "  $d"; done
  if [ -z "$NOTREADY" ]; then
    for l in "${CASE_LINES[@]}"; do set -- $l
      ( py_env; "$PY" -m HighOrderIntegration.benchmark.arm_tree --plan --root "$TESTING" --campaign "$CAMPAIGN/$1" --job-id "$JID" \
          --run-date "$RUN_DATE" --rules "$REQ_RULES" --arms "$KEYS_CSV" ) 2>&1 | tr -d '\r' | sed 's/^/  /'
    done
  fi
  echo "input-completeness audit (equation x net channel; every row must be MATCH):"
  AUD="$( (py_env; "$PY" "${GEN[@]}" input-audit) 2>&1 | tr -d '\r')"
  nfl="$(printf '%s\n' "$AUD" | grep -c '| FLAG')"
  echo "  $(printf '%s\n' "$AUD" | grep -c '| MATCH |') MATCH, $nfl FLAG rows"
  [ "$nfl" = 0 ] || NOTREADY="$NOTREADY
    - the input audit has FLAG rows"
  echo "job-side commands (python = the qg-env python3; env: OMP/MKL/OPENBLAS=1 HOI_REF_DIR=$REFD HOI_MODELS=$D/models):"
  for c in R P T TV; do eval "printf '  [%s] ' $c; printf '%q ' \"\${CMD$c[@]}\"; echo"; done
  echo "  [F/C/V/B/PL] per case, per (group, M): generalisation evaluate ladder / compare, recost_rows --verify-only, arm_guard rows,"
  echo "               cost_convention_breakdown, generalisation plots"
  echo "submit (from $BUNDLE):  qsub scripts/submit_nn2_generalisation_high_q.sh"
  if [ -z "$NOTREADY" ]; then echo "READY (dry run: guards passed; nothing run, nothing submitted)"; exit 0; fi
  echo "NOT READY (the job refuses with exit 2):$NOTREADY"
  echo "(dry run: nothing run, nothing submitted)"; exit 3
fi

# ------------------------------------------------------------------ job side
mkdir -p "$LOGD" "$W" "$DONE" "$NOCMP" "$(dirname "$IDF")" || die "cannot create the output folders under $TESTING"
[ -f "$IDF" ] || printf '%s\n' "$IDENT" > "$IDF"
cp -p "$0" "$LOGD/job_script.sh" 2>/dev/null; printf '%s\n' "$IDENT" > "$LOGD/identity.txt"
FAILED=""
stage() {   # stage <name> <log> <cmd...>: skipped when its marker exists; else run, log, marker on rc 0
  local name="$1" log="$2"; shift 2
  if [ -f "$DONE/$name.ok" ]; then echo "---------------- stage $name: DONE-EARLIER ($DONE/$name.ok)"; return 0; fi
  echo "---------------- stage $name: $(date -u '+%H:%M:%SZ') $*"
  ( py_env; "$@" ) > "$LOGD/$log" 2>&1; local rc=$?
  tail -5 "$LOGD/$log" | sed 's/^/    /'
  if [ "$rc" = 0 ]; then touch "$DONE/$name.ok"; echo "  stage $name OK"; else echo "  stage $name FAILED (rc $rc; log $LOGD/$log)"; FAILED="$FAILED $name"; fi
  return "$rc"
}
pyrun() { "$PY" "$@"; }
stage R references.log pyrun "${GEN[@]}" refs --workers "$NS" || { echo "references failed: nothing else runs"; exit 1; }
stage P prices.log pyrun "${GEN[@]}" evaluate prices --groups "$HI_GROUPS" --M 1024 --price-dir "$PRICES" --arms "$ARMS_RUN" --allow-resolution-check-256 \
  || { echo "prices failed: nothing else runs"; exit 1; }
if stage T trace.log pyrun -m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$ARMS_RUN" --cells "$CELLS_REL" --out "$TR" --workers "$NS"; then
  stage TV trace_guard.log pyrun -m HighOrderIntegration.benchmark.arm_guard trace --trace "$TR" --arms "$ARMS_RUN" --rules "$REQ_RULES"
fi
for l in "${CASE_LINES[@]}"; do
  set -- $l; CASE="$1"; LO="$2"; HI="$3"; CW="$W/$CASE"; mkdir -p "$CW/csv"
  ok=1
  for gm in "$LO:256" "$HI:1024"; do
    g="${gm%%:*}"; m="${gm##*:}"; rows="$CW/csv/rows_${g}_M${m}.csv"; x=(); [ "$m" = 256 ] && x=(--allow-resolution-check-256)
    stage "F_${g}_M${m}" "fullT_${g}_M${m}.log" pyrun "${GEN[@]}" evaluate ladder "$rows" --M "$m" --group "$g" --arms "$ARMS_RUN" --workers "$NS" \
          --cells "$CELLS_REL" --price-dir "$PRICES" "${x[@]}" || { ok=0; continue; }
    stage "C_${g}_M${m}" "compare_${g}_M${m}.log" pyrun "${GEN[@]}" evaluate compare "$rows" --group "$g" --M "$m" --comparators "$NOCMP" \
          --csv-prefix "$CW/csv/compare_${g}_M${m}" || ok=0
  done
  [ "$ok" = 1 ] || { echo "case $CASE: a full-T / compare stage failed: verify / plots skipped for it"; continue; }
  BK="$TESTING/csv/$CAMPAIGN/$CASE/all_arms_side_by_side/$RUNF"; mkdir -p "$BK"
  stage "V_$CASE" "verify_$CASE.log" pyrun -m HighOrderIntegration.benchmark.recost_rows --dst "$CW" --verify-only || continue
  stage "VA_$CASE" "verify_arms_$CASE.log" pyrun -m HighOrderIntegration.benchmark.arm_guard rows --rows "$CW/csv" --arms "$ARMS_RUN" --convention "$REQ_CONV" --rules "$REQ_RULES" || continue
  stage "B_$CASE" "breakdown_$CASE.log" pyrun -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$CW/csv" --out "$BK/cost_breakdown_by_convention.csv"
  rm -f "$DONE/PL_$CASE.ok"                       # plots are always redrawn from the tables (cheap)
  stage "PL_$CASE" "plots_$CASE.log" pyrun "${GEN[@]}" plots --tables "$CW/csv" --case "$CASE" --root "$TESTING" --job-id "$JID" \
        --run-date "$RUN_DATE" --arms "$ARMS_RUN"
done
echo "OUTPUTS:"
for d in "$IDF" "$LOGD" "$W" "$TR"; do echo "  $d"; done
for l in "${CASE_LINES[@]}"; do
  set -- $l; CASE="$1"; echo "  test case $CASE:"
  for k in "${KEYS[@]}"; do
    f="$(afolder "$k")"; P="$TESTING/png/$CAMPAIGN/$CASE/$f/$RUNF"
    n="$(find "$P" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')"
    printf '    %-44s %5s PNG  %s\n' "$f" "$n" "$P"
    for t in csv json; do echo "      $TESTING/$t/$CAMPAIGN/$CASE/$f/$RUNF"; done
    [ "$n" -gt 0 ] || FAILED="$FAILED zeroPNG:$CASE/$f"
  done
done
if [ -n "$FAILED" ]; then echo "FAILED:$FAILED"; exit 1; fi
echo "ALL STAGES OK"; exit 0
