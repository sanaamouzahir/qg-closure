#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_g6
#$ -q ib.q
#$ -pe smp 48
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_fullT_v2.sh -- ONE mseas SGE job (Sanaa, 23 Oct 2026): the NN2-only full-T runs under the six global scheme
# rules (scheme-rules tag g6_20261023), 8 arms, + the per-pass stop trace, the stop-rule replay, the cost breakdown and the per-arm
# plots in the type-first output tree. Successor of scripts/submit_nn2only_trace.sh (job 1903709, legacy_1903709 rules).
# Submit from the bundle root (bash or csh, the same line):      qsub scripts/submit_nn2_fullT_v2.sh
# Resume after a kill / time-out: the SAME line again (same bundle, same manifest): finished stages and rows are kept.
# Print the plan + every output folder + run every guard (nothing runs):   bash scripts/submit_nn2_fullT_v2.sh --dry-run
# Queue ib.q, -pe smp 48, qg-env venv; never ibamd.q, never h_vmem. SGE log: nn2_g6.o<JOB_ID> in the bundle root.
#
# ARMS: the 8 arms JOB_KEYS of benchmark/arm_tree.py ARMS (the ONE arm key -> folder / spec table), specs read with
#   `arm_guard specs --keys` (the 9th table arm, N2loop_eps_phi, is not in this job). Every arm runs the rHEM3 default rule set g6_20261023 (no rules_v option given).
# GUARDS (job and dry run; any failure = exit 2 before anything runs; never a warning):
#   - per-file manifest scripts/nn2_fullT_v2_manifest.sha256 (written at PACKAGING time by scripts/make_nn2_fullT_v2_manifest.sh
#     over every .py of the package, this script, the full-T script, the two cells files, scripts/env.sh, DEPLOYED_COMMIT.txt and
#     the two nets models/n2_v3, models/n2_v3_loop1): every listed file matches (sha256sum -c); every package .py on disk IS
#     listed (an unlisted .py = a stale extra module: exit 2).
#   - no CRLF in any listed text file, this script or the manifest.
#   - group.COST_CONVENTION == nofeat_nobk_arith_v1 and rhem3.RULES_DEFAULT == g6_20261023, read from the code in the job's own
#     environment (import failure = exit 2).
#   - arms: no placeholder among JOB_KEYS (NOT READY), keys == JOB_KEYS, every key ^[A-Za-z0-9_]+$,
#     unique; benchmark/arm_guard.py arms: every option name read by the package (an unknown option is ignored silently by the
#     integrator), every arm constructed through the production path, rules_v == g6_20261023, picard_rate = stop cap = 0.98.
#   - the cells files hold 175 (trace) and 234 (full-T) cells.
#   - spooled job script == bundle copy (job only).
#   - RESUME IDENTITY: json/<campaign>/job_identity_<run>.txt (manifest sha, arms, cells, prices, conventions). First job: written.
#     Later job: must match byte for byte, else exit 2. Rows / trace present without an identity file: exit 2.
# STAGES (in this order; OK / PARTIAL / FAILED / SKIPPED / DONE-EARLIER per stage):
#   2  trace     : fullT trace-cells, 175 cells x 8 arms -> <X>/per_pass_stop_trace/; then arm_guard trace (every traced run on
#                  g6_20261023, every arm present).
#   3  replay    : benchmark/replay_stop_rules.py over the trace rows of REPLAY_KEYS (arm_guard trace-subset) -> <X>/stop_rule_replay/
#                  (only on a good trace); NOT_REPLAYED arms have no replay rule: listed as WARN, never a failure.
#   1  full-T    : the full-T script inline (--inline --stage eval --force --cells fullT_cells_20261022.json: 234 cells x 8 arms),
#                  --work-dir <X>/full_T_runs_raw (raw rows, ledger sidecars, base states, compare tables: the input of stage 5),
#                  --log-dir = the job's log folder, --per-arm-plots (no multi-arm canvas). rc 4 (compare ran
#                  on incomplete comparators: the known EXPRB43 / ARK3-NI gaps) = PARTIAL, not a failure.
#   1b verify    : recost_rows --verify-only (cost convention) AND arm_guard rows: every row on nofeat_nobk_arith_v1 AND on
#                  scheme rules g6_20261023, every arm has rows, no foreign arm.
#   4  breakdown : cost_convention_breakdown, bookkeeping split by kind REQUIRED (C_bk_* finite, sum = C_bookkeeping_excluded)
#                  -> <X>/cost_breakdown_by_convention.csv (+ .md).
#   5  plots     : benchmark/arm_plots.py -> the per-arm tree (png / csv / json per arm folder, run folder <run>); then a shell
#                  count: 0 PNG in an arm folder = FAILED. Comparator gaps (a comparator with no point on a canvas) are skipped
#                  there and listed as WARN, never a failure.
#   <X> = data/comparators/testing/csv/<campaign>/all_arms_stop_trace_and_raw_runs/<run>; <run> = run_<date>_rules_g6_20261023
#   (UTC start of the first job of this bundle); <campaign> = Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/full_T_test_groups_1_and_5.
# The log ends with OUTPUTS: every folder written (absolute) + PNG count per arm folder, then WARN (known gaps), then the exit.
# Exit: 0 every stage OK (PARTIAL stage 1 and WARN allowed); 1 a stage FAILED; 2 a guard refused. Dry run: 0 READY, 3 NOT READY, 2 guard.
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
CAMPAIGN=Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/full_T_test_groups_1_and_5    # arm_tree campaign path (type-first tree)
REQ_CONV=nofeat_nobk_arith_v1
REQ_RULES=g6_20261023
# run folder run_<YYYY-MM-DD>_rules_<tag> (committed arm_tree: no HHMM level): UTC date of the FIRST job of this bundle (kept in the identity file: a resubmit
# of the same bundle resumes into the same run folder; a new bundle = a new run folder, never an overwrite)
JOB_KEYS='base,N2,N2loop,N2_Drate,N2loop_Drate,N2loop_trust_charge,N2loop_drate_dc,N2loop_Drate_gate20'   # Sanaa 23 Oct: these 8 arms
# of benchmark/arm_tree.py ARMS (specs from the table); the 9th table arm N2loop_eps_phi is NOT in this job (Sanaa: ship without it)
# the stop-rule replay (benchmark/replay_stop_rules.py) has replay rules for these arms only; the other three are traced (stage 2)
# but not replayed (R2 trust_charge, R3c drate_dc, gate + corrected_rate: no replay rule) -- a WARN, never a failure
REPLAY_KEYS='base,N2,N2loop,N2_Drate,N2loop_Drate'; NOT_REPLAYED='N2loop_trust_charge,N2loop_drate_dc,N2loop_Drate_gate20'
TAG=NN2only_g6_20261023                         # the full-T run tag (job / stage names; the folders come from --work-dir / --log-dir)
MANIFEST_REL=scripts/nn2_fullT_v2_manifest.sha256
TRACE_CELLS_REL=HighOrderIntegration/benchmark/trace_cells_20261023.json; N_TRACE_CELLS=175
RED_CELLS_REL=HighOrderIntegration/benchmark/fullT_cells_20261022.json;  N_FULLT_CELLS=234
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '9,50p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (only --dry-run)" >&2; exit 2 ;;
  esac
done
if [ "$DRY_RUN" = 1 ]; then
  BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"; JID=JOBID
else
  [ -n "${JOB_ID:-}" ] || { echo "ERROR: this is a job script. Submit it from the bundle root:  qsub scripts/submit_nn2_fullT_v2.sh   (or --dry-run)" >&2; exit 2; }
  # bundle root (fix1, job 1903865: SGE_O_WORKDIR was empty and PWD was the spool dir /opt/gridengine/default/spool/<node>):
  # the FIRST candidate that holds scripts/submit_nn2_fullT_v2.sh wins; the choice is printed.
  BUNDLE=""; BSRC=""
  _so="${SGE_STDOUT_PATH:-}"; [ -z "$_so" ] || [ -d "$_so" ] || _so="$(dirname "$_so")"
  for _c in "SGE_O_WORKDIR|${SGE_O_WORKDIR:-}" "PWD|${PWD:-}" "dirname SGE_STDOUT_PATH|$_so" \n            "hard path|/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator"; do
    _p="${_c#*|}"
    if [ -n "$_p" ] && [ -f "$_p/scripts/submit_nn2_fullT_v2.sh" ]; then BUNDLE="$(cd "$_p" && pwd)"; BSRC="${_c%%|*}"; break; fi
  done
  [ -n "$BUNDLE" ] || { echo "ERROR: bundle root not found (no scripts/submit_nn2_fullT_v2.sh under SGE_O_WORKDIR=${SGE_O_WORKDIR:-<unset>} PWD=${PWD:-<unset>} SGE_STDOUT_PATH=${SGE_STDOUT_PATH:-<unset>} /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator)" >&2; exit 2; }
  echo "bundle root: $BUNDLE  (from $BSRC)"; JID="$JOB_ID"
fi
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
NS="${NSLOTS:-48}"
FULLT="$BUNDLE/scripts/submit_${RUN}_fullT.sh"
MANIFEST="$BUNDLE/$MANIFEST_REL"
TCELLS="$BUNDLE/$TRACE_CELLS_REL"; RCELLS="$BUNDLE/$RED_CELLS_REL"
TESTING="$BUNDLE/data/comparators/testing"      # R of the output-tree spec
LOGD="$TESTING/log/$CAMPAIGN/job_$JID"
PRICES="$TESTING/$RUN/prices"                  # the ORIGINAL shared tables, read only (no re-timing)

die() { echo "ERROR: $*" >&2; exit 2; }
# ------------------------------------------------------------------ guards (hard: exit 2, never a warning)
miss=""
for f in "$FULLT" "$TCELLS" "$RCELLS" "$BUNDLE/HighOrderIntegration/ml/validation/fullT.py" \
         "$BUNDLE/HighOrderIntegration/integrators/sanaa/rhem3.py" "$BUNDLE/HighOrderIntegration/benchmark/group.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/replay_stop_rules.py" "$BUNDLE/HighOrderIntegration/benchmark/cost_convention_breakdown.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/recost_rows.py" "$BUNDLE/HighOrderIntegration/benchmark/arm_tree.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/arm_plots.py" "$BUNDLE/HighOrderIntegration/benchmark/arm_guard.py" \
         "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" "$MANIFEST"; do
  [ -f "$f" ] || miss="$miss $f"
done
for n in n2_v3 n2_v3_loop1; do [ -f "$BUNDLE/models/$n/manifest.json" ] || miss="$miss $BUNDLE/models/$n/manifest.json"; done
[ -z "$miss" ] || die "missing:$miss"
CR=$'\r'
[ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
grep -qU "$CR" "$0" && die "CRLF line endings in $0"
grep -qU "$CR" "$MANIFEST" && die "CRLF line endings in $MANIFEST"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$MANIFEST")"
crlf=""
while IFS= read -r f; do
  case "$f" in *.pt|*.npz|*.npy) continue ;; esac
  [ -f "$BUNDLE/$f" ] && grep -qU "$CR" "$BUNDLE/$f" && crlf="$crlf $f"
done <<< "$LISTED"
[ -z "$crlf" ] || die "CRLF line endings in:$crlf"

# per-file manifest: every listed file byte-identical, and every package .py listed (an unlisted .py = a stale extra module)
mbad="$(cd "$BUNDLE" && sha256sum -c "$MANIFEST" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "bundle files do not match $MANIFEST_REL (stale or mixed deploy; nothing runs):
$mbad"
extra="$(cd "$BUNDLE" && LC_ALL=C comm -23 <(find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort) \
                                  <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -40)"
[ -z "$extra" ] || die "package .py files NOT in $MANIFEST_REL (stale extra modules; move them out of HighOrderIntegration/ and retry):
$extra"
for f in scripts/submit_nn2_fullT_v2.sh "scripts/submit_${RUN}_fullT.sh" "$TRACE_CELLS_REL" "$RED_CELLS_REL" scripts/env.sh DEPLOYED_COMMIT.txt \
         HighOrderIntegration/benchmark/group.py HighOrderIntegration/integrators/sanaa/rhem3.py HighOrderIntegration/integrators/registry.py \
         HighOrderIntegration/benchmark/arm_tree.py HighOrderIntegration/benchmark/arm_plots.py HighOrderIntegration/benchmark/arm_guard.py \
         models/n2_v3/manifest.json models/n2_v3/weights.pt models/n2_v3_loop1/manifest.json models/n2_v3_loop1/weights.pt; do
  printf '%s\n' "$LISTED" | grep -qxF "$f" || die "$f is not in $MANIFEST_REL"
done
if [ "$DRY_RUN" != 1 ]; then cmp -s "$0" "$BUNDLE/scripts/submit_nn2_fullT_v2.sh" || die "the spooled job script differs from the bundle copy scripts/submit_nn2_fullT_v2.sh (edited after packaging?)"; fi
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"
NTC="$(grep -c '"label"' "$TCELLS")"; NRC="$(grep -c '"label"' "$RCELLS")"
[ "$NTC" = "$N_TRACE_CELLS" ] || die "$TRACE_CELLS_REL holds $NTC cells, expected $N_TRACE_CELLS"
[ "$NRC" = "$N_FULLT_CELLS" ] || die "$RED_CELLS_REL holds $NRC cells, expected $N_FULLT_CELLS"

py_env() {   # the stage environment (subshell): env.sh (job) or the PATH python (dry run)
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
  if [ "$DRY_RUN" != 1 ]; then export VENV; source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1 || exit 2; fi
  cd "$BUNDLE" || exit 2
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  export HOI_REF_NOBUILD=1 HOI_MODELS="$BUNDLE/models" HOI_DATA="$BUNDLE/data/$RUN"
  PY="${PYTHON:-$VENV/bin/python}"
  if ! command -v "$PY" >/dev/null 2>&1; then   # dry run off-cluster: the first python that really starts (a Windows python3 stub does not)
    PY=""; for c in python3 python; do "$c" -c 'import sys' >/dev/null 2>&1 && { PY="$c"; break; }; done
  fi
}
pyq() { ( py_env; "$PY" "$@" ) 2>/dev/null | tr -d '\r'; }      # stdout only
# import gate: every .py of the bundle compiles under the job python's grammar (target 3.11 also on a newer dry-run python), the
# full-T closure imports, and every module a stage of THIS job runs imports
IG="$( (py_env; export HOI_PY_TARGET=3.11; "$PY" -m HighOrderIntegration.benchmark.import_gate $([ "$DRY_RUN" = 1 ] && echo --torch-optional) \
       && "$PY" -c 'import importlib, sys
for m in sys.argv[1:]: importlib.import_module(m)
print("stage modules import OK")' HighOrderIntegration.ml.validation.fullT HighOrderIntegration.benchmark.replay_stop_rules \
         HighOrderIntegration.benchmark.recost_rows HighOrderIntegration.benchmark.cost_convention_breakdown \
         HighOrderIntegration.benchmark.arm_tree HighOrderIntegration.benchmark.arm_plots HighOrderIntegration.benchmark.arm_guard; echo "rc=$?") 2>&1 | tr -d '\r')"
[ "$(printf '%s\n' "$IG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "import gate FAILED (nothing runs):
$(printf '%s\n' "$IG" | grep -v '^rc=' | grep -iv '^warning' | tail -12)"
COST_TAG="$(pyq -c 'from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)' | tail -1)"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required '$REQ_CONV': nothing runs"
RULES_TAG="$(pyq -c 'from HighOrderIntegration.integrators.sanaa import rhem3 as R; print(R.RULES_DEFAULT)' | tail -1)"
[ "$RULES_TAG" = "$REQ_RULES" ] || die "rhem3.RULES_DEFAULT read as '${RULES_TAG:-<import failed>}', required '$REQ_RULES': nothing runs"

# arms: the JOB_KEYS specs from the one table (arm_guard specs: unknown key / placeholder among them = NOT READY), plain unique
# keys, exactly JOB_KEYS, every option known, every arm constructs on g6
NOTREADY=""
ARMS_RUN="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard specs --keys "$JOB_KEYS"; echo "rc=$?") 2>&1 | tr -d '\r')"
src="$(printf '%s\n' "$ARMS_RUN" | sed -n 's/^rc=//p' | tail -1)"
if [ "$src" = 0 ]; then ARMS_RUN="$(printf '%s\n' "$ARMS_RUN" | grep -v '^rc=' | tail -1)"
else NOTREADY="$NOTREADY
    - $(printf '%s\n' "$ARMS_RUN" | grep -v '^rc=' | tail -1)"; ARMS_RUN=""; fi
IFS=';' read -r -a AL <<< "$ARMS_RUN"
KEYS=(); badk=""
for e in "${AL[@]}"; do k="${e%%=*}"; KEYS+=("$k"); [[ "$k" =~ ^[A-Za-z0-9_]+$ ]] || badk="$badk '$k'"; done
[ -z "$badk" ] || die "arm key(s)$badk: only [A-Za-z0-9_] (the full-T script refuses '-')"
dupk="$(printf '%s\n' "${KEYS[@]}" | sort | uniq -d | tr '\n' ' ')"
[ -z "$dupk" ] || die "duplicate arm key(s): $dupk"
KEYS_CSV="$(printf '%s\n' "${KEYS[@]}" | paste -sd, -)"
if [ -z "$NOTREADY" ]; then
  [ "$(printf '%s\n' "${KEYS[@]}" | LC_ALL=C sort | paste -sd, -)" = "$(printf '%s\n' ${JOB_KEYS//,/ } | LC_ALL=C sort | paste -sd, -)" ] \
    || die "the arm table gives arms [$KEYS_CSV], this job runs exactly [$JOB_KEYS]"
  AG="$( (py_env; "$PY" -m HighOrderIntegration.benchmark.arm_guard arms --arms "$ARMS_RUN" --rules "$REQ_RULES"; echo "rc=$?") 2>&1 | tr -d '\r')"
  [ "$(printf '%s\n' "$AG" | sed -n 's/^rc=//p' | tail -1)" = 0 ] || die "arm guard refused:
$(printf '%s\n' "$AG" | grep -v '^rc=' | tail -20)"
  FOLDERS="$(pyq -m HighOrderIntegration.benchmark.arm_tree --check "$ARMS_RUN")"      # 'key -> folder' lines
  [ "$(printf '%s\n' "$FOLDERS" | grep -c ' -> ')" = "${#KEYS[@]}" ] || die "arm_tree --check did not give one folder per arm: $FOLDERS"
fi
[ "$DRY_RUN" = 1 ] || [ -z "$NOTREADY" ] || die "NOT READY:$NOTREADY"
afolder() { printf '%s\n' "$FOLDERS" | awk -v k="$1" '$1==k && $2=="->" {print $3}'; }

# resume identity (per bundle manifest): the run folder + what the rows / trace were produced with
IDF="$TESTING/json/$CAMPAIGN/job_identity_bundle_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then RUNF="$(sed -n 's/^run_folder //p' "$IDF")"; else RUNF="run_$(date -u +%Y-%m-%d)_rules_${REQ_RULES}"; fi
[[ "$RUNF" =~ ^run_[0-9]{4}-[0-9]{2}-[0-9]{2}_rules_${REQ_RULES}$ ]] || die "run folder '$RUNF' (from $IDF) is not run_<date>_rules_$REQ_RULES"
RUN_DATE="${RUNF:4:10}"
J="$TESTING/csv/$CAMPAIGN/all_arms_stop_trace_and_raw_runs/$RUNF"     # job-level outputs (arm_plots owns all_arms_side_by_side/<run>)
ALLX="$TESTING/csv/$CAMPAIGN/all_arms_side_by_side/$RUNF"
OUT1="$J/full_T_runs_raw"; OUT2="$J/per_pass_stop_trace"; OUT3="$J/stop_rule_replay"; OUT3T="$J/per_pass_stop_trace_replayable_arms"; OUT4="$J/cost_breakdown_by_convention.csv"
DONE5="$J/per_arm_plots_done.txt"
IDENT="manifest_sha256 $MSHA
cost_convention $COST_TAG
scheme_rules $RULES_TAG
run_folder $RUNF
fullT_cells $(sha256sum "$RCELLS" | cut -c1-64) $RED_CELLS_REL
trace_cells $(sha256sum "$TCELLS" | cut -c1-64) $TRACE_CELLS_REL
prices $PRICES
arms $ARMS_RUN"
if [ -f "$IDF" ]; then
  [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs from this bundle / arm set (diff it)"
  RESUME=1
else
  [ -z "$(ls "$OUT1"/csv/rows_*.csv 2>/dev/null | head -1)" ] || die "$OUT1/csv holds rows but $IDF is missing: rows of unknown provenance, nothing is mixed (move the folder aside)"
  [ ! -e "$J" ] || die "$J exists but $IDF is missing (outputs of unknown provenance; move it aside)"
  RESUME=0
fi

# ------------------------------------------------------------------ the commands
CMD2=(python -m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$ARMS_RUN" --cells "$TRACE_CELLS_REL" --out "$OUT2" --workers "$NS")
CMD2V=(python -m HighOrderIntegration.benchmark.arm_guard trace --trace "$OUT2" --arms "$ARMS_RUN" --rules "$REQ_RULES")
CMD3S=(python -m HighOrderIntegration.benchmark.arm_guard trace-subset --trace "$OUT2" --keys "$REPLAY_KEYS" --out "$OUT3T")
CMD3=(python -m HighOrderIntegration.benchmark.replay_stop_rules --trace "$OUT3T" --out "$OUT3")
CMD1=(bash "$FULLT" --inline --run-tag "$TAG" --arms "$ARMS_RUN" --loop-net none --stage eval --force
      --M 512,1024,2048 --groups T1hiM,T5hiM --allow-resolution-check-256 --slots "$NS" --price-dir "$PRICES" --cells "$RCELLS"
      --work-dir "$OUT1" --log-dir "$LOGD" --per-arm-plots)
CMD1V=(python -m HighOrderIntegration.benchmark.recost_rows --dst "$OUT1" --verify-only)
CMD1T=(python -m HighOrderIntegration.benchmark.arm_guard rows --rows "$OUT1/csv" --arms "$ARMS_RUN" --convention "$REQ_CONV" --rules "$REQ_RULES")
CMD4=(python -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$OUT1/csv" --out "$OUT4")
CMD5=(python -m HighOrderIntegration.benchmark.arm_plots --tables "$OUT1/csv" --root "$TESTING" --job-id "$JID" --run-date "$RUN_DATE"
      --scheme-rules "$REQ_RULES" --campaign "$CAMPAIGN" --arms "$KEYS_CSV" --workers 8)

echo "=================================================================="
echo "nn2_g6  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" | awk '{print $1}')"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py, no CRLF"
echo "             cost convention $COST_TAG OK; scheme rules $RULES_TAG OK; cells $NTC trace / $NRC full-T OK"
echo "  arms     : ${#KEYS[@]} (arm table benchmark/arm_tree.py)"
for e in "${AL[@]}"; do k="${e%%=*}"; printf '             %-24s -> %-42s %s\n' "$k" "$(afolder "$k")" "${e#*=}"; done
[ -z "${AG:-}" ] || printf '%s\n' "$AG" | grep '^arm_guard' | sed 's/^/             /'
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches; finished stages / rows are kept" || echo "no (first job of this run; $IDF is written)")"
echo "  stage 2  : trace, $NTC cells x ${#KEYS[@]} arms -> $OUT2/"
echo "  stage 3  : replay of the stop rules, arms $REPLAY_KEYS -> $OUT3/  (NOT replayed, no replay rule: $NOT_REPLAYED)"
echo "  stage 1  : full-T, $NRC cells x ${#KEYS[@]} arms -> $OUT1/  (prices $PRICES, read only)"
echo "  stage 1b : verify every row on $REQ_CONV AND $REQ_RULES"
echo "  stage 4  : cost breakdown (bookkeeping split by kind required) -> $OUT4"
echo "  stage 5  : per-arm plots + tables -> the tree below (run folder $RUNF$([ "$RESUME" = 1 ] || echo "; date = UTC start of the first job of this bundle"))"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "OUTPUT FOLDERS this job writes (job id shown as $JID):"
  for d in "$IDF" "$LOGD" "$J" "$OUT2" "$OUT3T" "$OUT3" "$OUT1" "$OUT4" "$ALLX/$(basename "$OUT4")"; do echo "  $d"; done
  [ -n "$NOTREADY" ] || ( py_env; "$PY" -m HighOrderIntegration.benchmark.arm_tree --plan --root "$TESTING" --campaign "$CAMPAIGN" \
      --job-id "$JID" --run-date "$RUN_DATE" --rules "$REQ_RULES" --arms "$KEYS_CSV" ) 2>&1 | tr -d '\r' | sed 's/^/  /'
  echo "job-side commands (python = \$PYTHON of env.sh; env: OMP/MKL/OPENBLAS_NUM_THREADS=1 HOI_REF_NOBUILD=1 HOI_MODELS=$BUNDLE/models):"
  for c in 2 2V 3S 3 1 1V 1T 4 5; do eval "printf '  [%s] ' $c; printf '%q ' \"\${CMD$c[@]}\"; echo"; done
  echo "full-T script dry run (its own checks: cells, nets, static price coverage):"
  FTD="$( ( VENV="$VENV" "${CMD1[@]/--inline/--dry-run}" ) 2>&1; echo "rc=$?")"
  printf '%s\n' "$FTD" | grep -v '^rc=' | tail -15 | sed 's/^/  | /'
  ftrc="$(printf '%s\n' "$FTD" | sed -n 's/^rc=//p' | tail -1)"
  [ "$ftrc" = 0 ] || NOTREADY="$NOTREADY
    - the full-T script dry run refused (rc $ftrc; its message above)"
  printf '%s\n' "$FTD" | grep -q 'WOULD FAIL' && echo "ATTENTION: the full-T dry run reports a check that WOULD FAIL (lines above): the job-side preflight is authoritative and stops the job before any ladder"
  echo "submit (from $BUNDLE):  qsub scripts/submit_nn2_fullT_v2.sh"
  if [ -z "$NOTREADY" ]; then echo "READY (dry run: guards passed; nothing run, nothing submitted)"; exit 0; fi
  echo "NOT READY (the job refuses with exit 2):$NOTREADY"
  echo "(dry run: nothing run, nothing submitted)"; exit 3
fi

# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
set +m 2>/dev/null   # the mseas login profile turns job control on in the SGE login shell
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job ${JOB_ID} on $(hostname) NSLOTS=${NSLOTS:-unset}"
echo "script   : sha256 $(sha256sum "$0" | cut -c1-64) $0 (spooled copy = bundle copy, checked)"
mkdir -p "$(dirname "$IDF")" "$LOGD" "$J" || die "cannot create the output folders"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
[ "$(cat "$IDF")" = "$IDENT" ] || die "internal: $IDF does not hold this job's identity"
( cd "$BUNDLE" && printf '%s\n' "$LISTED" | while IFS= read -r f; do sha256sum "$f"; done ) > "$LOGD/bundle_sha256.txt" || die "provenance stamp failed"
cmp -s <(awk '{print $1}' "$MANIFEST") <(awk '{print $1}' "$LOGD/bundle_sha256.txt") || die "bundle changed between the guard and the stamp"
echo "stamp    : $MN per-file sha256 -> $LOGD/bundle_sha256.txt"
pystage() {   # label log cmd...
  local label="$1" log="$2"; shift 2
  echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $label start"
  ( py_env; CMD=("$@"); CMD[0]="$PY"; echo "+ $(printf '%q ' "${CMD[@]}")"; "${CMD[@]}" 2>&1 | tee "$log"; exit "${PIPESTATUS[0]}" )
  local rc=$?; echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $label exit=$rc"; return $rc
}
# stage 2: trace (resume: a finished trace has json/meta.json; an unfinished one is moved aside, never deleted) + its tag check
if [ -f "$OUT2/json/meta.json" ]; then RC2=done
else
  if [ -e "$OUT2" ]; then mv "$OUT2" "$OUT2.incomplete_${JOB_ID}" || die "cannot move the unfinished trace aside"; echo "trace    : unfinished $OUT2 moved to $OUT2.incomplete_${JOB_ID}"; fi
  mkdir -p "$OUT2"; cp -f "$TCELLS" "$LOGD/trace_cells.json"
  pystage "2 (trace)" "$LOGD/trace.log" "${CMD2[@]}"; RC2=$?
fi
case "$RC2" in 0|done) pystage "2v (trace tags)" "$LOGD/trace_tags.log" "${CMD2V[@]}"; RC2V=$? ;; *) RC2V=skip ;; esac
# stage 3: replay (only on a good, g6-tagged trace; resume: replay/meta.json)
if [ "$RC2V" = 0 ]; then
  if [ "$RC2" = done ] && [ -f "$OUT3/meta.json" ]; then RC3=done
  else
    pystage "3 (replay input: the replayable arms)" "$LOGD/replay_subset.log" "${CMD3S[@]}"; RC3=$?
    if [ "$RC3" = 0 ]; then mkdir -p "$OUT3"; pystage "3 (replay)" "$LOGD/replay.log" "${CMD3[@]}"; RC3=$?; fi
  fi
else RC3=skip; fi
# stage 1: full-T inline (resume: evaluate skips the (arm, label) rows already in the CSV)
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 1 (full-T) start$([ "$RESUME" = 1 ] && echo " (resume: $(cat "$OUT1"/csv/rows_*.csv 2>/dev/null | grep -c . ) csv lines present)")"
echo "+ $(printf '%q ' "${CMD1[@]}")"
VENV="$VENV" "${CMD1[@]}" 2>&1 | tee "$LOGD/fullT.log"; RC1=${PIPESTATUS[0]}
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 1 (full-T) exit=$RC1"
RC1V=skip; RC1T=skip; RC4=skip; RC5=skip; RC5P=skip
case "$RC1" in
  0|4|5) pystage "1b (verify cost convention)" "$LOGD/verify_cost.log" "${CMD1V[@]}"; RC1V=$?
         pystage "1b (verify cost convention + scheme rules)" "$LOGD/verify_tags.log" "${CMD1T[@]}"; RC1T=$?
         if [ "$RC1V" = 0 ] && [ "$RC1T" = 0 ]; then
           pystage "4 (breakdown)" "$LOGD/cost_breakdown.log" "${CMD4[@]}"; RC4=$?
           if [ -f "$DONE5" ]; then RC5=done
           else   # an unfinished earlier stage 5 (arm_plots never writes into an existing run folder): moved aside, never deleted
             for d in "$ALLX" $(for k in "${KEYS[@]}"; do for t in png csv json; do echo "$TESTING/$t/$CAMPAIGN/$(afolder "$k")/$RUNF"; done; done); do
               [ -e "$d" ] && { mv "$d" "$d.incomplete_${JOB_ID}" || die "cannot move $d aside"; echo "plots    : unfinished $d moved to $d.incomplete_${JOB_ID}"; }
             done
             pystage "5 (per-arm plots)" "$LOGD/arm_plots_stdout.log" "${CMD5[@]}"; RC5=$?
             [ "$RC5" = 0 ] && cp -f "$OUT4" "${OUT4%.csv}.md" "$ALLX/" 2>/dev/null; [ "$RC5" = 0 ] && date -u > "$DONE5"
           fi
           RC5P=0                                       # independent count: 0 PNG in an arm's run folder = FAILED
           for k in "${KEYS[@]}"; do
             n="$(find "$TESTING/png/$CAMPAIGN/$(afolder "$k")/$RUNF" -name '*.png' 2>/dev/null | wc -l)"
             [ "$n" -gt 0 ] || { echo "ERROR: arm $k ($(afolder "$k")): 0 PNG under $TESTING/png/$CAMPAIGN/$(afolder "$k")/$RUNF"; RC5P=3; }
           done
         fi ;;
esac

st() { case "$1" in 0) echo OK ;; done) echo "DONE-EARLIER (kept)" ;; skip) echo "SKIPPED (an earlier stage failed)" ;; *) echo "FAILED (rc $1)" ;; esac; }
case "$RC1" in 4) S1="PARTIAL (rc 4: compare ran on incomplete comparators, see WARN)" ;; 5) S1="PARTIAL (rc 5: a stage skipped for a missing input)" ;; *) S1="$(st "$RC1")" ;; esac
NROWS="$(cat "$OUT1"/csv/rows_*.csv 2>/dev/null | grep -vc '^label,')"
{
echo "=================================================================="
echo "SUMMARY job $JOB_ID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')   scheme rules $REQ_RULES, cost convention $REQ_CONV"
echo "  stage 2  trace           : $(st "$RC2")   tags: $(st "$RC2V")"
echo "  stage 3  replay          : $(st "$RC3")"
echo "  stage 1  full-T          : $S1  ($NROWS row lines, ${#KEYS[@]} arms, $NRC cells)"
echo "  stage 1b verify          : cost $(st "$RC1V"); cost + scheme rules $(st "$RC1T")"
echo "  stage 4  breakdown       : $(st "$RC4")"
echo "  stage 5  per-arm plots   : $(st "$RC5"); PNG count per arm $(st "$RC5P")"
echo "  resume                   : the same qsub line continues this run (identity $IDF)"
echo "OUTPUTS:"
echo "  $IDF"
echo "  $LOGD/"
echo "  $J/   (trace, replay, full-T raw work root, cost breakdown)"
echo "  $ALLX/   (cross-arm tables + a copy of the cost breakdown)"
echo "  $OUT2/"
echo "  $OUT3/"
echo "  $OUT4"
echo "  $OUT1/   (full-T raw work root: rows, ledger sidecars, base states, compare tables; input of the per-arm tree)"
for k in "${KEYS[@]}"; do
  fd="$(afolder "$k")"; n="$(find "$TESTING/png/$CAMPAIGN/$fd/$RUNF" -name '*.png' 2>/dev/null | wc -l)"
  echo "  arm $k -> $fd: $n PNG"
  for t in png csv json; do echo "    $TESTING/$t/$CAMPAIGN/$fd/$RUNF/"; done
done
echo "WARN (known gaps; never a failure):"
echo "  stop-rule replay: arms $NOT_REPLAYED traced but NOT replayed (no replay rule; in-run only); replayed: $REPLAY_KEYS"
[ "$RC1" = 4 ] && echo "  full-T compare ran on incomplete comparators (rc 4): EXPRB43 / ARK3-NI cells that failed pricing in the comparator job"
grep -h '^    skipped ' "$LOGD/arm_plots.log" 2>/dev/null | awk '{print $2, $3, $4, $5}' | sort | uniq -c | sed 's/^/  comparator skipped on canvases: /'
echo "=================================================================="
} | tee "$LOGD/OUTPUTS.txt"
for r in "$RC2" "$RC2V" "$RC3" "$RC1V" "$RC1T" "$RC4" "$RC5" "$RC5P"; do case "$r" in 0|done) ;; *) exit 1 ;; esac; done
case "$RC1" in 0|4|5) exit 0 ;; *) exit 1 ;; esac
