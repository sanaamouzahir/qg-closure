#!/bin/bash
#$ -S /bin/bash
#$ -N nn2_fullT_v2
#$ -q ib.q
#$ -pe smp 48
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2_fullT_v2.sh -- ONE mseas SGE job (Sanaa, 23 Oct; SCAFFOLD, arms R1-R4 still to fill): the NN2-only full-T
# runs v2 + a larger per-pass stop trace. Successor of scripts/submit_nn2only_trace.sh (job 1903709).
# Submit from the bundle root (bash or csh, the same line):      qsub scripts/submit_nn2_fullT_v2.sh
# Resume after a kill / time-out: the SAME line again (same bundle, same manifest): finished stages and rows are kept.
# Print the plan + run every guard (nothing runs):               bash scripts/submit_nn2_fullT_v2.sh --dry-run
# Queue ib.q, -pe smp 48 (one ibamd host: 64 cores / 128 threads; 48 keeps every worker on a physical core), qg-env venv;
# never ibamd.q, never h_vmem. SGE log: nn2_fullT_v2.o<JOB_ID> in the bundle root.
#
# GUARDS (job and dry run; any failure = exit 2 before anything runs; never a warning):
#   - per-file manifest scripts/nn2_fullT_v2_manifest.sha256 (written at PACKAGING time by scripts/make_nn2_fullT_v2_manifest.sh):
#     every listed file matches its sha256 (sha256sum -c), and every .py of the HighOrderIntegration package on disk IS listed
#     (no stale extra module). Job 1903709 ran a MIXED bundle (group.py, evaluate.py, cost.py, fullT_plots.py, main_plots_v3.py
#     stale): this guard is the fix.
#   - group.COST_CONVENTION imported in the job's environment == nofeat_nobk_arith_v1 (import failure = exit 2).
#   - every arm key matches ^[A-Za-z0-9_]+$ (the full-T script refuses '-': job 1903708); no @FILL placeholder left (job only;
#     the dry run lists them and says NOT READY); the rhem3 options the arms use exist (pass_floor 'net', pass_gate with
#     corrected_rate).
#   - no CRLF in this script, the cells files or the manifest.
#   - RESUME IDENTITY: json/run_identity.txt in the campaign folder (manifest sha, arms, cells, prices, convention). First job:
#     written. Later job: must match byte for byte, else exit 2 (rows of another code / arm set are never mixed). Full-T rows
#     already present without an identity file: exit 2.
# STAGES (in this order; OK / PARTIAL / FAILED / SKIPPED / DONE-EARLIER printed per stage; exit 1 when any FAILED):
#   2 trace   : fullT trace-cells on TRACE_CELLS x TRACE_ARMS -> $CAMP/trace/. Skipped when $CAMP/trace/json/meta.json exists
#               (finished earlier); an unfinished trace folder (csv without meta.json) is moved aside to trace.incomplete_<JOB_ID>.
#   3 replay  : benchmark/replay_stop_rules.py over the trace -> $CAMP/replay/ (only when stage 2 is OK or DONE-EARLIER).
#   1 full-T  : the full-T script inline (--inline --stage eval --force), SCOPE=full (every test setting, full N_t ladder with the
#               floor stop) or SCOPE=reduced (--cells benchmark/fullT_cells_20261022.json). Rows -> $OUT1/csv (the full-T script fixes
#               this folder name: testing/<RUN>_<TAG>). Resume: evaluate skips (arm, label) rows already in the CSV (a partial last
#               line is dropped).
#   1b verify : recost_rows --verify-only: every row on nofeat_nobk_arith_v1.
#   4 breakdown: cost_convention_breakdown over the rows (bookkeeping parts REQUIRED: C_bk_<kind> columns must exist).
#   5 plots   : main_plots_v3 with this run's cost_v1 / equal-error tables as the extra arms -> $CAMP/plots/.
# Exit: 0 all OK (PARTIAL allowed for stage 1: rc 4/5); 1 a stage FAILED; 2 a guard refused. Dry run: 0 READY, 3 NOT READY, 2 guard.
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
REQ_CONV=nofeat_nobk_arith_v1
# folder convention <what>/<campaign>/<sub>: what = NN2only_fullT, campaign = v2_20261023, sub = trace | replay | plots | json | log
WHAT=NN2only_fullT; CAMPAIGN=v2_20261023
TAG="${WHAT}_${CAMPAIGN}"                       # the full-T rows folder: testing/${RUN}_${TAG}
SCOPE="${SCOPE:-full}"                         # full | reduced   (SCOPE=reduced qsub ... is NOT shell-neutral: edit here instead)
MANIFEST_REL=scripts/nn2_fullT_v2_manifest.sha256
TRACE_CELLS_REL=HighOrderIntegration/benchmark/trace_cells_20261023.json   # proposed v2 trace set (175 cells); fallback: trace_cells_20261022.json
RED_CELLS_REL=HighOrderIntegration/benchmark/fullT_cells_20261022.json
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '10,44p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (only --dry-run)" >&2; exit 2 ;;
  esac
done
if [ "$DRY_RUN" = 1 ]; then
  BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"
else
  [ -n "${JOB_ID:-}" ] || { echo "ERROR: this is a job script. Submit it from the bundle root:  qsub scripts/submit_nn2_fullT_v2.sh   (or --dry-run)" >&2; exit 2; }
  BUNDLE="${SGE_O_WORKDIR:-$PWD}"
fi
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
NS="${NSLOTS:-48}"
FULLT="$BUNDLE/scripts/submit_${RUN}_fullT.sh"
MANIFEST="$BUNDLE/$MANIFEST_REL"
TCELLS="$BUNDLE/$TRACE_CELLS_REL"; RCELLS="$BUNDLE/$RED_CELLS_REL"
TESTING="$BUNDLE/data/comparators/testing"
CAMP="$TESTING/$WHAT/$CAMPAIGN"
OUT1="$TESTING/${RUN}_$TAG"; OUT2="$CAMP/trace"; OUT3="$CAMP/replay"; OUT5="$CAMP/plots"
PRICES="$TESTING/$RUN/prices"                  # the ORIGINAL shared tables, read only (no re-timing)

# ------------------------------------------------------------------ the arms: arm = reference + ONE change (table in the plan)
# keys: ^[A-Za-z0-9_]+$ (trace and full-T use the SAME keys, so trace rows and full-T rows join without aliases)
ARMS_FIXED='base=rHEM3-base'\
';N2=rHEM3-base:pass_net=n2_v3'\
';N2loop=rHEM3-base:pass_net=n2_v3_loop1'\
';N2drop=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr'\
';N2loopdrop=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr'\
';N2gate20=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.2'\
';N2loopgate10=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr,pass_gate=0.1'\
';N2_Drate=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate'\
';N2loop_Drate=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate'\
';N2loop_Drate_pre=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_prestop=base'\
';N2loop_Drate_gate10=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_gate=0.1'\
';N2loop_Drate_gate20=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_gate=0.2'\
';N2loop_Drate_floornet=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_floor=net'\
';N2loop_floornet=rHEM3-base:pass_net=n2_v3_loop1,pass_floor=net'
# the new stop-rule candidates of agents R1-R4: each = N2loop_Drate + ONE change (the new rule). Fill KEY=SPEC, or delete the slot.
ARMS_RULES="${ARMS_RULES:-@FILL_R1@;@FILL_R2@;@FILL_R3@;@FILL_R4@}"
ARMS="$ARMS_FIXED${ARMS_RULES:+;$ARMS_RULES}"
TAG_PY='from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)'

die() { echo "ERROR: $*" >&2; exit 2; }
# ------------------------------------------------------------------ guards (hard: exit 2, never a warning)
miss=""
for f in "$FULLT" "$TCELLS" "$RCELLS" "$BUNDLE/HighOrderIntegration/ml/validation/fullT.py" \
         "$BUNDLE/HighOrderIntegration/integrators/sanaa/rhem3.py" "$BUNDLE/HighOrderIntegration/benchmark/group.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/replay_stop_rules.py" "$BUNDLE/HighOrderIntegration/benchmark/cost_convention_breakdown.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/recost_rows.py" "$BUNDLE/HighOrderIntegration/benchmark/main_plots_v3.py"; do
  [ -f "$f" ] || miss="$miss $f"
done
[ "$DRY_RUN" = 1 ] || [ -f "$BUNDLE/scripts/env.sh" ] || miss="$miss $BUNDLE/scripts/env.sh"
for n in n2_v3 n2_v3_loop1; do [ -f "$BUNDLE/models/$n/manifest.json" ] || miss="$miss $BUNDLE/models/$n/manifest.json"; done
[ -z "$miss" ] || die "missing:$miss"
case "$SCOPE" in full|reduced) ;; *) die "SCOPE=$SCOPE: full or reduced" ;; esac
CR=$'\r'
[ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
for f in "$0" "$TCELLS" "$RCELLS"; do grep -qU "$CR" "$f" && die "CRLF line endings in $f (run: sed -i 's/\r\$//' $f)"; done

# per-file manifest: every listed file byte-identical, and every package .py listed (an unlisted .py = a stale extra module)
[ -f "$MANIFEST" ] || die "per-file manifest $MANIFEST missing (written at packaging time: bash scripts/make_nn2_fullT_v2_manifest.sh)"
grep -qU "$CR" "$MANIFEST" && die "CRLF line endings in $MANIFEST"
mbad="$(cd "$BUNDLE" && sha256sum -c "$MANIFEST" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "bundle files do not match $MANIFEST (stale or mixed deploy; nothing runs):
$mbad"
extra="$(cd "$BUNDLE" && comm -23 <(find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort) \
                                  <(awk '{sub(/^\*/,"",$2); print $2}' "$MANIFEST" | LC_ALL=C sort) | head -20)"
[ -z "$extra" ] || die "package .py files NOT in $MANIFEST_REL (stale extra modules; repackage):
$extra"
for f in scripts/submit_nn2_fullT_v2.sh "scripts/submit_${RUN}_fullT.sh" "$TRACE_CELLS_REL" "$RED_CELLS_REL" \
         HighOrderIntegration/benchmark/group.py HighOrderIntegration/integrators/sanaa/rhem3.py; do
  awk -v f="$f" '{p=$2; sub(/^\*/,"",p)} p==f {h=1} END {exit !h}' "$MANIFEST" || die "$f is not in $MANIFEST_REL"
done
if [ "$DRY_RUN" != 1 ]; then cmp -s "$0" "$BUNDLE/scripts/submit_nn2_fullT_v2.sh" || die "the spooled job script differs from the bundle copy scripts/submit_nn2_fullT_v2.sh (edited after packaging?)"; fi
MSHA="$(sha256sum "$MANIFEST" | cut -c1-64)"; MN="$(grep -c . "$MANIFEST")"

# arms: plain keys, no placeholder (job), the rhem3 options they use exist
nfill=0; badk=""
IFS=';' read -r -a AL <<< "$ARMS"
for e in "${AL[@]}"; do
  case "$e" in @FILL*@) nfill=$((nfill + 1)); continue ;; esac
  k="${e%%=*}"; [[ "$k" =~ ^[A-Za-z0-9_]+$ ]] || badk="$badk '$k'"
done
[ -z "$badk" ] || die "arm key(s)$badk: only [A-Za-z0-9_] (the full-T script refuses '-')"
ARMS_RUN="$(printf '%s\n' "${AL[@]}" | grep -v '^@FILL.*@$' | paste -sd';' -)"
NA="$(printf '%s\n' "${AL[@]}" | grep -vc '^@FILL.*@$')"
dupk="$(printf '%s\n' "${AL[@]}" | grep -v '^@FILL' | cut -d= -f1 | sort | uniq -d | tr '\n' ' ')"
[ -z "$dupk" ] || die "duplicate arm key(s): $dupk"
RH="$BUNDLE/HighOrderIntegration/integrators/sanaa/rhem3.py"
NOTREADY=""      # job: each item is fatal (exit 2); dry run: listed, exit 3
[ "$nfill" = 0 ] || NOTREADY="$NOTREADY
    - $nfill arm slot(s) still @FILL@ (R1-R4 stop-rule candidates): fill ARMS_RULES or delete the slots"
case "$ARMS_RUN" in *pass_floor=net*) grep -q "^PASS_FLOORS = .*'net'" "$RH" || NOTREADY="$NOTREADY
    - an arm uses pass_floor=net, rhem3.py has no PASS_FLOORS 'net'" ;; esac
if printf '%s\n' "${AL[@]}" | grep -q 'corrected_rate.*pass_gate\|pass_gate.*corrected_rate'; then
  grep -q "pass_gate=.*needs pass_stop='drop_corr'" "$RH" && NOTREADY="$NOTREADY
    - an arm combines pass_gate with corrected_rate; rhem3.py still refuses it (the gate + corrected_rate compatibility is not in this bundle)"
fi
[ "$DRY_RUN" = 1 ] || [ -z "$NOTREADY" ] || die "NOT READY:$NOTREADY"

# the cost-convention tag, read from the code in the job's own environment: anything but exactly $REQ_CONV = exit 2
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
COST_TAG="$( (py_env; "$PY" -c "$TAG_PY") 2>/dev/null | tail -1 | tr -d '\r')"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required '$REQ_CONV': nothing runs"

# resume identity: what the rows / trace of this campaign were produced with
if [ "$SCOPE" = reduced ]; then CELLS_ID="reduced $(sha256sum "$RCELLS" | cut -c1-64)"; else CELLS_ID="full (every test setting, full N_t ladder)"; fi
IDENT="manifest_sha256 $MSHA
cost_convention $COST_TAG
scope $CELLS_ID
trace_cells $(sha256sum "$TCELLS" | cut -c1-64) $TRACE_CELLS_REL
prices $PRICES
arms $ARMS_RUN"
IDF="$CAMP/json/run_identity.txt"
if [ -f "$IDF" ]; then
  [ "$(cat "$IDF")" = "$IDENT" ] || die "resume refused: $IDF differs from this bundle / arm set (diff it); a changed campaign needs a new CAMPAIGN name"
  RESUME=1
else
  [ -z "$(ls "$OUT1"/csv/rows_*.csv 2>/dev/null | head -1)" ] || die "$OUT1/csv holds rows but $IDF is missing: rows of unknown provenance, nothing is mixed (new CAMPAIGN name, or move the folder aside)"
  [ ! -e "$OUT2/json/meta.json" ] || die "$OUT2 holds a finished trace but $IDF is missing (new CAMPAIGN name, or move it aside)"
  RESUME=0
fi

# ------------------------------------------------------------------ the commands
CMD2=(python -m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$ARMS_RUN" --cells "$TRACE_CELLS_REL" --out "$OUT2" --workers "$NS")
CMD3=(python -m HighOrderIntegration.benchmark.replay_stop_rules --trace "$OUT2" --out "$OUT3")
CMD1=(bash "$FULLT" --inline --run-tag "$TAG" --arms "$ARMS_RUN" --loop-net none --stage eval --force
      --M 512,1024,2048 --groups T1hiM,T5hiM --allow-resolution-check-256 --slots "$NS" --price-dir "$PRICES")
[ "$SCOPE" = reduced ] && CMD1+=(--cells "$RCELLS")
CMD1V=(python -m HighOrderIntegration.benchmark.recost_rows --dst "$OUT1" --verify-only)
OUT4="$OUT1/csv/cost_convention_breakdown.csv"
CMD4=(python -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$OUT1/csv" --out "$OUT4")
CMD5=(python -m HighOrderIntegration.benchmark.main_plots_v3 --root "$BUNDLE" --extra-cost-root "$OUT1/cost_v1" --extra-table-dir "$OUT1/csv"
      --out "$OUT5/png" --md-dir "$OUT5/md")

NTC="$(grep -c '"label"' "$TCELLS" 2>/dev/null || echo 0)"; NRC="$(grep -c '"label"' "$RCELLS" 2>/dev/null || echo 0)"
echo "=================================================================="
echo "nn2_fullT_v2  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE"
echo "  guards   : manifest $MANIFEST_REL $MN files OK (sha256 $MSHA), no unlisted package .py; COST_CONVENTION = $COST_TAG OK"
echo "  arms     : $NA to run$([ "$nfill" -gt 0 ] && echo ", $nfill slot(s) still @FILL@")"
printf '%s\n' "${AL[@]}" | sed 's/^/             /'
echo "  scope    : $SCOPE ($([ "$SCOPE" = reduced ] && echo "$NRC cells of $RED_CELLS_REL" || echo "every test setting of T1hiM/T5hiM at M 512/1024/2048 + T1/T5 at 256, full N_t ladder (~884 cells in job 1903679)"))"
echo "  resume   : $([ "$RESUME" = 1 ] && echo "YES: $IDF matches; finished stages / rows are kept" || echo "no (first job of this campaign; $IDF is written)")"
echo "  stage 2  : trace, $NTC cells ($TRACE_CELLS_REL) x $NA arms -> $OUT2/"
echo "  stage 3  : replay of the stop rules -> $OUT3/"
echo "  stage 1  : full-T -> $OUT1/  (prices $PRICES, read only)"
echo "  stage 1b : verify every row on $REQ_CONV"
echo "  stage 4  : cost-convention breakdown (bookkeeping parts required) -> $OUT4"
echo "  stage 5  : main plots -> $OUT5/"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "job-side commands (python = \$PYTHON of env.sh; env: OMP/MKL/OPENBLAS_NUM_THREADS=1 HOI_REF_NOBUILD=1 HOI_MODELS=$BUNDLE/models):"
  for c in 2 3 1 1V 4 5; do eval "printf '  [%s] ' $c; printf '%q ' \"\${CMD$c[@]}\"; echo"; done
  echo "full-T script dry run (its own checks: cells, nets, static price coverage):"
  ( "${CMD1[@]/--inline/--dry-run}" ) 2>&1 | tail -15 | sed 's/^/  | /'; frc=${PIPESTATUS[0]}
  echo "submit (from $BUNDLE):  qsub scripts/submit_nn2_fullT_v2.sh"
  if [ -z "$NOTREADY" ]; then echo "(dry run: guards passed, READY; nothing run, nothing submitted)"; exit 0; fi
  echo "NOT READY (the job refuses with exit 2):$NOTREADY"
  echo "(dry run: nothing run, nothing submitted)"; exit 3
fi

# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
set +m 2>/dev/null   # the mseas login profile turns job control on in the SGE login shell
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job ${JOB_ID} on $(hostname) NSLOTS=${NSLOTS:-unset}"
echo "script   : sha256 $(sha256sum "$0" | cut -c1-64) $0 (spooled copy = bundle copy, checked)"
mkdir -p "$CAMP/json" "$CAMP/log"
[ "$RESUME" = 1 ] || printf '%s\n' "$IDENT" > "$IDF" || die "cannot write $IDF"
[ "$(cat "$IDF")" = "$IDENT" ] || die "internal: $IDF does not hold this job's identity"
( cd "$BUNDLE" && sha256sum $(awk '{sub(/^\*/,"",$2); print $2}' "$MANIFEST") ) > "$CAMP/json/bundle_sha256_${JOB_ID}.txt" || die "provenance stamp failed"
cmp -s <(awk '{print $1}' "$MANIFEST") <(awk '{print $1}' "$CAMP/json/bundle_sha256_${JOB_ID}.txt") || die "bundle changed between the guard and the stamp"
echo "stamp    : $MN per-file sha256 -> $CAMP/json/bundle_sha256_${JOB_ID}.txt"
pystage() {   # label log cmd...
  local label="$1" log="$2"; shift 2
  echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $label start"
  ( py_env; CMD=("$@"); CMD[0]="$PY"; echo "+ $(printf '%q ' "${CMD[@]}")"; "${CMD[@]}" 2>&1 | tee "$log"; exit "${PIPESTATUS[0]}" )
  local rc=$?; echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $label exit=$rc"; return $rc
}
# stage 2: trace (resume: a finished trace has json/meta.json; an unfinished one is moved aside, never deleted)
if [ -f "$OUT2/json/meta.json" ]; then RC2=done
else
  if [ -e "$OUT2" ]; then mv "$OUT2" "$OUT2.incomplete_${JOB_ID}" || die "cannot move the unfinished trace aside"; echo "trace    : unfinished $OUT2 moved to $OUT2.incomplete_${JOB_ID}"; fi
  mkdir -p "$OUT2/log"; cp -f "$TCELLS" "$OUT2/log/trace_cells_${JOB_ID}.json"
  pystage "2 (trace)" "$OUT2/log/trace_cells_${JOB_ID}.log" "${CMD2[@]}"; RC2=$?
fi
# stage 3: replay (only on a good trace; resume: replay/meta.json)
case "$RC2" in
  0|done) if [ "$RC2" = done ] && [ -f "$OUT3/meta.json" ]; then RC3=done
          else mkdir -p "$OUT3"; pystage "3 (replay)" "$CAMP/log/replay_${JOB_ID}.log" "${CMD3[@]}"; RC3=$?; fi ;;
  *) RC3=skip ;;
esac
# stage 1: full-T inline (resume: evaluate skips the (arm, label) rows already in the CSV)
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 1 (full-T) start$([ "$RESUME" = 1 ] && echo " (resume: $(cat "$OUT1"/csv/rows_*.csv 2>/dev/null | grep -c . ) csv lines present)")"
echo "+ $(printf '%q ' "${CMD1[@]}")"
VENV="$VENV" "${CMD1[@]}"; RC1=$?
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 1 (full-T) exit=$RC1"
case "$RC1" in
  0|4|5) pystage "1b (verify)" "$CAMP/log/verify_${JOB_ID}.log" "${CMD1V[@]}"; RC1V=$?
         if [ "$RC1V" = 0 ]; then
           pystage "4 (breakdown)" "$CAMP/log/cost_convention_breakdown_${JOB_ID}.log" "${CMD4[@]}"; RC4=$?
           mkdir -p "$OUT5"; pystage "5 (plots)" "$CAMP/log/main_plots_${JOB_ID}.log" "${CMD5[@]}"; RC5=$?
         else RC4=skip; RC5=skip; fi ;;
  *) RC1V=skip; RC4=skip; RC5=skip ;;
esac

st() { case "$1" in 0) echo OK ;; done) echo "DONE-EARLIER (kept)" ;; skip) echo "SKIPPED (an earlier stage failed)" ;; *) echo "FAILED (rc $1)" ;; esac; }
case "$RC1" in 4) S1="PARTIAL (rc 4: compare ran on incomplete comparators)" ;; 5) S1="PARTIAL (rc 5: a stage skipped for a missing input)" ;; *) S1="$(st "$RC1")" ;; esac
NROWS="$(cat "$OUT1"/csv/rows_*.csv 2>/dev/null | grep -vc '^label,')"
echo "=================================================================="
echo "SUMMARY job $JOB_ID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "  stage 2 trace       : $(st "$RC2")   -> $OUT2/"
echo "  stage 3 replay      : $(st "$RC3")   -> $OUT3/"
echo "  stage 1 full-T      : $S1   -> $OUT1/  ($NROWS row lines, $NA arms, scope $SCOPE)"
echo "  stage 1b verify     : $(st "$RC1V")   (every row on $REQ_CONV)"
echo "  stage 4 breakdown   : $(st "$RC4")   -> $OUT4"
echo "  stage 5 plots       : $(st "$RC5")   -> $OUT5/"
echo "  resume              : the same qsub line continues this campaign (identity $IDF)"
echo "=================================================================="
for r in "$RC2" "$RC3" "$RC1V" "$RC4" "$RC5"; do case "$r" in 0|done) ;; *) exit 1 ;; esac; done
case "$RC1" in 0|4|5) exit 0 ;; *) exit 1 ;; esac
