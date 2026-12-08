#!/bin/bash
#$ -S /bin/bash
#$ -N nn2only_trace
#$ -q ib.q
#$ -pe smp 24
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_nn2only_trace.sh -- ONE mseas SGE job (Sanaa, 22 Oct): the NN2-only full-T runs + the per-pass stop/fallback trace.
# Submit from the bundle root (bash or csh, the same line):      qsub scripts/submit_nn2only_trace.sh
# Print the commands only (nothing runs, nothing is submitted):  bash scripts/submit_nn2only_trace.sh --dry-run
# Queue ib.q, -pe smp 24, qg-env venv (the conventions of the full-T job 1903679); never ibamd.q, never h_vmem.
# SGE log: nn2only_trace.o<JOB_ID> in the bundle root (-cwd, -j y; no -o, so no folder has to exist before the qsub).
#
# Stage 1 (full-T, full T): every arm of ARMS1 (set at the top: the 15 NN2-only arms of TRACE_ARMS, ALL run fresh in this job,
#   no NN3 anywhere), over the TEST groups and M of job 1903679:
#   T1hiM, T5hiM at M = 512, 1024, 2048, plus T1 and T5 at M = 256 (--allow-resolution-check-256); NO val; REDUCED to the cells of
#   benchmark/fullT_cells_20261022.json (--cells: one setting per group x family x M with ALL its Nt rungs + the flagged and trace-gap settings). Runs the full-T script's own
#   job side in this job (--inline: no second qsub). NO seeded rows (Sanaa 22 Oct: bookkeeping is excluded via ledger tags set
#   at run time; the 1903679 base ledgers cannot be split, so base is re-run). Stage 1 refuses to start when the tagged rows
#   folder already holds rows (evaluate would skip those (arm, label) rows and reuse them). No price measurement (--stage eval;
#   the coverage preflight still checks every key first).
#   Price dir: the ORIGINAL shared tables (no price is re-timed). Cost convention nofeat_nobk_arith_v1 (Sanaa 22 Oct, in
#   group.ledger_cost_fields): feature-build cost excluded, the NN2 forward priced at pure arithmetic cost (72 M MACs x the table's
#   marginal per-point axpy price). Every stage-1 row is labelled price_dir + price_status=original; the summary checks the tag.
#   Results: data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only_nobk_20261022/{csv,png,pdf,json,log}/
#   Exit codes of the full-T script: 0 ok; 4 or 5 partial (comparators incomplete / an input missing); anything else failed.
# Stage 2 (trace): a re-run of 22 cells (HighOrderIntegration/benchmark/trace_cells_20261022.json: every test cell where NE or
#   NEloop has more or fewer fallbacks than base (20), plus 2 easy cells where NN2 only adds passes) with per-pass tracing ON,
#   every arm of TRACE_ARMS (set at the top; NN2 only, no NN3): base, N2, N2loop, drop-c (pass_stop=drop_corr), corrected rate
#   (pass_stop=corrected_rate, also with pass_prestop=base), gated net (pass_gate), pass-0 q = train (pass0_q=train).
#   Results: data/comparators/testing/stop_trace/Step1_NoML_Step2_NNcorrection_Step3_NNest/NN2only_nobk_20261022/
#   Exit codes of trace-cells: 0 ok; 3 trace-on differs from trace-off (failed); 2 a cell or arm failed.
# Stage 3 (replay, seconds): benchmark/replay_stop_rules.py over the stage-2 output (pure reduction, numpy only): every stop
#   rule replayed on every arm; the arm's own rule must reproduce its actual stops. Runs ONLY when stage 2 is OK.
#   Results: <stage-2 dir>/replay/   Exit codes: 0 ok; 3 the actual rule does not reproduce the actual stops; 2 no/empty/
#   unrecognised trace (missing columns, empty consistency set, an arm whose stop rule is unknown).
# Stage 4 (cost-convention breakdown, seconds): benchmark/cost_convention_breakdown.py over the stage-1 rows (pure reduction:
#   per arm x family x M the median arm/base cost ratio under each convention change, one at a time) -> <stage-1>/csv/
#   cost_convention_breakdown.csv. Runs ONLY when stage 1 is OK or PARTIAL. Exit codes: 0 ok; 2 no rows / no paired cell;
#   3 a row of another cost convention or with a missing column.
# Order inside the job: stage 2 (trace), stage 3 (replay), stage 1 (full-T, long), then stage 4, so a long or stuck
# full-T cannot hold back the trace. The job prints OK / PARTIAL / FAILED / SKIPPED per stage and exits 1 when any stage FAILED,
# else 0.
# (no set -u: env.sh is sourced in the job)
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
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
  # SGE runs a spooled copy of this file: the bundle is the submit directory (-cwd)
  [ -n "${JOB_ID:-}" ] || { echo "ERROR: this is a job script. Submit it from the bundle root:  qsub scripts/submit_nn2only_trace.sh   (or --dry-run)" >&2; exit 2; }
  BUNDLE="${SGE_O_WORKDIR:-$PWD}"
fi
FULLT="$BUNDLE/scripts/submit_${RUN}_fullT.sh"
CELLS_REL="HighOrderIntegration/benchmark/trace_cells_20261022.json"
CELLS="$BUNDLE/$CELLS_REL"
# stage 1 (Sanaa 22 Oct, TEST ONLY, reduced): ONE case per (family, M, N_t) + the fallback / high-q / trace-gap cells, every arm
FCELLS="$BUNDLE/HighOrderIntegration/benchmark/fullT_cells_20261022.json"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
NS="${NSLOTS:-24}"

# ------------------------------------------------------------------ the arms
# Sanaa 22 Oct: NO NN3 in any arm of this job (NN2 only): every arm is rHEM3-base (exact step 3), with or without the pass net.
# stage 2 (trace): the 15 arms; drop c_k at stop (pass_stop=drop_corr), corrected rate on Phi^ (pass_stop=corrected_rate),
# with the base test first (pass_prestop=base), gated net (pass_gate, with drop_corr), first-pass rate as in training (pass0_q=train)
TRACE_ARMS='base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3;N2loop=rHEM3-base:pass_net=n2_v3_loop1;N2drop=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr;N2loopdrop=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr;N2-Drate=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate;N2loop-Drate=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate;N2-Drate-pre=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate,pass_prestop=base;N2loop-Drate-pre=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_prestop=base;N2gate05=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.05;N2gate10=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.1;N2gate20=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.2;N2loopgate10=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr,pass_gate=0.1;N2-q0=rHEM3-base:pass_net=n2_v3,pass0_q=train;N2loop-q0=rHEM3-base:pass_net=n2_v3_loop1,pass0_q=train'
# stage 1 (full-T): the same 15 arms, every one run fresh (no seeded rows)
# stage-1 arm keys use '_' not '-': the fullT script accepts only [A-Za-z0-9_] keys (job 1903708 stage 1 died on 'N2-Drate')
ARMS1='base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3;N2loop=rHEM3-base:pass_net=n2_v3_loop1;N2drop=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr;N2loopdrop=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr;N2_Drate=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate;N2loop_Drate=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate;N2_Drate_pre=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate,pass_prestop=base;N2loop_Drate_pre=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_prestop=base;N2gate05=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.05;N2gate10=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.1;N2gate20=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.2;N2loopgate10=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr,pass_gate=0.1;N2_q0=rHEM3-base:pass_net=n2_v3,pass0_q=train;N2loop_q0=rHEM3-base:pass_net=n2_v3_loop1,pass0_q=train'
# prices: the ORIGINAL shared tables (read only); no re-timing stage (Sanaa 22 Oct: features excluded, NN2 forward = arithmetic cost)
# the cost-convention tag is NOT written here: it is read at run time from the code (group.COST_CONVENTION) in the stage-1
# environment, so the check can never drift from what group.ledger_cost_fields writes; import failure -> NOT VERIFIED
TAG_PY='from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)'
COST_TAG=''
COST_CONVENTION='features and bookkeeping excluded, NN2 forward at arithmetic cost (group.ledger_cost_fields)'
PRICES_OLD_DIR="$BUNDLE/data/comparators/testing/$RUN/prices"
PRICE_USE="$PRICES_OLD_DIR"; PRICE_STATUS=original

TAG=NN2only_nobk_20261022      # NEW tag (22 Oct, bookkeeping excluded): nothing of an earlier run is reused
OUT1="$BUNDLE/data/comparators/testing/${RUN}_$TAG"
OUT2="$BUNDLE/data/comparators/testing/stop_trace/$RUN/$TAG"
OUT3="$OUT2/replay"

# ------------------------------------------------------------------ the commands
CMD1=(bash "$FULLT" --inline --run-tag "$TAG" --arms "$ARMS1" --loop-net none --stage eval --force
      --M 512,1024,2048 --groups T1hiM,T5hiM --allow-resolution-check-256 --cells "$FCELLS" --slots "$NS")
CMD2=(python -m HighOrderIntegration.ml.validation.fullT trace-cells --arms "$TRACE_ARMS" --cells "$CELLS_REL" --out "$OUT2" --workers "$NS")
OUT4="$OUT1/csv/cost_convention_breakdown.csv"
CMD4=(python -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$OUT1/csv" --out "$OUT4")
CMD3=(python -m HighOrderIntegration.benchmark.replay_stop_rules --trace "$OUT2" --out "$OUT3")

# missing inputs: fatal before anything runs (job and dry run)
miss=""
for f in "$FULLT" "$CELLS" "$FCELLS" "$BUNDLE/HighOrderIntegration/ml/validation/fullT.py" "$BUNDLE/HighOrderIntegration/benchmark/replay_stop_rules.py" "$BUNDLE/HighOrderIntegration/benchmark/cost_convention_breakdown.py"; do [ -f "$f" ] || miss="$miss $f"; done
grep -q "pass0_q" "$BUNDLE/HighOrderIntegration/integrators/sanaa/rhem3.py" 2>/dev/null || miss="$miss rhem3.py:pass0_q(option-not-implemented)"
[ "$DRY_RUN" = 1 ] || [ -f "$BUNDLE/scripts/env.sh" ] || miss="$miss $BUNDLE/scripts/env.sh"
for n in n2_v3 n2_v3_loop1; do [ -d "$BUNDLE/models/$n" ] || miss="$miss $BUNDLE/models/$n/"; done
NCELLS="$(grep -c '"label"' "$CELLS" 2>/dev/null || echo 0)"

echo "=================================================================="
echo "nn2only_trace  (ONE job: ib.q, -pe smp 24, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle  : $BUNDLE"
echo "  venv    : $VENV"
echo "  slots   : $NS"
NFC="$(grep -c '"label"' "$FCELLS" 2>/dev/null || echo 0)"; NA1="$(echo "$ARMS1" | tr ';' '
' | grep -c .)"
echo "  stage 1 : full-T NN2 only, TEST groups only (T1hiM, T5hiM at M 512/1024/2048 + T1, T5 at 256; no val) -> $OUT1/"
echo "            cells: $NFC (reduced: one setting per group x family x M, all Nt rungs) x $NA1 arms = $((NFC * NA1)) stage-1 runs"
echo "  prices  : the original tables $PRICES_OLD_DIR (no re-timing stage)"
echo "  costs   : $COST_CONVENTION; tag read at run time: python -c \"$TAG_PY\" (here: $(cd "$BUNDLE" && python -c "$TAG_PY" 2>/dev/null || echo 'import failed'))"
echo "  seeded  : no seeded rows: all arms run in this job"
echo "  stage 2 : trace, $NCELLS cells ($CELLS_REL) -> $OUT2/"
echo "  stage 3 : replay of the stop rules over stage 2 (only if stage 2 OK) -> $OUT3/"
echo "  stage 4 : cost-convention breakdown over the stage-1 rows (only if stage 1 OK or PARTIAL) -> $OUT4"
echo "  arms    : trace $(echo "$TRACE_ARMS" | tr ';' '\n' | grep -c .), full-T $(echo "$ARMS1" | tr ';' '\n' | grep -c .)"
echo "  order   : stage 2, stage 3, stage 1 (long), then stage 4; stage 1 runs whatever stages 2-3 did"
echo "=================================================================="
if [ -n "$miss" ]; then
  [ "$DRY_RUN" = 1 ] || { echo "ERROR: missing:$miss" >&2; exit 2; }
  echo "WARNING: missing here:$miss (the job refuses to start without them)"
fi
CR=$'\r'
if grep -qU "$CR" "$0" || grep -qU "$CR" "$CELLS" || grep -qU "$CR" "$FCELLS"; then echo "ERROR: CRLF line endings in $0, $CELLS or $FCELLS (run: sed -i 's/\r\$//' <file>)" >&2; exit 2; fi

if [ "$DRY_RUN" = 1 ]; then
  echo "SGE log : $BUNDLE/nn2only_trace.o<JOB_ID> (-cwd -j y)"
  echo "submit (from $BUNDLE):  qsub scripts/submit_nn2only_trace.sh"
  echo "job-side commands (pool = \$NSLOTS, here $NS):"
  echo "  [stage 2, trace] (env: unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP;"
  echo "                   source scripts/env.sh; OMP/MKL/OPENBLAS_NUM_THREADS=1 HOI_REF_NOBUILD=1 HOI_MODELS=$BUNDLE/models HOI_DATA=$BUNDLE/data/$RUN; python = \$PYTHON of env.sh)"
  printf '    '; printf '%q ' "${CMD2[@]}"; echo
  echo "  [stage 3, replay] (only if stage 2 OK; same env as stage 2)"
  printf '    '; printf '%q ' "${CMD3[@]}"; echo
  echo "  [stage 1, full-T]"
  printf '    '; printf '%q ' "${CMD1[@]}"; printf -- '--price-dir %q' "$PRICE_USE"; echo
  echo "  [stage 4, cost breakdown] (only if stage 1 OK or PARTIAL; same env as stage 2)"
  printf '    '; printf '%q ' "${CMD4[@]}"; echo
  echo "(dry run: nothing run, nothing submitted)"
  exit 0
fi

# ------------------------------------------------------------------ job side
cd "$BUNDLE" || { echo "ERROR: cannot cd to $BUNDLE" >&2; exit 2; }
set +m 2>/dev/null   # the mseas login profile turns job control on in the SGE login shell
echo "start   : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job ${JOB_ID} on $(hostname) NSLOTS=${NSLOTS:-unset}"
echo "script  : sha256 $(sha256sum "$0" | cut -c1-64) $0 (spooled copy)"
[ -f "$BUNDLE/DEPLOYED_COMMIT.txt" ] && echo "deployed: $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
[ "${SKIP_TRACE:-0}" = 1 ] || [ ! -e "$OUT2/csv/passes.csv" ] || { echo "ERROR: $OUT2 already holds a trace (csv/passes.csv): a new tag is required, nothing is overwritten" >&2; exit 2; }
[ "${SKIP_TRACE:-0}" = 1 ] && echo "SKIP_TRACE=1: stages 2 and 3 are skipped (trace + replay already in $OUT2)"
mkdir -p "$OUT2/log"
cp -f "$CELLS" "$OUT2/log/trace_cells_${JOB_ID}.json"

CMD1+=(--price-dir "$PRICE_USE")

# stage 2: trace (in a subshell: env.sh and the exports do not leak into stage 1, which sets up its own environment)
if [ "${SKIP_TRACE:-0}" = 1 ]; then RC2=skip; RC3=skip; else
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 2 (trace) start"
(
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
  export VENV
  source "$BUNDLE/scripts/env.sh" || exit 2      # cd to the bundle, HOI_* paths, venv, $PYTHON
  cd "$BUNDLE" || exit 2
  unset HOI_REF_INLINE; export HOI_REF_NOBUILD=1
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  export HOI_MODELS="$BUNDLE/models" HOI_DATA="$BUNDLE/data/$RUN"
  if [ -n "${TMPDIR:-}" ]; then export MPLCONFIGDIR="$TMPDIR/mpl"; else export MPLCONFIGDIR="$OUT2/log/mpl_cache_$JOB_ID"; fi
  mkdir -p "$MPLCONFIGDIR"
  PY="${PYTHON:-$VENV/bin/python}"
  CMD2[0]="$PY"
  echo "+ $(printf '%q ' "${CMD2[@]}")"
  "${CMD2[@]}" 2>&1 | tee "$OUT2/log/trace_cells_${JOB_ID}.log"
  exit "${PIPESTATUS[0]}"
)
RC2=$?
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 2 (trace) exit=$RC2"

# stage 3: replay of the stop rules over the stage-2 output (only when stage 2 is OK; same env as stage 2, own subshell)
if [ "$RC2" = 0 ]; then
  echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 3 (replay) start"
  (
    export VENV
    source "$BUNDLE/scripts/env.sh" || exit 2
    cd "$BUNDLE" || exit 2
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
    PY="${PYTHON:-$VENV/bin/python}"
    CMD3[0]="$PY"
    mkdir -p "$OUT3"
    echo "+ $(printf '%q ' "${CMD3[@]}")"
    "${CMD3[@]}" 2>&1 | tee "$OUT2/log/replay_${JOB_ID}.log"
    exit "${PIPESTATUS[0]}"
  )
  RC3=$?
  echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 3 (replay) exit=$RC3"
else RC3=skip; echo "---------------- stage 3 (replay) SKIPPED: stage 2 not OK (rc $RC2)"; fi
fi   # SKIP_TRACE

# stage 1: full-T, the full-T script's own job side (--inline, no qsub)
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 1 (full-T NN2 only) start"
COST_TAG="$( (unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
               export VENV; source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1 || exit 2; cd "$BUNDLE" || exit 2
               export HOI_MODELS="$BUNDLE/models" HOI_DATA="$BUNDLE/data/$RUN"; "${PYTHON:-$VENV/bin/python}" -c "$TAG_PY") 2>"$OUT2/log/cost_tag_${JOB_ID}.err" | tail -1)"
[[ "$COST_TAG" =~ ^[A-Za-z0-9_]+$ ]] || COST_TAG=''
echo "cost tag : ${COST_TAG:-NOT READ (group.COST_CONVENTION import failed): the convention check will say NOT VERIFIED}"
STALE="$(ls "$OUT1"/csv/rows_*.csv 2>/dev/null | head -3 | tr '
' ' ')"
if [ "$COST_TAG" != nofeat_nobk_arith_v1 ]; then     # hard fail (incident 23 Oct, job 1903709): never price rows on unverified cost code
  echo "FAILED stage 1: group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required nofeat_nobk_arith_v1 (stale benchmark/group.py?): nothing run"
  RC1=7
elif [ -n "$STALE" ]; then
  echo "FAILED stage 1: $OUT1/csv already holds rows files ($STALE...): evaluate would reuse those rows instead of running the arms fresh; move the folder aside first"
  RC1=6
else
  echo "+ $(printf '%q ' "${CMD1[@]}")"
  VENV="$VENV" "${CMD1[@]}"
  RC1=$?
fi
echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 1 (full-T NN2 only) exit=$RC1"
# every stage-1 row is labelled with the price dir its costs use (price_status original); rows already carrying
# price_dir keep theirs. Values untouched; written atomically.
"${PYTHON:-$VENV/bin/python}" - "$OUT1/csv" "$PRICE_USE" "$PRICE_STATUS" "${COST_TAG:-<unknown>}" <<'PY' || echo "WARNING: price-dir labelling of the stage-1 rows failed"
import csv, os, re, sys
d, pdir, st, tag = sys.argv[1:5]; n = 0
for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
    if not re.match(r'^rows_.*\.csv$', fn): continue
    p = os.path.join(d, fn)
    with open(p, newline='') as fh: r = csv.DictReader(fh); hdr = list(r.fieldnames or []); rows = list(r)
    for x in rows:
        if not x.get('price_dir'): x['price_dir'] = pdir
        x['price_status'] = st
    hdr += [k for k in ('price_dir', 'price_status') if k not in hdr]
    with open(p + '.tmp_label', 'w', newline='') as fh: w = csv.DictWriter(fh, fieldnames=hdr, restval=''); w.writeheader(); w.writerows(rows)
    os.replace(p + '.tmp_label', p); n += len(rows)
off = sum(1 for fn in sorted(os.listdir(d)) if re.match(r'^rows_.*\.csv$', fn) for x in csv.DictReader(open(os.path.join(d, fn), newline='')) if x.get('cost_convention') != tag)
print(f'price label: {n} stage-1 rows -> price_dir {pdir}, price_status {st}; rows NOT on cost_convention {tag}: {off}')
open(os.path.join(d, '..', 'json', 'cost_convention_check.txt'), 'w').write(f'{off}\n') if os.path.isdir(os.path.join(d, '..', 'json')) else None
PY
CONV_OFF="$(cat "$OUT1/json/cost_convention_check.txt" 2>/dev/null)"; [ -n "$COST_TAG" ] || CONV_OFF=""
case "$CONV_OFF" in 0) CONV_FLAG="" ;; '') CONV_FLAG=" -- NOT VERIFIED (${COST_TAG:+no convention check}${COST_TAG:-group.COST_CONVENTION could not be imported})" ;; *) CONV_FLAG=" -- WARNING: $CONV_OFF row(s) NOT on $COST_TAG" ;; esac

# stage 4: the cost-convention breakdown over the stage-1 rows (only when stage 1 is OK or PARTIAL: rc 0, 4, 5)
case "$RC1" in
  0|4|5)
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 4 (cost breakdown) start"
    (
      export VENV
      source "$BUNDLE/scripts/env.sh" || exit 2
      cd "$BUNDLE" || exit 2
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
      PY="${PYTHON:-$VENV/bin/python}"
      CMD4[0]="$PY"
      mkdir -p "$OUT1/log"
      echo "+ $(printf '%q ' "${CMD4[@]}")"
      "${CMD4[@]}" 2>&1 | tee "$OUT1/log/cost_convention_breakdown_${JOB_ID}.log"
      exit "${PIPESTATUS[0]}"
    )
    RC4=$?
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage 4 (cost breakdown) exit=$RC4" ;;
  *) RC4=skip; echo "---------------- stage 4 (cost breakdown) SKIPPED: stage 1 not OK / PARTIAL (rc $RC1)" ;;
esac

# ------------------------------------------------------------------ summary
case "$RC4" in
  skip) S4="SKIPPED (stage 1 not OK / PARTIAL)" ;;
  0) S4=OK ;;
  2) S4="FAILED (rc 2: no rows / no paired cell)" ;;
  3) S4="FAILED (rc 3: a row of another cost convention or with a missing column)" ;;
  *) S4="FAILED (rc $RC4)" ;;
esac
case "$RC1" in
  0) S1=OK ;;
  4) S1="PARTIAL (rc 4: compare ran on incomplete comparators)" ;;
  5) S1="PARTIAL (rc 5: a stage skipped for a missing input)" ;;
  6) S1="FAILED (rc 6: the tagged rows folder already held rows; nothing run)" ;;
  7) S1="FAILED (rc 7: cost convention not verified (group.COST_CONVENTION); nothing run)" ;;
  *) S1="FAILED (rc $RC1)" ;;
esac
case "$RC2" in
  skip) S2="SKIPPED (SKIP_TRACE=1: done in job 1903708)" ;;
  0) S2=OK ;;
  3) S2="FAILED (rc 3: trace-on results differ from trace-off)" ;;
  2) S2="FAILED (rc 2: a cell or arm failed)" ;;
  *) S2="FAILED (rc $RC2)" ;;
esac
SP="costs on the original prices $PRICE_USE"
case "$RC3" in
  skip) S3="SKIPPED (stage 2 not OK, or SKIP_TRACE=1)" ;;
  0) S3=OK ;;
  3) S3="FAILED (rc 3: the actual stop rule does not reproduce the actual stops)" ;;
  2) S3="FAILED (rc 2: empty / unrecognised trace or an arm with an unknown stop rule)" ;;
  *) S3="FAILED (rc $RC3)" ;;
esac
echo "=================================================================="
echo "SUMMARY job $JOB_ID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "  stage 2 trace           : $S2   -> $OUT2/"
echo "  stage 3 replay          : $S3   -> $OUT3/"
echo "  stage 1 full-T          : $S1   -> $OUT1/"
echo "                            cells: $NFC (reduced: one setting per group x family x M, all Nt rungs), $NA1 arms, $((NFC * NA1)) runs"
echo "                            no seeded rows: all arms run in this job; $SP"
echo "  stage 4 cost breakdown  : $S4   -> $OUT4"
echo "  cost convention         : $COST_CONVENTION, tag ${COST_TAG:-?}$CONV_FLAG"
echo "=================================================================="
case "$S1 $S2 $S3 $S4" in *FAILED*) exit 1 ;; esac
exit 0
