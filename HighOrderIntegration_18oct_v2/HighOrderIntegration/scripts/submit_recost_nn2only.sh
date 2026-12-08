#!/bin/bash
#$ -S /bin/bash
#$ -N recost_nn2only
#$ -q ib.q
#$ -pe smp 4
#$ -cwd
#$ -V
#$ -j y
# scripts/submit_recost_nn2only.sh -- ONE mseas SGE job (Sanaa, 23 Oct): re-price the 3510 stage-1 rows of job 1903709 (NN2-only
# full-T) under nofeat_nobk_arith_v1 from their ledger sidecars, then the stage-1 tables + plots and the stage-4 breakdown. NO
# simulation, no timing, no price table touched. Job 1903709 ran with a stale benchmark/group.py (0c39176f): its rows are on
# ledger_v1 pricing; the counts (scheme code a6e9ef8c) are valid, only the pricing is redone.
# Submit from the bundle root (bash or csh, the same line):      qsub scripts/submit_recost_nn2only.sh
# Print the plan + run the guards only (nothing runs):           bash scripts/submit_recost_nn2only.sh --dry-run
# Queue ib.q, -pe smp 4, qg-env venv; never ibamd.q, never h_vmem. SGE log: recost_nn2only.o<JOB_ID> in the bundle root.
#
# GUARDS (job and dry run; any failure = exit 2 before anything runs; never a warning):
#   every file of scripts/recost_nn2only_manifest.sha256 (every .py of the bundle package + the full-T script) matches its
#   sha256 (sha256sum -c); sha256 of benchmark/group.py == GROUP_SHA (a6e9ef8c, LF) and of benchmark/ledger.py == LEDGER_SHA (a6e9ef8c, LF);
#   python -c 'group.COST_CONVENTION' prints exactly nofeat_nobk_arith_v1 (import failure = exit 2);
#   the source rows folder holds 8 rows files, the new folder holds no rows file.
# Stage A (recost): benchmark/recost_rows.py --src OLD --dst NEW --price-dir PRICES --expect-rows 3510: every row re-priced by
#   group.ledger_cost_fields from its sidecar counts; hard checks: price-table sha unchanged, identity old Cmeas = new Cmeas +
#   C_feat_excluded + C_bookkeeping_excluded + (C_nn_timed - C_nn_arith), an independent re-computation of every Cmeas, every
#   row on the convention. The bk kind split (C_bk_est/secant/guess/tests) is NaN (the old sidecars do not carry it).
# Stage B (tables + plots): the full-T script --stage plots (summarize / compare / figure only, from the NEW rows) for the 8
#   (group, M) cells T1hiM, T5hiM x M 512/1024/2048 + T1, T5 at 256. Exit 4 = compare ran on incomplete comparators (expected:
#   EXPRB43 and ARK3-NI cells that failed pricing in the comparator job) = PARTIAL.
# Stage C (verify): every row of NEW/csv/rows_*.csv on nofeat_nobk_arith_v1 (recost_rows --verify-only).
# Stage D (stage-4 breakdown): cost_convention_breakdown --bk-parts-optional -> NEW/csv/cost_convention_breakdown.csv (+ .md).
# Old outputs (OLD folder) are only read. Exit 0 all OK; 1 a stage FAILED; 2 a guard refused.
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
SRC_TAG=NN2only_nobk_20261022
TAG=NN2only_nobk_recost_20261023
REQ_CONV=nofeat_nobk_arith_v1
GROUP_SHA=5ce9dec66d467a5a7a69cf53a406ef5a643246f84eea7f8b1e5ad6e8e99526bf
LEDGER_SHA=33694ad0fe5d1b737b298e95ae2b4fadd099204e98c024d17be28c572e66f9d9
EXPECT_ROWS=3510
MANIFEST_REL=scripts/recost_nn2only_manifest.sha256
DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '10,31p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (only --dry-run)" >&2; exit 2 ;;
  esac
done
if [ "$DRY_RUN" = 1 ]; then
  BUNDLE="$(cd "$(dirname "$0")/.." && pwd)"
else
  [ -n "${JOB_ID:-}" ] || { echo "ERROR: this is a job script. Submit it from the bundle root:  qsub scripts/submit_recost_nn2only.sh   (or --dry-run)" >&2; exit 2; }
  BUNDLE="${SGE_O_WORKDIR:-$PWD}"
fi
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
NS="${NSLOTS:-4}"
FULLT="$BUNDLE/scripts/submit_${RUN}_fullT.sh"
MANIFEST="$BUNDLE/$MANIFEST_REL"
FCELLS="$BUNDLE/HighOrderIntegration/benchmark/fullT_cells_20261022.json"
SRC="$BUNDLE/data/comparators/testing/${RUN}_$SRC_TAG"
OUT="$BUNDLE/data/comparators/testing/${RUN}_$TAG"
PRICES="$BUNDLE/data/comparators/testing/$RUN/prices"
# the stage-1 arms of job 1903709 (submit_nn2only_trace.sh ARMS1, verbatim: the plots name the same arms)
ARMS1='base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3;N2loop=rHEM3-base:pass_net=n2_v3_loop1;N2drop=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr;N2loopdrop=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr;N2_Drate=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate;N2loop_Drate=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate;N2_Drate_pre=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate,pass_prestop=base;N2loop_Drate_pre=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_prestop=base;N2gate05=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.05;N2gate10=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.1;N2gate20=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.2;N2loopgate10=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr,pass_gate=0.1;N2_q0=rHEM3-base:pass_net=n2_v3,pass0_q=train;N2loop_q0=rHEM3-base:pass_net=n2_v3_loop1,pass0_q=train'
TAG_PY='from HighOrderIntegration.benchmark import group as G; print(G.COST_CONVENTION)'

CMDA=(python -m HighOrderIntegration.benchmark.recost_rows --src "$SRC" --dst "$OUT" --price-dir "$PRICES" --expect-rows "$EXPECT_ROWS")
CMDB=(bash "$FULLT" --inline --run-tag "$TAG" --arms "$ARMS1" --loop-net none --stage plots
      --M 512,1024,2048 --groups T1hiM,T5hiM --allow-resolution-check-256 --cells "$FCELLS" --slots "$NS" --price-dir "$PRICES")
CMDC=(python -m HighOrderIntegration.benchmark.recost_rows --dst "$OUT" --verify-only)
OUT4="$OUT/csv/cost_convention_breakdown.csv"
CMDD=(python -m HighOrderIntegration.benchmark.cost_convention_breakdown --rows "$OUT/csv" --out "$OUT4" --bk-parts-optional)

die() { echo "ERROR: $*" >&2; exit 2; }
# ------------------------------------------------------------------ guards (hard: exit 2, never a warning)
miss=""
for f in "$FULLT" "$FCELLS" "$BUNDLE/HighOrderIntegration/benchmark/group.py" "$BUNDLE/HighOrderIntegration/benchmark/ledger.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/recost_rows.py" "$BUNDLE/HighOrderIntegration/benchmark/cost_convention_breakdown.py"; do
  [ -f "$f" ] || miss="$miss $f"
done
[ "$DRY_RUN" = 1 ] || [ -f "$BUNDLE/scripts/env.sh" ] || miss="$miss $BUNDLE/scripts/env.sh"
for n in n2_v3 n2_v3_loop1; do [ -f "$BUNDLE/models/$n/manifest.json" ] || miss="$miss $BUNDLE/models/$n/manifest.json"; done
[ -z "$miss" ] || die "missing:$miss"
CR=$'\r'   # formed at top level (some bash builds drop a $'\r' written inside "$(...)"); grep -U keeps the CR
[ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
for f in "$0" "$BUNDLE/HighOrderIntegration/benchmark/recost_rows.py" "$BUNDLE/HighOrderIntegration/benchmark/cost_convention_breakdown.py" "$BUNDLE/HighOrderIntegration/benchmark/group.py"; do
  grep -qU "$CR" "$f" && die "CRLF line endings in $f (run: sed -i 's/\r\$//' $f)"
done
# per-file manifest (the bundle was MIXED in job 1903709: group.py 0c39176f, evaluate / cost / fullT_plots / main_plots_v3 of
# neither commit): EVERY .py of the bundle package + the full-T script must match MANIFEST byte for byte (sha256), else exit 2.
# DEPLOYED_COMMIT.txt is a label only; the manifest is the provenance.
[ -f "$MANIFEST" ] || die "per-file manifest $MANIFEST missing (unzip HOI_recost_20261023.zip first)"
grep -qU "$CR" "$MANIFEST" && die "CRLF line endings in $MANIFEST"
mbad="$(cd "$BUNDLE" && sha256sum -c "$MANIFEST" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "bundle files do not match $MANIFEST (stale or mixed deploy; nothing runs):
$mbad"
MN="$(grep -c . "$MANIFEST")"
gs="$(sha256sum "$BUNDLE/HighOrderIntegration/benchmark/group.py" | cut -c1-64)"
ls_="$(sha256sum "$BUNDLE/HighOrderIntegration/benchmark/ledger.py" | cut -c1-64)"
[ "$gs" = "$GROUP_SHA" ] || die "benchmark/group.py sha256 $gs != $GROUP_SHA (a6e9ef8c, LF): stale or edited cost code, nothing runs (job 1903709 ran on 3f85d041 = 0c39176f)"
[ "$ls_" = "$LEDGER_SHA" ] || die "benchmark/ledger.py sha256 $ls_ != $LEDGER_SHA (a6e9ef8c, LF): nothing runs"
nsrc="$(ls "$SRC"/csv/rows_*.csv 2>/dev/null | wc -l | tr -d ' ')"
[ "$nsrc" = 8 ] || die "$SRC/csv holds $nsrc rows_*.csv files, expected 8 (the 8 (group, M) cells of job 1903709)"
[ -z "$(ls "$OUT"/csv/rows_*.csv 2>/dev/null | head -1)" ] || die "$OUT/csv already holds rows files: a new tag is required, nothing is overwritten"
[ -d "$PRICES/csv" ] || die "price dir $PRICES/csv missing"

# the cost-convention tag, read from the code in the job's own environment: anything but exactly $REQ_CONV = exit 2
py_env() {   # the stage environment (subshell): env.sh (job) or the PATH python (dry run)
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
  if [ "$DRY_RUN" != 1 ]; then export VENV; source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1 || exit 2; fi
  cd "$BUNDLE" || exit 2
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  export HOI_MODELS="$BUNDLE/models" HOI_DATA="$BUNDLE/data/$RUN"
  PY="${PYTHON:-$VENV/bin/python}"; command -v "$PY" >/dev/null 2>&1 || PY="$(command -v python3 || command -v python)"
}
COST_TAG="$( (py_env; "$PY" -c "$TAG_PY") 2>/dev/null | tail -1 | tr -d '\r')"
[ "$COST_TAG" = "$REQ_CONV" ] || die "group.COST_CONVENTION read as '${COST_TAG:-<import failed>}', required '$REQ_CONV': nothing runs"

echo "=================================================================="
echo "recost_nn2only  (ONE job: ib.q, -pe smp $NS, qg-env; no ibamd.q, no h_vmem)"
echo "  bundle   : $BUNDLE"
echo "  guards   : manifest $MANIFEST_REL: $MN files OK; group.py sha256 $gs OK; ledger.py sha256 $ls_ OK; COST_CONVENTION = $COST_TAG OK"
echo "  source   : $SRC/csv ($nsrc rows files; read only)"
echo "  output   : $OUT/"
echo "  prices   : $PRICES (the original tables, read only)"
echo "  stage A  : recost $EXPECT_ROWS rows from json/ledger sidecars (group.ledger_cost_fields)"
echo "  stage B  : full-T --stage plots: summarize / compare / figure, 8 (group, M) cells"
echo "  stage C  : verify every output row on $REQ_CONV"
echo "  stage D  : stage-4 cost-convention breakdown -> $OUT4"
echo "=================================================================="
if [ "$DRY_RUN" = 1 ]; then
  echo "job-side commands (python = \$PYTHON of env.sh):"
  for c in A B C D; do eval "printf '  [%s] ' $c; printf '%q ' \"\${CMD$c[@]}\"; echo"; done
  echo "submit (from $BUNDLE):  qsub scripts/submit_recost_nn2only.sh"
  echo "(dry run: guards passed; nothing run, nothing submitted)"
  exit 0
fi

# ------------------------------------------------------------------ job side
cd "$BUNDLE" || die "cannot cd to $BUNDLE"
set +m 2>/dev/null
echo "start    : $(date -u '+%Y-%m-%dT%H:%M:%SZ') job ${JOB_ID} on $(hostname) NSLOTS=${NSLOTS:-unset}"
echo "script   : sha256 $(sha256sum "$0" | cut -c1-64) $0 (spooled copy)"
[ -f "$BUNDLE/DEPLOYED_COMMIT.txt" ] && echo "deployed : $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt") (label only; provenance = the per-file manifest)"
mkdir -p "$OUT/log" "$OUT/json"
# provenance stamp: the per-file sha256 of every manifest file AS RUN (re-read now, after the guard)
( cd "$BUNDLE" && sha256sum $(awk '{print $2}' "$MANIFEST") ) > "$OUT/json/bundle_sha256_${JOB_ID}.txt" || die "provenance stamp failed"
cmp -s <(awk '{print $1}' "$MANIFEST") <(awk '{print $1}' "$OUT/json/bundle_sha256_${JOB_ID}.txt") || die "bundle changed between the guard and the stamp"
echo "stamp    : $MN per-file sha256 -> $OUT/json/bundle_sha256_${JOB_ID}.txt (= $MANIFEST_REL)"
LOGA="$OUT/log/recost_rows_${JOB_ID}.log"
pystage() {   # label log cmd...
  local label="$1" log="$2"; shift 2
  echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $label start"
  ( py_env; CMD=("$@"); CMD[0]="$PY"; echo "+ $(printf '%q ' "${CMD[@]}")"; "${CMD[@]}" 2>&1 | tee "$log"; exit "${PIPESTATUS[0]}" )
  local rc=$?; echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $label exit=$rc"; return $rc
}
pystage A "$LOGA" "${CMDA[@]}"; RCA=$?
if [ "$RCA" = 0 ]; then
  echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage B (full-T plots) start"
  echo "+ $(printf '%q ' "${CMDB[@]}")"
  VENV="$VENV" "${CMDB[@]}"; RCB=$?
  echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage B (full-T plots) exit=$RCB"
  pystage C "$OUT/log/verify_${JOB_ID}.log" "${CMDC[@]}"; RCC=$?
  if [ "$RCC" = 0 ]; then pystage D "$OUT/log/cost_convention_breakdown_${JOB_ID}.log" "${CMDD[@]}"; RCD=$?; else RCD=skip; fi
else RCB=skip; RCC=skip; RCD=skip; fi

st() { case "$1" in 0) echo OK ;; skip) echo "SKIPPED (an earlier stage failed)" ;; *) echo "FAILED (rc $1)" ;; esac; }
case "$RCB" in 4) SB="PARTIAL (rc 4: compare ran on incomplete comparators)" ;; 5) SB="PARTIAL (rc 5: a stage skipped for a missing input)" ;; *) SB="$(st "$RCB")" ;; esac
echo "=================================================================="
echo "SUMMARY job $JOB_ID  $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "  stage A recost        : $(st "$RCA")   -> $OUT/csv/rows_*.csv, $OUT/json/recost_check.json"
echo "  stage B tables+plots  : $SB   -> $OUT/{csv,png,pdf,cost_v1}/"
echo "  stage C verify        : $(st "$RCC")   (every row on $REQ_CONV)"
echo "  stage D breakdown     : $(st "$RCD")   -> $OUT4"
echo "  cost convention       : $COST_TAG (group.py $gs)"
echo "=================================================================="
case "$RCA $RCC $RCD" in *[1-9]*|*skip*) exit 1 ;; esac
case "$RCB" in 0|4|5) exit 0 ;; *) exit 1 ;; esac
