#!/bin/bash
#$ -S /bin/bash
# scripts/submit_comparators_missing_prices.sh -- cost lane fix (Sanaa 21 Oct): job 1903655 (submit_cost_v1_comparators_and_v2.sh)
# ended exit=1, 38 comparator pairs failed with PricingError (unpriced counted keys; T1hiM 20 = EXPRB43 F1 x4 physics x3 M +
# EXPRB43 F6 x2 x3 M + ARK3-NI F4 at M 1024, 2048; T5hiM 18 = EXPRB43 F5 M=512). ONE qsub, ONE qstat line: no array, no second
# job, no -hold_jid. One CPU job on ib.q holding N slots of one node (-pe smp N).
#   stage(-1) import gate (benchmark/import_gate.py; fatal in the job)
#   stage 0 prices  : ALONE, sequential, single thread, BEFORE any pool. The 18 shared tables F1..F6 x M 512/1024/2048 must all
#                     be present (a missing one fails: no table is created here); size + sha256 + a byte copy of every csv are
#                     recorded (json/provenance_prices.json); prices --append on each table (only the missing keys of
#                     wood_setup wood_apply dense_lu dense_solve gmres_small, protocol inherited from the table json); then
#                     `cmp -n <old size>` old copy vs new csv for all 18, the python prefix-sha256 / load check, the after-sha256,
#                     and the coverage check: every key a PricingError failure row names is now in its table. Any failure:
#                     no pool is started.
#   stage 1 runs    : 1a the not-done pair count of the plan must be --expect (38) unless --allow-count-mismatch, and the pair
#                     wall rule must be warmup1_median3 (comparators.TIMING_ENV); 1b comparators run --stage pool --pool N
#                     (done pairs skipped, references present kept; only the not-done pairs run). Rung rows a failed pair left
#                     (old rule warmup0_median1) are rerun: HOI_RERUN_MMIN=512 is set for the pool (only not-done pairs are
#                     tasks); --keep-rung-rows keeps them instead.
#   stage 2 summary : the comparator Cmeas / wall plots + tables of the groups only (recost_v2_fullT summary --comparators-only,
#                     into data/comparators/testing/cost_v1_comparators_and_v2/comparators/<group>/; v2 outputs untouched) and
#                     the wall-rule tally of the comparator rows. comparators_summary.csv / comparators_failures.csv are
#                     rewritten by `comparators run` itself. Cmeas + wall only (no C_1 / C_5 / costm).
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_comparators_missing_prices.sh --dry-run          # the ONE qsub line + the stage plan + estimate
#   bash scripts/submit_comparators_missing_prices.sh                    # submit (24 slots)
#   ... --nslots N               (default 24): -pe smp N and the pool size
#   ... --M 512,1024,2048        (default) pool M   --groups T1hiM,T5hiM   --schemes '<the 10 comparators>' (defaults)
#   ... --expect 38              not-done pairs required before the pool   --allow-count-mismatch   run anyway
#   ... --keep-rung-rows         do not rerun rung rows of the not-done pairs   --stage all|prices|runs|summary (default all)
#   ... --pe smp --queue ib.q (ibamd.q refused; no h_vmem)   VENV=<venv> (default /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env)
# Results: $BUNDLE/data/comparators/testing/comparators_missing_prices/{log,json}/  prices (appended in place):
#          $BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/prices/{csv,json}/
set -e
RUN=comparators_missing_prices
NAME="submit_${RUN}.sh"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
SELF="$BUNDLE/scripts/$NAME"
PRICEMOD="HighOrderIntegration.benchmark.prices"
GLUE="HighOrderIntegration.benchmark.missing_prices"
V2MOD="HighOrderIntegration.benchmark.recost_v2_fullT"
CMPMOD="HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators"
CMPRES="$BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest"
PRICE_DIR="$CMPRES/prices"
V1OUT="$BUNDLE/data/comparators/testing/cost_v1_comparators_and_v2"      # where job 1903655 writes the comparator plots
OUT="$BUNDLE/data/comparators/testing/$RUN"
LOGDIR="$OUT/log"
FAILED_JOB=1903655
TABLE_FAMILIES="F1 F2 F3 F4 F5 F6"; TABLE_MS="512 1024 2048"          # the 18 shared tables (fixed: never created here)
DEFAULT_GROUPS='T1hiM,T5hiM'
DEFAULT_SCHEMES='ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'
PYFILES="HighOrderIntegration/benchmark/missing_prices.py HighOrderIntegration/benchmark/prices.py HighOrderIntegration/benchmark/ledger.py
HighOrderIntegration/benchmark/group.py HighOrderIntegration/benchmark/nnpred_nnest_runs.py HighOrderIntegration/benchmark/recost_v2_fullT.py
HighOrderIntegration/benchmark/perf_plots.py HighOrderIntegration/benchmark/import_gate.py HighOrderIntegration/benchmark/instrument.py
HighOrderIntegration/benchmark/protocols.py HighOrderIntegration/benchmark/refcache.py HighOrderIntegration/paths.py
HighOrderIntegration/ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/comparators.py HighOrderIntegration/ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/evaluate.py
HighOrderIntegration/ml/training/splits.py HighOrderIntegration/integrators/registry.py HighOrderIntegration/integrators/base.py
HighOrderIntegration/integrators/competitors/exponential.py HighOrderIntegration/integrators/competitors/imex.py
HighOrderIntegration/integrators/linear/solvers.py HighOrderIntegration/integrators/linear/banded.py"

die() { echo "ERROR: $*" >&2; exit 2; }
# stage(-1) IMPORT GATE: every package module the job can reach (benchmark/import_gate.py MODULES), before any stage.
import_gate() {   # $1 python, $2 job|dry
  local py="$1" opt=""
  [ -f "$BUNDLE/HighOrderIntegration/benchmark/import_gate.py" ] || die "stage(-1) import gate: HighOrderIntegration/benchmark/import_gate.py is missing from $BUNDLE"
  [ "$2" = dry ] && opt="--torch-optional"
  echo "---------------- stage(-1) import gate: $py -m HighOrderIntegration.benchmark.import_gate $opt"
  ( cd "$BUNDLE" && HOI_PY_TARGET="${HOI_PY_TARGET:-3.11}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg "$py" -m HighOrderIntegration.benchmark.import_gate $opt ) \
    || die "stage(-1) import gate FAILED (the failing module is named above): no stage is started"
}
gate_python() {   # dry run: the venv python, else the first working python here (with a warning)
  local c
  for c in "$VENV/bin/python3" "$VENV/bin/python"; do [ -x "$c" ] && { echo "$c"; return 0; }; done
  for c in "${PYTHON:-}" python3 python; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1 && {
      echo "WARNING: venv python not found under '$VENV': the import gate runs with $(command -v "$c") (dry run only)" >&2; echo "$c"; return 0; }
  done
  return 1
}
enc() { printf '%s' "$1" | od -An -v -tx1 | tr -d ' \n'; }
dec() { local h="$1" out="" c i; for ((i = 0; i < ${#h}; i += 2)); do printf -v c '%b' "\\x${h:i:2}"; out="$out$c"; done; printf '%s' "$out"; }
# >>> stage watchdog (hang fix, 22 Oct; detach fix, 23 Oct; the SAME text in submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh,
# submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_comparators.sh and submit_comparators_missing_prices.sh; tests/test_stage_watchdog.py
# checks the three copies are identical). Job 1903677 hung in stage 0 (prices) in uninterruptible sleep on /gdata: no output, no
# exit, the job waited forever. run_watched_stage <label> <cmd> runs <cmd> (bash syntax, as eval would) and returns its exit code,
# or 124 after killing it when the SGE job log ($SGE_STDOUT_PATH, the -o file) has not changed for longer than the limit:
#   HOI_STAGE_SILENCE_MIN  minutes (default 30)      HOI_STAGE_SILENCE_S  seconds, overrides the minutes (tests)
#   HOI_WATCHDOG_POLL_S    seconds between two log checks (default 30)
# The command runs in its own process group with PYTHONUNBUFFERED=1, so its heartbeat lines reach the log as they are printed:
#   job control on ($- has m; mseas ~/.bash_profile 'set -mb' runs in the SGE login shell): plain bash -c & -- a background job
#     is already its own process-group leader; NO setsid (job 1903678: util-linux setsid FORKS when its caller leads a process
#     group, its parent exited 0 at once, the job read 'stage 0 exit=0' after 1 s while prices kept running detached)
#   job control off: setsid bash -c & (the child is not a group leader: setsid does not fork); plain bash -c without setsid
# Whatever setsid does, the stage is the inner shell that writes its pid ($$) to a pid file first and its exit code to an rc file
# last: the watchdog waits while the launcher OR that pid is alive and the rc file is absent, and returns the rc file's code (the
# launcher's rc only when the rc file is missing and the launcher failed; rc 125 when neither says how the stage ended). A launcher
# that exits while the stage pid lives is logged (WARNING ... detached). On a timeout: one WATCHDOG line, TERM to the group(s) and
# every descendant of the launcher and of the stage pid, KILL 10 s later. Every filesystem probe of the watchdog (stat of the log
# mtime, tail of its last line) is bounded: timeout 20, and the watchdog never waits more than 25 s on a probe (a probe stuck in D
# state counts as silence; it never blocks the watchdog). The pid / rc files live under ${TMPDIR:-/tmp} (node-local on SGE).
# No SGE_STDOUT_PATH (or not a file): the command runs as before (eval, in a subshell) after a WARNING line.
watchdog_limit_s() {
  local s="${HOI_STAGE_SILENCE_S:-}" m="${HOI_STAGE_SILENCE_MIN:-30}"
  if [ -n "$s" ]; then
    if [[ "$s" =~ ^[0-9]+$ ]] && [ "$s" -gt 0 ]; then echo "$s"; return 0; fi
    echo "WARNING: HOI_STAGE_SILENCE_S='$s' is not a positive integer: ignored" >&2
  fi
  if ! [[ "$m" =~ ^[0-9]+$ ]] || [ "$m" -le 0 ]; then echo "WARNING: HOI_STAGE_SILENCE_MIN='$m' is not a positive integer: 30 used" >&2; m=30; fi
  echo $((m * 60))
}
watchdog_poll_s() { local p="${HOI_WATCHDOG_POLL_S:-30}"; [[ "$p" =~ ^[0-9]+$ ]] && [ "$p" -gt 0 ] || p=30; echo "$p"; }
watchdog_setting() {
  echo "price stage(s) killed (TERM, KILL 10 s later; rc 124) when the SGE job log is silent > $(watchdog_limit_s)s (HOI_STAGE_SILENCE_MIN=${HOI_STAGE_SILENCE_MIN:-30} min, HOI_STAGE_SILENCE_S=${HOI_STAGE_SILENCE_S:-unset} overrides); poll $(watchdog_poll_s)s (HOI_WATCHDOG_POLL_S); log = \$SGE_STDOUT_PATH (unset -> watchdog off); stage pid + rc via files (no setsid detach)"
}
_wd_probe() {   # limit_s outfile cmd...: a bounded filesystem probe; rc 0 + its output in outfile only if it ended within limit_s
  local lim="$1" of="$2" k=0 p
  shift 2
  if command -v timeout >/dev/null 2>&1; then timeout 20 "$@" > "$of" 2>/dev/null & else "$@" > "$of" 2>/dev/null & fi
  p=$!
  while kill -0 "$p" 2>/dev/null; do
    [ "$k" -ge "$lim" ] && return 1
    sleep 1; k=$((k + 1))
  done
  wait "$p"
}
# the inner shell of a watched stage: pid file first, the command in a subshell (an 'exit' / 'exec' of the command cannot skip
# the rc file), rc file last. The command and the file names travel in the environment and are unset before the command runs.
# ONE line on purpose: the inner shell's argv is what ps -ef prints (a multi-line argv breaks its PID / PPID columns).
_WD_INNER='printf "%s\n" "$$" > "$_WD_PF" || exit 125; _wd_c="$_WD_CMD"; _wd_r="$_WD_RF"; unset _WD_CMD _WD_PF _WD_RF; ( eval "$_wd_c" ); _wd_s=$?; printf "%s\n" "$_wd_s" > "$_wd_r"; exit "$_wd_s"'
run_watched_stage() {   # label cmd
  local label="$1" cmd="$2" log="${SGE_STDOUT_PATH:-}" lim poll pid spid="" grp=0 last now mt sil k=0 g=0 rc wrc tf pf rf q all nd how det=0
  if [ -z "$log" ] || [ ! -f "$log" ]; then
    echo "WARNING: no SGE_STDOUT_PATH: stage watchdog off (stage $label)"
    ( eval "$cmd" ); return $?
  fi
  lim="$(watchdog_limit_s)"; poll="$(watchdog_poll_s)"; tf="${TMPDIR:-/tmp}/hoi_watchdog_$$_${RANDOM}"; pf="$tf.pid"; rf="$tf.rc"
  rm -f "$pf" "$rf" 2>/dev/null
  if [[ $- == *m* ]]; then how="job control on: background job = own process group, no setsid"; grp=1
  elif command -v setsid >/dev/null 2>&1; then how="job control off: setsid"; grp=2
  else how="job control off, no setsid: same process group"
  fi
  echo "watchdog : stage $label: on (log $log silent > ${lim}s -> TERM / KILL, rc 124; poll ${poll}s; $how)"
  if [ "$grp" = 2 ]; then PYTHONUNBUFFERED=1 _WD_CMD="$cmd" _WD_PF="$pf" _WD_RF="$rf" setsid bash -c "$_WD_INNER" &
  else PYTHONUNBUFFERED=1 _WD_CMD="$cmd" _WD_PF="$pf" _WD_RF="$rf" bash -c "$_WD_INNER" &
  fi
  pid=$!; last=$(date +%s)
  while :; do
    if ! kill -0 "$pid" 2>/dev/null; then
      [ -f "$rf" ] && break
      if [ -z "$spid" ] && [ -s "$pf" ]; then read -r spid < "$pf" 2>/dev/null; [[ "$spid" =~ ^[0-9]+$ ]] || spid=""; fi
      if [ -z "$spid" ]; then g=$((g + 1)); [ "$g" -gt 10 ] && break   # the inner shell never wrote its pid (10 s grace)
      else
        kill -0 "$spid" 2>/dev/null || break
        [ "$det" = 1 ] || { det=1; echo "WARNING: stage $label: launcher pid $pid exited while stage pid $spid runs (detached): watched by pid / rc file"; }
      fi
    fi
    sleep 1; k=$((k + 1))
    if [ -z "$spid" ] && [ -s "$pf" ]; then read -r spid < "$pf" 2>/dev/null; [[ "$spid" =~ ^[0-9]+$ ]] || spid=""; fi
    [ $((k % poll)) -eq 0 ] || continue
    if _wd_probe 25 "$tf" stat -c %Y "$log"; then
      mt="$(head -1 "$tf" 2>/dev/null)"
      [[ "$mt" =~ ^[0-9]+$ ]] && [ "$mt" -gt "$last" ] && last="$mt"
    fi
    now=$(date +%s); sil=$((now - last))
    [ "$sil" -gt "$lim" ] || continue
    [ -f "$rf" ] && break
    q="(log unreadable: tail did not return)"
    _wd_probe 25 "$tf" tail -n 1 "$log" && q="$(head -c 400 "$tf" 2>/dev/null | head -1 | tr -d '\r')"
    echo "WATCHDOG: stage $label: log silent ${sil}s > ${lim}s; last line: $q"
    all="$pid${spid:+ $spid}"   # the descendants (ps -ef: PID and PPID are columns 2 and 3 on Linux and in Git Bash), collected before any kill
    g=0   # numeric PID / PPID columns only (a command line printed over several lines never matches); at most 50 generations
    while [ "$g" -lt 50 ]; do
      nd="$(ps -ef 2>/dev/null | awk -v s=" $all " 'NR > 1 && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && index(s, " " $3 " ") && !index(s, " " $2 " ") { printf "%s ", $2 }')"
      [ -n "${nd// /}" ] || break
      all="$all $nd"; g=$((g + 1))
    done
    [ "$grp" != 0 ] && kill -TERM -- "-$pid" 2>/dev/null; [ -n "$spid" ] && kill -TERM -- "-$spid" 2>/dev/null
    kill -TERM $all 2>/dev/null
    k=0; while { kill -0 "$pid" || { [ -n "$spid" ] && kill -0 "$spid"; }; } 2>/dev/null && [ "$k" -lt 10 ]; do sleep 1; k=$((k + 1)); done
    [ "$grp" != 0 ] && kill -KILL -- "-$pid" 2>/dev/null; [ -n "$spid" ] && kill -KILL -- "-$spid" 2>/dev/null
    kill -KILL $all 2>/dev/null
    k=0; while { kill -0 "$pid" || { [ -n "$spid" ] && kill -0 "$spid"; }; } 2>/dev/null && [ "$k" -lt 10 ]; do sleep 1; k=$((k + 1)); done
    if { kill -0 "$pid" || { [ -n "$spid" ] && kill -0 "$spid"; }; } 2>/dev/null; then
      echo "WATCHDOG: stage $label: pid $pid${spid:+ / stage pid $spid} still present after KILL (uninterruptible sleep): not waited for"
    else wait "$pid" 2>/dev/null; echo "WATCHDOG: stage $label: process group of pid $pid${spid:+ (stage pid $spid)} killed: rc 124"; fi
    rm -f "$tf" "$pf" "$rf" 2>/dev/null
    return 124
  done
  wait "$pid" 2>/dev/null; wrc=$?
  rc=""; [ -f "$rf" ] && read -r rc < "$rf" 2>/dev/null
  if ! [[ "$rc" =~ ^[0-9]+$ ]]; then
    if [ "$wrc" -ne 0 ]; then rc=$wrc
    else rc=125; echo "ERROR: stage $label: ended without its exit-code file ($rf; launcher rc 0, stage pid ${spid:-never written}): treated as failed, rc 125"; fi
  fi
  rm -f "$tf" "$pf" "$rf" 2>/dev/null
  return "$rc"
}
# <<< stage watchdog
CR=$'\r'
crlf_check() {
  local bad
  grep -qU "$CR" "$SELF" && die "$SELF has CRLF line endings (run: sed -i 's/\r\$//' $SELF)"
  bad="$(grep -rlIU --include='*.py' "$CR" "$BUNDLE/HighOrderIntegration" 2>/dev/null | head -20 || true)"
  [ -z "$bad" ] || die "CRLF line endings in: $bad"
}
check_args() {
  local m s reg="$BUNDLE/HighOrderIntegration/integrators/registry.py"
  [[ "$MS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--M takes a comma list of integers, e.g. 512,1024"
  for m in ${MS//,/ }; do [ $((10#$m)) -ge 512 ] || die "--M $m: every M must be >= 512"; done
  [[ "$GROUPS_" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || die "--groups takes a comma list, e.g. T1hiM,T5hiM"
  [ -n "${SCHEMES// /}" ] || die "--schemes is empty"
  for s in $SCHEMES; do
    [[ "$s" =~ ^[A-Za-z0-9_.+-]+$ ]] || die "scheme '$s' is not a plain name"
    [ ! -f "$reg" ] || grep -Eq "['\"]$s['\"]" "$reg" || die "scheme '$s' is not in $reg"
  done
  case "$STAGE" in all|prices|runs|summary) ;; *) die "--stage must be all, prices, runs or summary (got '$STAGE')" ;; esac
  [[ "$EXPECT" =~ ^[0-9]+$ ]] || die "--expect must be a non-negative integer"
}
commit_of() { head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" 2>/dev/null || echo '(no DEPLOYED_COMMIT.txt)'; }
# stage 0 byte check (shell): every new csv starts with the old bytes of its before-copy (cmp -n <old size>); all 18 tables
cmp_prefix() {
  local d="$OUT/json/prices_before" f n new k=0 bad=0
  for F in $TABLE_FAMILIES; do for M in $TABLE_MS; do
    f="$d/prices_${F}_M${M}.csv"; new="$PRICE_DIR/csv/prices_${F}_M${M}.csv"
    if [ ! -f "$f" ] || [ ! -f "$new" ]; then echo "ERROR: cmp: missing $f or $new" >&2; bad=1; continue; fi
    n=$(wc -c < "$f" | tr -d ' ')
    if cmp -s -n "$n" "$f" "$new"; then echo "  cmp -n $n OK   prices_${F}_M${M}.csv  (new size $(wc -c < "$new" | tr -d ' '))"; k=$((k + 1))
    else echo "ERROR: cmp -n $n: $new does not start with the old bytes of $f" >&2; bad=1; fi
  done; done
  echo "cmp: $k/18 tables keep their old bytes"
  [ "$bad" = 0 ] && [ "$k" = 18 ]
}
# the stage commands (shared by --dry-run and the job)
stage_plan() {   # python pool
  local py="$1" pool="$2" F M reason
  STAGE_NAMES=(); STAGE_CMDS=()
  reason="job $FAILED_JOB (submit_cost_v1_comparators_and_v2.sh) exit=1: 38 comparator pairs PricingError (unpriced keys); missing keys appended by $NAME; bundle commit $(commit_of)"
  add() { STAGE_NAMES+=("$1"); shift; STAGE_CMDS+=("$(printf '%q ' "$@")"); }
  if [ "$STAGE" = all ] || [ "$STAGE" = prices ]; then
    add "0.0 tables: all 18 present (none created)" "$py" -m "$GLUE" tables --price-dir "$PRICE_DIR" --require
    add "0.1 snapshot before: size + sha256 + byte copy" "$py" -m "$GLUE" snapshot --price-dir "$PRICE_DIR" --run-out "$OUT" --phase before --reason "$reason"
    for F in $TABLE_FAMILIES; do for M in $TABLE_MS; do
      add "0.2 prices --append $F M=$M (alone)" "$py" -m "$PRICEMOD" --family "$F" --M "$M" --out "$PRICE_DIR" --append --reason "$reason"
    done; done
    add "0.3 cmp -n old prefix (18 tables)" cmp_prefix
    add "0.4 verify: prefix sha256 + load + old keys" "$py" -m "$GLUE" verify --price-dir "$PRICE_DIR" --run-out "$OUT"
    add "0.5 snapshot after: sha256" "$py" -m "$GLUE" snapshot --price-dir "$PRICE_DIR" --run-out "$OUT" --phase after
    add "0.6 coverage: every failure-row key priced" "$py" -m "$GLUE" coverage --price-dir "$PRICE_DIR" --groups "$GROUPS_"
  fi
  if [ "$STAGE" = all ] || [ "$STAGE" = runs ]; then
    [ "$STAGE" = runs ] && add "1a coverage: every failure-row key priced" "$py" -m "$GLUE" coverage --price-dir "$PRICE_DIR" --groups "$GROUPS_"
    local X=(); [ "$ALLOW_MISMATCH" = 1 ] && X=(--allow-count-mismatch)
    add "1a check: not-done pairs == $EXPECT, wall rule warmup1_median3" "$py" -m "$GLUE" todo --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --expect "$EXPECT" "${X[@]}"
    local E=(); [ "$KEEP_RUNGS" = 1 ] || E=(env HOI_RERUN_MMIN=512)
    add "1b comparator pairs (pool $pool)" "${E[@]}" "$py" -m "$CMPMOD" run --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --pool "$pool" \
        --out "$CMPRES" --stage pool --price-dir "$PRICE_DIR"
  fi
  if [ "$STAGE" = all ] || [ "$STAGE" = summary ]; then
    add "2a comparator plots + tables (comparators only)" "$py" -m "$V2MOD" summary --out "$V1OUT" --comparator-groups "$GROUPS_" --comparators-only
    add "2b wall-rule tally of the comparator rows" "$py" -m "$GLUE" wall-rules --groups "$GROUPS_"
  fi
  return 0
}
estimate() {
  cat <<EOF
  runtime estimate (no timing of these pairs is on the laptop; the job prints a measured one from the done markers in 1a):
    stage 0 : 18 appends, sequential, 1 thread; each builds the problem at the table's state and times ONLY the missing keys
              (3 warm-up + 10 trial batches >= 10 ms per key; gmres_small anchors every 64 from gmres_m_max/2 to n+1, the
              rest by the fit; F5 dense_lu/dense_solve at n+1, r|c) => ~1-5 min per table, ~0.3-1.5 h in total.
    stage 1 : 38 pairs on $NSLOTS_ARG slots (2 waves if > slots), heaviest first (18 x F5 dense M=512 EXPRB43 first). A pair =
              campaign ladder Nt = 4, 8, ... (stop at 2 stable rungs <= 1e-9, cap 2^15) + <= 8 plain bisection runs; every
              rung now 1 warm-up + 3 timed = 4 runs (was 1). Ladder to Nt ~ 4096 => ~8k steps x 4 = ~33k steps per pair.
              EXPRB43 ms/step (specs/DECISIONS.md: 40 @ M=512, 219 @ M=2048) => ~0.4 h @ 512, ~2 h @ 2048 per pair;
              F5 dense M=512 at an assumed 0.1-0.3 s/step => ~1-3 h. Expected wall ~3-6 h; bound ~16-20 h if
              the M=2048 ladders run to 2^15.
    stage 2 : minutes (plots + tables of two groups).
EOF
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  JC0="$-"; set +m   # job control: the mseas login profile (~/.bash_profile set -mb) turns it on in the SGE login shell
  echo "jobctl   : shell flags at job start \$-=$JC0 (job control $([[ $JC0 == *m* ]] && echo ON || echo off)); after set +m \$-=$-"
  MS="$(dec "${MS_HEX:-}")"; GROUPS_="$(dec "${GROUPS_HEX:-}")"; SCHEMES="$(dec "${SCHEMES_HEX:-}")"; STAGE="${STAGE:-all}"
  EXPECT="${EXPECT:-38}"; ALLOW_MISMATCH="${ALLOW_MISMATCH:-0}"; KEEP_RUNGS="${KEEP_RUNGS:-0}"
  [ -n "$MS" ] && [ -n "$GROUPS_" ] && [ -n "$SCHEMES" ] || die "job started without MS_HEX / GROUPS_HEX / SCHEMES_HEX"
  THREADS=1
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_RERUN_MMIN HOI_RERUN_256 HOI_TIMING_REPEATS HOI_TIMING_WARMUP HOI_PRICE_DIR HOI_PRICE_FAMILY_KEY
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads 1, commit, venv, $PYTHON
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export HOI_MODELS="$BUNDLE/models"
  PYTHON="${PYTHON:-python3}"; export PYTHON
  crlf_check; check_args
  POOL="${NSLOTS:-${SLOTS:-1}}"; NSLOTS_ARG="$POOL"
  hoi_banner "MODE=$MODE run=$RUN (fix of job $FAILED_JOB)" "M=$MS groups=$GROUPS_" "schemes=$SCHEMES" "pool=$POOL (NSLOTS=${NSLOTS:-unset})" \
             "stage=$STAGE expect=$EXPECT allow-mismatch=$ALLOW_MISMATCH keep-rung-rows=$KEEP_RUNGS" "price dir=$PRICE_DIR" "out=$OUT" "plots=$V1OUT/comparators"
  mkdir -p "$OUT/json" "$LOGDIR"
  echo "script   : sha256 $(sha256sum "$SELF" | cut -c1-64) $SELF (bundle copy); $(sha256sum "$0" | cut -c1-64) $0 (spooled copy)"
  echo "sha256 of the files the job runs:"; (cd "$BUNDLE" && sha256sum $PYFILES) | sed 's/^/  /'
  echo "wall rule: pair tasks get comparators.TIMING_ENV = $(cd "$BUNDLE" && "$PYTHON" -c "from $CMPMOD import TIMING_ENV as T; print(T)") (1 discarded warm-up + median of 3 = warmup1_median3; checked in 1a)"
  import_gate "$PYTHON" job            # stage(-1): before stage 0
  stage_plan "$PYTHON" "$POOL"
  rc=0
  # stage watchdog: the stage-0 commands run in their own bash (run_watched_stage); the shell function cmp_prefix and the variables
  # it reads travel as a prelude of definitions (not exported: the python children never see them)
  WD_PRELUDE="$(declare -f cmp_prefix)"$'\n'"$(declare -p OUT PRICE_DIR TABLE_FAMILIES TABLE_MS)"
  for i in "${!STAGE_NAMES[@]}"; do
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage ${STAGE_NAMES[$i]}"; echo "+ ${STAGE_CMDS[$i]}"
    set +e
    case "${STAGE_NAMES[$i]}" in
      0*) run_watched_stage "${STAGE_NAMES[$i]}" "$WD_PRELUDE"$'\n'"${STAGE_CMDS[$i]}"; r=$? ;;   # silent log -> rc 124
      *)  eval "${STAGE_CMDS[$i]}"; r=$? ;;
    esac
    set -e
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage ${STAGE_NAMES[$i]} exit=$r"
    if [ "$r" -ne 0 ]; then
      rc=$r
      case "${STAGE_NAMES[$i]}" in 0*|1a*) echo "stage ${STAGE_NAMES[$i]} failed: no pool is started"; break ;; esac
    fi
  done
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$rc  provenance: $OUT/json/provenance_prices.json  summary: $CMPRES/csv/comparators_summary.csv"; exit $rc
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; NSLOTS_ARG=24; DRY_RUN=0
MS="512,1024,2048"; GROUPS_="$DEFAULT_GROUPS"; SCHEMES="$DEFAULT_SCHEMES"; STAGE=all; EXPECT=38; ALLOW_MISMATCH=0; KEEP_RUNGS=0
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,34p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)   DRY_RUN=1; shift ;;
    --nslots)    need "$@"; NSLOTS_ARG="$2"; shift 2 ;;
    --M)         need "$@"; MS="$2"; shift 2 ;;
    --groups)    need "$@"; GROUPS_="$2"; shift 2 ;;
    --schemes)   need "$@"; SCHEMES="${2//,/ }"; shift 2 ;;
    --expect)    need "$@"; EXPECT="$2"; shift 2 ;;
    --allow-count-mismatch) ALLOW_MISMATCH=1; shift ;;
    --keep-rung-rows) KEEP_RUNGS=1; shift ;;
    --stage)     need "$@"; STAGE="$2"; shift 2 ;;
    --pe)        need "$@"; PE="$2"; shift 2 ;;
    --queue)     need "$@"; QUEUE="$2"; shift 2 ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$NSLOTS_ARG" in ''|*[!0-9]*|0) die "--nslots must be a positive integer" ;; esac
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
check_args
for f in "$SELF" "$BUNDLE/HighOrderIntegration/benchmark/missing_prices.py" "$BUNDLE/HighOrderIntegration/benchmark/prices.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/recost_v2_fullT.py"; do
  [ -f "$f" ] || die "$f is missing"
done
if [ "$DRY_RUN" = 1 ] && [ "${HOI_CRLF_CHECK:-1}" = 0 ]; then echo "WARNING: CRLF check skipped (HOI_CRLF_CHECK=0, dry run only)"; else crlf_check; fi
VENV_OK=1; [ -f "$VENV/bin/activate" ] || VENV_OK=0
if [ "$DRY_RUN" = 0 ]; then
  [ "$VENV_OK" = 1 ] || die "VENV='$VENV' has no bin/activate"
  for f in "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt"; do [ -f "$f" ] || die "$f is missing"; done
  for F in $TABLE_FAMILIES; do for M in $TABLE_MS; do
    [ -f "$PRICE_DIR/csv/prices_${F}_M${M}.csv" ] || die "shared table $PRICE_DIR/csv/prices_${F}_M${M}.csv is missing (this job never creates a table)"
  done; done
fi
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,SLOTS=$NSLOTS_ARG,MS_HEX=$(enc "$MS"),GROUPS_HEX=$(enc "$GROUPS_"),SCHEMES_HEX=$(enc "$SCHEMES"),STAGE=$STAGE,EXPECT=$EXPECT,ALLOW_MISMATCH=$ALLOW_MISMATCH,KEEP_RUNGS=$KEEP_RUNGS"
Q=(qsub -N "$RUN" -pe "$PE" "$NSLOTS_ARG" -q "$QUEUE" -o "$LOGDIR/$RUN.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*|*h_vmem*) echo "ERROR: internal: the qsub line has -t, -hold_jid or h_vmem" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "=================================================================="
echo "$RUN  (ONE job, one qstat line; fix of job $FAILED_JOB)"
echo "  bundle   : $BUNDLE   commit $(commit_of)"
echo "  stage 0  : prices --append on the 18 shared tables F1..F6 x M 512 1024 2048 (alone, sequential, 1 thread); cmp + sha256 + coverage"
echo "  stage 1  : comparators $SCHEMES on $GROUPS_ at M $MS, not-done pairs only (expect $EXPECT$([ "$ALLOW_MISMATCH" = 1 ] && echo ', mismatch allowed')),"
echo "             wall rule warmup1_median3; rung rows of not-done pairs $([ "$KEEP_RUNGS" = 1 ] && echo 'kept' || echo 'rerun (HOI_RERUN_MMIN=512)')"
echo "  stage 2  : comparator plots + tables only -> $V1OUT/comparators/<group>/"
echo "  watchdog : stage 0* $(watchdog_setting)"
echo "  slots    : -pe $PE $NSLOTS_ARG on $QUEUE; one pool of $NSLOTS_ARG single-threaded workers"
echo "  memory   : not requested (queue default)"
echo "  venv     : $VENV$([ "$VENV_OK" = 1 ] || echo '   (not found here: python plans skipped)')"
echo "  results  : $OUT/{log,json}   prices $PRICE_DIR/"
echo "=================================================================="
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  GPY="$(gate_python)" || die "dry run: no python found for the stage(-1) import gate"
  import_gate "$GPY" dry
  stage_plan python3 "$NSLOTS_ARG"
  echo "job-side stage plan (in order):"
  for i in "${!STAGE_NAMES[@]}"; do echo "  [stage ${STAGE_NAMES[$i]}] ${STAGE_CMDS[$i]}"; done
  estimate
  PY="${PLAN_PYTHON:-}"; if [ -z "$PY" ] && [ "$VENV_OK" = 1 ]; then PY="$VENV/bin/python3"; fi
  if [ -n "$PY" ]; then
    echo "python plan (dry; read-only):"
    ( cd "$BUNDLE" && export HOI_RESULTS="$BUNDLE/data/comparators" HOI_REF_DIR="$BUNDLE/data/benchmark/references" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
      "$PY" -m "$GLUE" tables --price-dir "$PRICE_DIR" || echo "WARNING: tables listing failed"
      "$PY" -m "$GLUE" coverage --price-dir "$PRICE_DIR" --groups "$GROUPS_" || echo "WARNING: coverage not satisfied (yet: stage 0 appends the keys)"
      "$PY" -m "$GLUE" todo --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --expect "$EXPECT" --allow-count-mismatch ) || die "python plan failed"
  fi
  echo "(dry run: nothing submitted; qsub calls that would be made: 1)"
  exit 0
fi
mkdir -p "$LOGDIR"
count_qsub
OUTQ="$("${Q[@]}")" || { echo "ERROR: qsub refused the job: $OUTQ" >&2; exit 1; }
[ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: $NQSUB qsub calls" >&2; exit 3; }
ID="$(echo "$OUTQ" | head -1 | cut -d. -f1)"
case "$ID" in ''|*[!0-9]*) echo "ERROR: qsub returned no job id: $OUTQ" >&2; exit 1 ;; esac
cat <<EOF
submitted: job $ID  (qsub calls made: 1)
Watch:   qstat -u \$USER        tail -f $LOGDIR/$RUN.$ID.log
Results: $OUT/json/provenance_prices.json   $CMPRES/csv/comparators_summary.csv   plots $V1OUT/comparators/{T1hiM,T5hiM}/{png,pdf}/
EOF
echo "JOBID $RUN $ID"
