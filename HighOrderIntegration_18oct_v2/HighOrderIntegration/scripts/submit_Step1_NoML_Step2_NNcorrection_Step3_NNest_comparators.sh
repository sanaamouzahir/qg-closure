#!/bin/bash
#$ -S /bin/bash
# scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_comparators.sh -- v3 round 2: the comparator schemes on the high-M
# test groups T1hiM / T5hiM (the T1 / T5 physics at M = 512, 1024, 2048). ONE qsub, ONE qstat line: no array (-t), no second
# job, no -hold_jid. One CPU job on ib.q holding N slots of one node (-pe smp N); inside it the python driver
# HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators runs a pool of N single-threaded workers:
#   1. the Radau reference of every setting (benchmark/refcache.py; a cache file present is kept)    -> data/benchmark/references/
#   2. every (setting, scheme) pair of benchmark/group.py pairs() without a done marker, heaviest first (resume-safe: rung rows
#      on disk are kept, a pair with its done marker is skipped; a failing pair is recorded, the others go on)
#      -> rows in data/comparators/testing/csv/rows/<group>/ (beside the T1 / T5 rows; evaluate compare reads them in place)
#   3. summary: done / skipped / failed / excluded per group x M x scheme
#   STAGE 0 (cost lane, before 1.): the price table of every (family, M) the pending pairs need, measured by
#      benchmark/prices.py ALONE (sequential, single thread: OMP/MKL/OPENBLAS = 1, torch 1) -> $RES/prices/csv/prices_<F>_M<M>.csv
#      (a table present is reused; the fullT job reuses the same files). Every row then carries the new-definition Cmeas.
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_comparators.sh --dry-run   # plan (pair counts) + the ONE qsub line
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_comparators.sh             # submit
#   ... --groups T1hiM,T5hiM       (default)
#   ... --schemes 'ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'   (default; EXPRB43 x F5 M > 512 excluded by group.pairs)
#   ... --M 512,1024,2048          (default; every M must be >= 512)
#   ... --slots 24 --pe smp --queue ib.q   (defaults; ibamd.q is refused; -l h_vmem only with --vmem 8G)
#   ... --stage all|prices|pool    (default all = stage 0 prices, then the pool; prices = stage 0 only; pool = no stage 0)
#   ... --price-dir DIR            (default $RES/prices)   --price-family-key 'F6=F1,...' (default identity)
#   ... --rerun-256-comparators    (default off) also rerun the T1 / T5 M = 256 comparator pairs with the new counters
#   VENV=<venv> ...                (default /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env)
# Driver outputs: $BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/{csv,json,log}/
#   csv/comparators_{plan,summary,failures}.csv, json/provenance_comparators_<job>.json, log/comparators/{ref,pair}/<task>.log
set -e
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
KIND=comparators
NAME="submit_${RUN}_${KIND}.sh"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"   # the job gets HOI_BUNDLE through -v (SGE runs a spooled copy)
SELF="$BUNDLE/scripts/$NAME"
DRVMOD="HighOrderIntegration.ml.$RUN.comparators"
DRV="$BUNDLE/HighOrderIntegration/ml/$RUN/comparators.py"
RES="$BUNDLE/data/comparators/testing/$RUN"
LOGDIR="$RES/log"
JSONDIR="$RES/json"
DEFAULT_GROUPS='T1hiM,T5hiM'
DEFAULT_SCHEMES='ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'
# python files the job runs (sha256 into the log and json/)
PYFILES="HighOrderIntegration/ml/$RUN/comparators.py HighOrderIntegration/benchmark/group.py HighOrderIntegration/benchmark/refcache.py
HighOrderIntegration/benchmark/protocols.py HighOrderIntegration/benchmark/instrument.py HighOrderIntegration/benchmark/nnpred_nnest_runs.py
HighOrderIntegration/ml/training/splits.py HighOrderIntegration/integrators/registry.py HighOrderIntegration/integrators/sanaa/rhem3.py
HighOrderIntegration/benchmark/ledger.py HighOrderIntegration/benchmark/prices.py"

die() { echo "ERROR: $*" >&2; exit 2; }
# qsub -v splits its value on commas: lists travel hex-encoded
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

# CRLF: this script and every .py of the package (checked at submit AND at job start)
CR=$'\r'   # formed at top level: some bash builds drop a $'\r' written inside "$(...)"; grep -U keeps the CR on Windows builds
crlf_check() {
  local bad
  [ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
  grep -qU "$CR" "$SELF" && die "$SELF has CRLF line endings (run: sed -i 's/\r\$//' $SELF)"
  bad="$(grep -rlIU --include='*.py' "$CR" "$BUNDLE/HighOrderIntegration" 2>/dev/null | head -20 || true)"
  [ -z "$bad" ] || die "CRLF line endings in: $bad"
}
check_args() {
  local m s reg="$BUNDLE/HighOrderIntegration/integrators/registry.py"
  [[ "$MS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--M takes a comma list of integers, e.g. 512,1024,2048"
  for m in ${MS//,/ }; do [ $((10#$m)) -ge 512 ] || die "--M $m: every M must be >= 512 (v3 round 2; default 512,1024,2048)"; done
  [[ "$GROUPS_" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || die "--groups takes a comma list, e.g. T1hiM,T5hiM"
  [ -n "${SCHEMES// /}" ] || die "--schemes is empty"
  for s in $SCHEMES; do
    [[ "$s" =~ ^[A-Za-z0-9_.+-]+$ ]] || die "scheme '$s' is not a plain name"
    grep -Eq "['\"]$s['\"]" "$reg" || die "scheme '$s' is not in $reg"
  done
}
# the ONE python invocation of the job (shared by --dry-run and the job)
drv_cmd() {   # python pool dry [stage]
  DRV_A=("$1" -m "$DRVMOD" run --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --pool "$2" --out "$RES" --stage "${4:-pool}" --price-dir "$PRICE_DIR")
  [ -n "$PFK" ] && DRV_A+=(--price-family-key "$PFK")
  [ "$RR256" = 1 ] && DRV_A+=(--rerun-256-comparators)
  [ "$3" = 1 ] && DRV_A+=(--dry-run)
  return 0
}
# the stage plan (shared by --dry-run and the job): stage 0 prices ALONE (pool 1), then the pool
stage_plan() {   # python pool
  STAGE_NAMES=(); STAGE_CMDS=()
  if [ "$STAGE" = all ] || [ "$STAGE" = prices ]; then drv_cmd "$1" 1 0 prices; STAGE_NAMES+=(prices); STAGE_CMDS+=("$(printf '%q ' "${DRV_A[@]}")"); fi
  if [ "$STAGE" = all ] || [ "$STAGE" = pool ]; then drv_cmd "$1" "$2" 0 pool; STAGE_NAMES+=(pool); STAGE_CMDS+=("$(printf '%q ' "${DRV_A[@]}")"); fi
  return 0
}
check_cost_args() {
  case "$STAGE" in all|prices|pool) ;; *) die "--stage must be all, prices or pool (got '$STAGE')" ;; esac
  [ -z "$PFK" ] || [[ "$PFK" =~ ^[A-Za-z0-9_]+=[A-Za-z0-9_]+(,[A-Za-z0-9_]+=[A-Za-z0-9_]+)*$ ]] || die "--price-family-key takes family=table pairs, e.g. F6=F1,F5=F5"
  [[ "$PRICE_DIR" == /* ]] || die "--price-dir must be an absolute path (got '$PRICE_DIR')"
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  JC0="$-"; set +m   # job control: the mseas login profile (~/.bash_profile set -mb) turns it on in the SGE login shell
  echo "jobctl   : shell flags at job start \$-=$JC0 (job control $([[ $JC0 == *m* ]] && echo ON || echo off)); after set +m \$-=$-"
  MS="$(dec "${MS_HEX:-}")"; GROUPS_="$(dec "${GROUPS_HEX:-}")"; SCHEMES="$(dec "${SCHEMES_HEX:-}")"
  PRICE_DIR="$(dec "${PRICE_DIR_HEX:-}")"; PFK="$(dec "${PFK_HEX:-}")"; STAGE="${STAGE:-all}"; RR256="${RR256:-0}"
  [ -n "$MS" ] && [ -n "$GROUPS_" ] && [ -n "$SCHEMES" ] && [ -n "$PRICE_DIR" ] || die "job started without MS_HEX / GROUPS_HEX / SCHEMES_HEX / PRICE_DIR_HEX"
  THREADS=1
  # -V carried the submit shell's environment: drop HOI_* switches that would silently change the runs; env.sh re-sets its own
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_RERUN_MMIN HOI_TIMING_REPEATS HOI_TIMING_WARMUP
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_RESULTS=data/comparators, HOI_REF_DIR, threads 1, commit, venv, $PYTHON
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  PYTHON="${PYTHON:-python3}"; export PYTHON
  crlf_check
  check_args
  check_cost_args
  POOL="${NSLOTS:-${SLOTS:-1}}"
  echo "MODE=$MODE kind=$KIND  M=$MS  groups=$GROUPS_  schemes=$SCHEMES  pool=$POOL (NSLOTS=${NSLOTS:-unset})"
  echo "stage=$STAGE  price dir=$PRICE_DIR  price family key=${PFK:-identity}  rerun-256-comparators=$RR256"
  echo "HOI_RESULTS=${HOI_RESULTS:-unset}  HOI_REF_DIR=${HOI_REF_DIR:-unset}  HOI_GIT_HASH=${HOI_GIT_HASH:-unset}  python=$(command -v "$PYTHON")"
  "$PYTHON" -c 'import numpy, scipy; print("import   : numpy", numpy.__version__, "scipy", scipy.__version__)' || die "python import of numpy/scipy failed"
  mkdir -p "$RES/csv" "$JSONDIR" "$LOGDIR"
  SELF_SHA="$(sha256sum "$SELF" | cut -c1-64)"; SPOOL_SHA="$(sha256sum "$0" | cut -c1-64)"
  echo "deployed : $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
  echo "script   : sha256 $SELF_SHA $SELF (bundle copy)"
  echo "script   : sha256 $SPOOL_SHA $0 (the copy SGE runs)"
  [ "$SELF_SHA" = "$SPOOL_SHA" ] || echo "WARNING: the bundle copy of this script differs from the copy SGE runs (edited after the qsub)"
  SHAS="$(cd "$BUNDLE" && sha256sum $PYFILES)"; echo "sha256 of the .py files the job runs:"; echo "$SHAS" | sed 's/^/  /'
  stage_plan "$PYTHON" "$POOL"
  DRV_A=(); for c in "${STAGE_CMDS[@]}"; do DRV_A+=("$c" ';'); done          # provenance: the stage commands
  PJ="$JSONDIR/provenance_${KIND}_${JOB_ID:-$$}.json"
  write_json() {   # status rc
    SHAS="$SHAS" CMD="$(printf '%q ' "${DRV_A[@]}")" SELF_SHA="$SELF_SHA" SPOOL_SHA="$SPOOL_SHA" MS="$MS" GROUPS_="$GROUPS_" SCHEMES="$SCHEMES" POOL="$POOL" \
    "$PYTHON" - "$PJ" "$1" "$2" "$BUNDLE" <<'PY'
import json, os, sys, socket, time
p, status, rc, bundle = sys.argv[1:5]
sha = {}
for line in os.environ['SHAS'].splitlines():
    h, f = line.split(None, 1); sha[f.lstrip('*')] = h
d = dict(run='Step1_NoML_Step2_NNcorrection_Step3_NNest', kind='comparators', status=status, rc=int(rc), command=os.environ['CMD'],
         job_id=os.environ.get('JOB_ID', ''), host=socket.gethostname(), date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         deployed_commit=open(os.path.join(bundle, 'DEPLOYED_COMMIT.txt')).readline().strip(), bundle=bundle,
         args=dict(M=os.environ['MS'], groups=os.environ['GROUPS_'], schemes=os.environ['SCHEMES'], pool=os.environ['POOL']),
         sha256=sha, script_sha256=dict(bundle_copy=os.environ['SELF_SHA'], spooled_copy=os.environ['SPOOL_SHA']),
         python=sys.version.split()[0], hoi_env={k: v for k, v in sorted(os.environ.items()) if k.startswith('HOI_')})
tmp = os.path.join(os.path.dirname(p), '.tmp_' + os.path.basename(p))
with open(tmp, 'w') as fh: json.dump(d, fh, indent=1)
os.replace(tmp, p)
PY
  }
  write_json started -1
  rc=0
  for i in "${!STAGE_NAMES[@]}"; do      # stage 0 (prices) runs ALONE, single-threaded, before the pool starts; a failure stops the job
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') comparators stage ${STAGE_NAMES[$i]}"; echo "+ ${STAGE_CMDS[$i]}"
    set +e
    if [ "${STAGE_NAMES[$i]}" = prices ]; then run_watched_stage "${STAGE_NAMES[$i]}" "${STAGE_CMDS[$i]}"; rc=$?   # stage watchdog: silent log -> rc 124
    else eval "${STAGE_CMDS[$i]}"; rc=$?; fi
    set -e
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') comparators stage ${STAGE_NAMES[$i]} exit=$rc"
    [ "$rc" -eq 0 ] || break
  done
  if [ "$rc" -eq 0 ]; then write_json done 0; else write_json failed "$rc"; fi
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$rc  summary: $RES/csv/comparators_summary.csv"; exit $rc
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; SLOTS="${SLOTS:-24}"; VMEM="${VMEM:-}"; DRY_RUN=0
MS="512,1024,2048"; GROUPS_="$DEFAULT_GROUPS"; SCHEMES="$DEFAULT_SCHEMES"
STAGE=all; PRICE_DIR="$RES/prices"; PFK=""; RR256=0
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)  DRY_RUN=1; shift ;;
    --M)        need "$@"; MS="$2"; shift 2 ;;
    --groups)   need "$@"; GROUPS_="$2"; shift 2 ;;
    --schemes)  need "$@"; SCHEMES="${2//,/ }"; shift 2 ;;
    --slots)    need "$@"; SLOTS="$2"; shift 2 ;;
    --pe)       need "$@"; PE="$2"; shift 2 ;;
    --queue)    need "$@"; QUEUE="$2"; shift 2 ;;
    --vmem)     need "$@"; VMEM="$2"; shift 2 ;;
    --stage)    need "$@"; STAGE="$2"; shift 2 ;;
    --price-dir) need "$@"; PRICE_DIR="$2"; shift 2 ;;
    --price-family-key) need "$@"; PFK="$2"; shift 2 ;;
    --rerun-256-comparators) RR256=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
case "$SLOTS" in ''|*[!0-9]*|0) die "--slots must be a positive integer" ;; esac
[ -f "$VENV/bin/activate" ] || die "VENV='$VENV' has no bin/activate"
for f in "$SELF" "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" "$DRV" "$BUNDLE/HighOrderIntegration/integrators/registry.py"; do
  [ -f "$f" ] || die "$f is missing"
done
check_args
check_cost_args
crlf_check
MEM=(); [ -n "$VMEM" ] && MEM=(-l "h_vmem=$VMEM")
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,SLOTS=$SLOTS,MS_HEX=$(enc "$MS"),GROUPS_HEX=$(enc "$GROUPS_"),SCHEMES_HEX=$(enc "$SCHEMES"),STAGE=$STAGE,PRICE_DIR_HEX=$(enc "$PRICE_DIR"),PFK_HEX=$(enc "$PFK"),RR256=$RR256"
Q=(qsub -N "${RUN}_${KIND}" -pe "$PE" "$SLOTS" -q "$QUEUE" "${MEM[@]}" -o "$LOGDIR/${RUN}_${KIND}.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
# the ONE-job rule (Sanaa, 21 Oct): no array, no hold, exactly one qsub in this file's submit path
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*) echo "ERROR: internal: the qsub line has -t or -hold_jid" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "=================================================================="
echo "${RUN}_${KIND}  (ONE job, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
echo "  groups   : $GROUPS_   M $MS"
echo "  schemes  : $SCHEMES"
echo "  slots    : -pe $PE $SLOTS on $QUEUE (pool of $SLOTS single-threaded workers: references first, then pairs)"
echo "  stage    : $STAGE   (stage 0 = price tables, measured ALONE before the pool; prices dir $PRICE_DIR; family key ${PFK:-identity})"
echo "  watchdog : $(watchdog_setting)"
echo "  M=256    : $([ "$RR256" = 1 ] && echo "RERUN T1 / T5 comparators at M = 256 with the new counters" || echo "not rerun (old rows labelled 'old definition'; --rerun-256-comparators)")"
echo "  memory   : ${VMEM:+h_vmem=$VMEM}${VMEM:-not requested (queue default)}"
echo "  venv     : $VENV"
echo "  rows     : $BUNDLE/data/comparators/testing/csv/rows/<group>/   references: $BUNDLE/data/benchmark/references/"
echo "  results  : $RES/{csv,json,log}/"
echo "=================================================================="
cd "$BUNDLE"
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  PY="$VENV/bin/python3"; [ -x "$PY" ] || PY="$VENV/bin/python"
  stage_plan python3 "$SLOTS"
  echo "job-side stage plan (in order; stage 0 alone before the pool; pool = \$NSLOTS = $SLOTS):"
  for i in "${!STAGE_NAMES[@]}"; do echo "  [stage ${STAGE_NAMES[$i]}] ${STAGE_CMDS[$i]}"; done
  echo "plan (pairs per group x M x scheme; skipped = done marker on disk; nothing is run):"
  PA=(plan --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --stage "$STAGE" --price-dir "$PRICE_DIR"); [ -n "$PFK" ] && PA+=(--price-family-key "$PFK"); [ "$RR256" = 1 ] && PA+=(--rerun-256-comparators)
  ( export HOI_RESULTS="$BUNDLE/data/comparators" HOI_REF_DIR="$BUNDLE/data/benchmark/references" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    "$PY" -m "$DRVMOD" "${PA[@]}" ) || die "plan failed (see above)"
  echo "(dry run: nothing submitted; qsub calls that would be made: 1)"
  exit 0
fi
mkdir -p "$LOGDIR"
count_qsub
OUT="$("${Q[@]}")" || { echo "ERROR: qsub refused the job: $OUT" >&2; exit 1; }
[ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: $NQSUB qsub calls" >&2; exit 3; }
ID="$(echo "$OUT" | head -1 | cut -d. -f1)"
case "$ID" in ''|*[!0-9]*) echo "ERROR: qsub returned no job id: $OUT" >&2; exit 1 ;; esac
cat <<EOF
submitted: job $ID  (qsub calls made: 1)
Watch:   qstat -u \$USER        tail -f $LOGDIR/${RUN}_${KIND}.$ID.log
Results: $RES/csv/comparators_summary.csv   rows: $BUNDLE/data/comparators/testing/csv/rows/<group>/
EOF
echo "JOBID ${RUN}_${KIND} $ID"
