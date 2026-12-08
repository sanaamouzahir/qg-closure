#!/bin/bash
#$ -S /bin/bash
# scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh -- v3 full-T simulations: the ML arms against the exact
# rHEM3-base. ONE qsub, ONE qstat line: no array (-t), no second job, no -hold_jid. One CPU job on ib.q holding N slots of one
# node (-pe smp N); the pool of N single-threaded workers lives inside evaluate.py (--workers N). For each M of --M, each group G:
#   ladder    : evaluate ladder   --group G -> csv/rows_<G>_M<M>.csv     (every arm on every setting of G at M, full N_t ladder)
#   adaptive  : OFF BY DEFAULT (Sanaa, 21 Oct: fixed-dt ladders only). With --with-adaptive: evaluate adaptive --group G
#               --with-adaptive -> csv/rows_tol_<G>_M<M>.csv (constant-tolerance runs at --tols; groups of --adaptive-groups, default val)
#   references: Radau references are READ from the refcache only (HOI_REF_DIR of env.sh, incl. the comparator job's); never
#               built: this script never sets HOI_REF_INLINE (unset in the job) and exports HOI_REF_NOBUILD=1; a setting without a
#               cached reference gets err empty, status no_ref (cost columns kept). z2c (Sanaa, 21 Oct): ONE exception -- with
#               --allow-resolution-check-256, T1 / T5 at M = 256 build their Radau reference in-job (refcache.build_ref_m256, the
#               old M = 256 comparator rows' path) into the refcache (HOI_REF_DIR must be writable); M >= 512 never builds.
#               val is compared with the rHEM3 base arm (err_vs_base; no Radau at all). A no_ref cell stops at the no-ref cap
#               (--no-ref-cap rhem3|comparators|ladder, default rhem3: the rHEM3 comparator rows' max Nt of that setting; hard
#               max 2^14), never the campaign ladder to 2^15; the stop is logged and written to the row's stop_reason
#   summarize also writes csv/summary_<G>_M<M>_attribution_<F>_M<M>_<sha8>.csv: one stability-attribution table per
#               (family, setting, M): passes/step, q_map, q_iter, fallback counts, err, Cmeas, wall, nn_converges_base_fails
#   summarize : evaluate summarize -> csv/summary_<G>_M<M>_{equal_error,pass_limited,stability,adaptive}.csv
#   compare   : test groups only. Inventory of the comparator rows dir of G (paths.rows_dir(G) under HOI_RESULTS of env.sh):
#               csv/comparator_inventory_<G>_M<M>.csv (expected vs done settings, row files, per scheme); then evaluate compare
#               -> csv/compare_<G>_M<M>_*.csv + png/ pdf/. Missing (scheme, M) cells are logged, compare runs on what exists,
#               and its done marker is NOT written until every comparator cell is complete (the next job re-runs compare).
#   figure    : evaluate figure -> png/fig_<G>_M<M>.png, pdf/fig_<G>_M<M>.pdf
#   prices    : STAGE 0 (cost lane), first and ALONE: evaluate prices -> the price table of every (family, M) the job needs
#               ($PRICE_DIR/csv/prices_<F>_M<M>.csv, benchmark/prices.py, sequential, single thread); tables the comparator job
#               already measured are REUSED, a missing one is measured with the same protocol. Every arm row then carries the
#               new-definition Cmeas (ledger counts x price table), T_model, coverage, T_/C_<comp>, price_table(+sha256).
#               Old-definition rows of an earlier job are moved to <rows>_olddef.csv and rerun (stage tags carry _cost-ledger1).
#   coverage  : PREFLIGHT, every job (also --stage eval / prices), after stage 0 and before any pool: evaluate price-coverage
#               (tables read only) checks that every nn[...] / feat[...] key the arms can emit on every (table, M) is priced;
#               rc 3 (keys missing, each (table, M, arm, key) listed) stops the job: no ladder runs into a PricingError.
#   --allow-resolution-check-256 adds groups T1 and T5 at M = 256 only (evaluation only: ladder, summarize, compare against
#   the EXISTING T1 / T5 comparator rows in place, figure; comparators are never regenerated). --M itself refuses M < 512.
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh --dry-run   # print the ONE qsub line + stage plan
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh             # submit
#   ... --M 512,1024,2048          resolutions (default 512,1024,2048; every M >= 512)
#   ... --groups val,T1hiM,T5hiM   (default; allowed: val, T1hiM, T5hiM)
#   ... --with-adaptive            (off by default) run the adaptive stage too   --adaptive-groups val (default; needs --with-adaptive)
#   ... --allow-resolution-check-256   (off by default) the single resolution check, T1 + T5 at M = 256
#   ... --no-ref-cap rhem3|comparators|ladder   (default rhem3) the Nt cap of a cell without a reference (evaluate --no-ref-cap)
#   ... --comparators '<schemes>'  expected comparator set for the inventory (default the round-2 COMP set)
#   ... --arms '<spec>'            default 'base=rHEM3-base;est=rHEM3-est:est_model=n3_v3,E1=0.1;NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1'
#   ... --loop-net n2_v3_loop1     (default) appends arm NEloop=rHEM3-est:pass_net=<NAME>,est_model=n3_v3,E1=0.1 when
#                                  models/<NAME> holds a finished torch net (manifest.json + weights.pt); else logged + skipped; 'none' = off
#   ... --tols 1e-4,1e-5,1e-6,1e-7,1e-8   (default)      --families F3,F4 (ladder/adaptive passthrough, default all)
#   ... --slots 24 --pe smp --queue ib.q   (defaults; ibamd.q is refused; -l h_vmem only with --vmem 8G)
#   ... --stage all|prices|eval|plots  (default all = stage 0 prices then the evaluation; prices = stage 0 only; eval = no stage 0;
#                                  plots = REPLOT ONLY: summarize / compare / figure from the existing rows, no simulation, no prices)
#   ... --price-dir DIR            (default $RES/prices = $BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/prices,
#                                  the SAME dir scripts/submit_cost_v1_comparators_and_v2.sh writes; tables reused, a missing one measured
#                                  here with the same protocol)   --price-family-key 'F6=F1,...'
#   ... --force                    rerun a stage whose done marker exists (evaluate still skips (arm, label) rows already in the CSV)
#   ... --run-tag TAG              (default none) results in .../testing/Step1_NoML_Step2_NNcorrection_Step3_NNest_<TAG>/ instead
#                                  (a new folder next to the untagged one, which is never written); the default --price-dir stays
#                                  the untagged run's prices/ (shared tables)
#   ... --seed-base                (with --run-tag) in the job, before any stage: every rows_<cell>.csv of the untagged run that has
#                                  no tagged copy yet is copied with its 'base' rows ONLY (read only on the old folder), so the
#                                  base arm is not re-simulated (evaluate skips (arm, label) rows already in the CSV)
#   ... --seed-arms base,est,NE,NEloop   (with --run-tag; implies --seed-base; default base) the arms whose rows are seeded the
#                                  same way (rows copied untouched); a requested arm absent from an old rows file: HARD FAIL.
#                                  Every arm must also be in --arms. A tagged copy that exists already gets the missing seed arms
#                                  appended (never overwritten)
#   ... --cells FILE.json          (22 Oct, reduced stage) the ladder runs ONLY the listed (setting, N_t) cells of each (group, M)
#                                  [dict(group, M, Nt, label, ...)], same rows / ledger / cost columns as the group run, no floor
#                                  stop; every label must resolve and lie in --groups x --M (+ T1 / T5 at 256 with
#                                  --allow-resolution-check-256), checked before the qsub and again in the job (evaluate check-cells)
#   ... --seed-job ID              provenance: seeded_from=<ID> on every seeded row (default: the old rows csv path)
#   ... --seed-recost              re-price every seeded row with --price-dir through the pipeline's own cost code
#                                  (group.ledger_cost_fields on the row's ledger sidecar counts): the cost columns then sit on the
#                                  SAME price tables as the newly simulated arms; the old-price values are kept under
#                                  <col>_seedprice (explicit), price_dir = the re-pricing dir, seed_recost = 1. Missing sidecar: FAIL
#   ... --work-dir DIR             (absolute; OUTPUT_TREE_SPEC v2) the raw work root instead of testing/<RUN>[_<TAG>]: rows csv/, ledger
#                                  sidecars json/ledger, base states state/, done markers json/ (evaluate derives them from the rows path)
#   ... --log-dir DIR              (absolute) the job / stage logs (the tree's R/log/<campaign>/job_<id>) instead of <work root>/log
#   ... --per-arm-plots            no multi-arm canvas: compare without png/pdf, no figure stage (the per-arm plots are made
#                                  afterwards by benchmark/arm_plots.py into the type-first tree)
#   ... --inline                   no qsub: run the job side in this shell (for an enclosing job script; never on a login node)
#   VENV=<venv> ...                (default /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env)
# Every net named in --arms (keys *_net / *_model) must exist under models/ before the qsub.
# Results: $BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest[_<TAG>]/{csv,png,pdf,json,log}/
# NN2-only arms (exact step 3, no NN3): scripts/submit_nn2only_trace.sh runs this script inline (--inline --run-tag NN2only_nobk_20261022).
# Exit: 0 all done; 4 compare ran on incomplete comparators; 5 a stage skipped for a missing input; else the max evaluate rc.
set -e
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
KIND=fullT
NAME="submit_${RUN}_${KIND}.sh"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"   # the job gets HOI_BUNDLE through -v (SGE runs a spooled copy)
SELF="$BUNDLE/scripts/$NAME"
PKGMOD="HighOrderIntegration.ml.$RUN"
V3DATA="$BUNDLE/data/$RUN"
RES0="$BUNDLE/data/comparators/testing/$RUN"     # the untagged run folder (its prices/ = the shared price tables)
set_res() {   # RES / LOGDIR / JSONDIR / PNGARGS: the ONE output-path helper of this script
  # default (no --work-dir / --log-dir / --per-arm-plots): the run-tag folder, unchanged (RUN_TAG empty: the untagged folder).
  # OUTPUT_TREE_SPEC 23 Oct (type-first tree, used by scripts/submit_nn2_fullT_v2.sh): --work-dir = the raw work root (rows,
  # ledger sidecars, base states, done markers: evaluate derives json/ledger and state/ from the rows path), --log-dir = the
  # job's R/log/<campaign>/<job id>, --per-arm-plots = no multi-arm canvas here (compare without png/pdf, no figure stage):
  # the per-arm plots are benchmark/arm_plots.py's
  RES="${FT_WORK_DIR:-$RES0${RUN_TAG:+_$RUN_TAG}}"; LOGDIR="${FT_LOG_DIR:-$RES/log}"; JSONDIR="$RES/json"
  if [ "${FT_PER_ARM:-0}" = 1 ]; then PNGARGS=(); else PNGARGS=(--png-dir "$RES/png" --pdf-dir "$RES/pdf"); fi
}
RUN_TAG="${RUN_TAG:-}"; FT_WORK_DIR=""; FT_LOG_DIR=""; FT_PER_ARM="${FT_PER_ARM:-0}"; set_res   # job: FT_* re-set from the -v list below
DEFAULT_ARMS='base=rHEM3-base;est=rHEM3-est:est_model=n3_v3,E1=0.1;NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1'
DEFAULT_TOLS='1e-4,1e-5,1e-6,1e-7,1e-8'
DEFAULT_GROUPS='val,T1hiM,T5hiM'
DEFAULT_COMP='ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'   # V3_R2_LANES item 4

die() { echo "ERROR: $*" >&2; exit 2; }
# stage(-1) IMPORT GATE (cost lane v1b, 21 Oct): import every package module the job can reach (MODULES of
# benchmark/import_gate.py = the static import closure, lazy imports included) before any stage; the 21 Oct job died in stage 0
# on a lazy import of a module the bundle lacked. Job side: any failure is fatal. Dry run: a missing torch is a warning only.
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
# qsub -v splits its value on commas: lists and the arm spec travel hex-encoded
enc() { printf '%s' "$1" | od -An -v -tx1 | tr -d ' \n'; }
dec() { local h="$1" out="" c i; for ((i = 0; i < ${#h}; i += 2)); do printf -v c '%b' "\\x${h:i:2}"; out="$out$c"; done; printf '%s' "$out"; }
short_sha() { printf '%s' "$1" | sha256sum | cut -c1-8; }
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
CR=$'\r'   # formed at top level: some bash builds drop a $'\r' written inside "$(...)" (an empty pattern matches every file); grep -U keeps the CR on Windows builds
crlf_check() {
  local bad
  [ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
  grep -qU "$CR" "$SELF" && die "$SELF has CRLF line endings (run: sed -i 's/\r\$//' $SELF)"
  bad="$(grep -rlIU --include='*.py' "$CR" "$BUNDLE/HighOrderIntegration" 2>/dev/null | head -20 || true)"
  [ -z "$bad" ] || die "CRLF line endings in: $bad"
}
# the arm spec 'key=scheme[:k=v,...];...': every scheme must be in the registry; every value of a *_net / *_model key is a net
# that must exist (v3: manifest.json naming framework torch + weights.pt; a v2 numpy net weights.pkl is accepted with a warning)
NETS=""
check_arms() {
  local reg="$BUNDLE/HighOrderIntegration/integrators/registry.py" arm key rest scheme opts kv k v d keys=" " IFS_SAVE="$IFS"
  NETS=""
  IFS=';'; set -f; local arms=($1); set +f; IFS="$IFS_SAVE"
  [ "${#arms[@]}" -gt 0 ] || die "--arms is empty"
  for arm in "${arms[@]}"; do
    arm="${arm#"${arm%%[![:space:]]*}"}"; arm="${arm%"${arm##*[![:space:]]}"}"
    [ -n "$arm" ] || continue
    [[ "$arm" == *=* ]] || die "arm '$arm' is not key=scheme[:k=v,...]"
    key="${arm%%=*}"; rest="${arm#*=}"; scheme="${rest%%:*}"; opts=""; [[ "$rest" == *:* ]] && opts="${rest#*:}"
    [[ "$key" =~ ^[A-Za-z0-9_]+$ ]] || die "arm key '$key' is not a plain name"
    [[ "$keys" == *" $key "* ]] && die "arm key '$key' appears twice"; keys="$keys$key "
    [[ "$scheme" =~ ^[A-Za-z0-9_.+-]+$ ]] || die "arm '$key': scheme '$scheme' is not a plain name"
    grep -Eq "['\"]$scheme['\"]" "$reg" || die "arm '$key': scheme '$scheme' is not in $reg"
    IFS=','; set -f; local kvs=($opts); set +f; IFS="$IFS_SAVE"
    for kv in "${kvs[@]}"; do
      [ -n "$kv" ] || continue
      [[ "$kv" == *=* ]] || die "arm '$key': option '$kv' is not k=v"
      k="${kv%%=*}"; v="${kv#*=}"
      case "$k" in
        *_net|*_model|net|model)
          [[ "$v" =~ ^[A-Za-z0-9_.-]+$ ]] || die "arm '$key': $k='$v' is not a model name"
          d="$BUNDLE/models/$v"
          if [ -f "$d/manifest.json" ] || [ -f "$d/weights.pt" ]; then
            [ -f "$d/manifest.json" ] || die "$d/manifest.json is missing (arm '$key', $k=$v)"
            [ -f "$d/weights.pt" ] || die "$d/weights.pt is missing (arm '$key', $k=$v)"
            grep -Eq '"framework"[[:space:]]*:[[:space:]]*"torch"' "$d/manifest.json" || die "$d/manifest.json does not name framework torch"
          elif [ -f "$d/weights.pkl" ]; then
            echo "WARNING: arm '$key': $k=$v is a v2 numpy net ($d/weights.pkl), not a v3 torch net" >&2
          else
            die "net '$v' (arm '$key', $k) not found: $d/manifest.json + weights.pt (v3) or weights.pkl (v2)"
          fi
          case " $NETS " in *" $v "*) ;; *) NETS="${NETS:+$NETS }$v" ;; esac ;;
      esac
    done
  done
  [[ "$keys" == *" base "* ]] || echo "WARNING: no arm named 'base' (evaluate summarize compares every arm to 'base')" >&2
  return 0
}
# the comparator rows dir of a group, from the package's own path authority (paths.rows_dir under HOI_RESULTS); never hard-coded.
# $1 python, $2 group. Prints the dir, or nothing on failure.
rows_dir_of() {
  ( cd "$BUNDLE" && PYTHONPATH="$BUNDLE${PYTHONPATH:+:$PYTHONPATH}" "$1" -c 'import sys
from HighOrderIntegration import paths
print(paths.rows_dir(sys.argv[1]))' "$2" 2>/dev/null ) | tail -1 | tr -d '\r'
}
declare -A CMPDIR=()
# comparator inventory of (group G, resolution M) in the rows dir D: per scheme of --comparators, the settings group.pairs
# expects at M, how many of them have their done json, and the row files on disk. Writes OUT (csv), prints the table to the log.
# Exit 0 = every expected cell complete; 4 = something missing / partial / unverifiable (never fatal); 2 = internal error.
comparator_inventory() {   # python G M D OUT
  COMP_SCHEMES="$COMP" "$1" - "$2" "$3" "$4" "$5" <<'PY'
import sys, os, glob, csv
G, M, d, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
schemes = os.environ['COMP_SCHEMES'].split()
exp, why = None, ''
try:
    from HighOrderIntegration.benchmark import group as grp
    from HighOrderIntegration.ml.training import splits
    exp = {s: [0, 0] for s in schemes}
    for _, (fam, kw, lad), s in grp.pairs(G, schemes):
        if int(kw.get('M', 128)) != M: continue
        eq = splits.make_equation(fam, kw)
        exp[s][0] += 1; exp[s][1] += int(os.path.exists(grp.done_path(G, eq, s)))
except Exception as ex:
    exp, why = None, f'{type(ex).__name__}: {ex}'
present = os.path.isdir(d)
print(f'comparators: group {G} M={M} rows dir {d} ({"exists" if present else "ABSENT"})')
if exp is None: print(f'comparators: expected cells unknown ({why}); row files counted only, completeness unverifiable')
rows, bad = [], 0
for s in schemes:
    found = len(glob.glob(os.path.join(glob.escape(d), f'*__N{M}_*__{s}.csv'))) if present else 0
    if exp is None: n_exp, n_done, st = '', '', ('present_unverified' if found else 'missing')
    else:
        n_exp, n_done = exp[s]
        st = 'not_paired' if n_exp == 0 else 'complete' if n_done == n_exp else 'missing' if found == 0 else 'partial'
    if st not in ('complete', 'not_paired'): bad += 1
    rows.append(dict(group=G, M=M, scheme=s, settings_expected=n_exp, settings_done=n_done, row_files=found, status=st, rows_dir=d))
    print(f'  {s:12s} settings expected {str(n_exp):>3s} done {str(n_done):>3s} row files {found:5d}  {st}'
          + ('' if st in ('complete', 'not_paired') else '   <- MISSING CELL (scheme, M) = (%s, %d)' % (s, M)))
os.makedirs(os.path.dirname(out), exist_ok=True)
tmp = os.path.join(os.path.dirname(out), '.tmp_' + os.path.basename(out))
with open(tmp, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
os.replace(tmp, out)
print(f'comparators: {bad} of {len(schemes)} schemes incomplete at M={M} -> {out}')
sys.exit(4 if bad else 0)
PY
}
# the stage list, shared by --dry-run and the job: PLAN_TAG[i] (done-marker tag), PLAN_NAME[i], PLAN_CMD[i] (shell-quoted, run
# with eval), PLAN_DEP[i] (tags whose rerun in this job forces this stage), PLAN_REQ[i] (inputs that must exist), PLAN_TEE[i]
# (file that also receives stdout), PLAN_KIND[i] (ladder adaptive summarize compare figure), PLAN_GROUP[i], PLAN_M[i]
plan() {
  local py="$1" pool="$2" M G
  PLAN_TAG=(); PLAN_NAME=(); PLAN_CMD=(); PLAN_DEP=(); PLAN_REQ=(); PLAN_TEE=(); PLAN_KIND=(); PLAN_GROUP=(); PLAN_M=()
  if [ "$STAGE" = all ] || [ "$STAGE" = prices ]; then      # stage 0: ALONE, sequential, before any pool (no done marker check)
    local A=("$py" -m "$PKGMOD.evaluate" prices --groups "$GROUPS_" --M "$MS" --price-dir "$PRICE_DIR" --arms "$ARMS")
    [ -n "$PFK" ] && A+=(--price-family-key "$PFK"); [ -n "$FAMILIES" ] && A+=(--families "$FAMILIES"); [ "$RC256" = 1 ] && A+=(--allow-resolution-check-256)
    PLAN_TAG+=("fullT_prices"); PLAN_NAME+=("prices_stage0"); PLAN_DEP+=(""); PLAN_REQ+=(""); PLAN_TEE+=(""); PLAN_KIND+=(prices)
    PLAN_GROUP+=("-"); PLAN_M+=("$MS"); PLAN_CMD+=("$(printf '%q ' "${A[@]}")")
  fi
  # price coverage preflight (net-prices fix, 23 Oct; job 1903678 ran every ML unit into 'PricingError no price for nn[...]'):
  # every nn[...] / feat[...] key the arms can emit on every (table, M) of the job must be in the price table, else the job stops
  # before any pool (exit 3 of the CLI lists each missing (table, M, arm, key)). ALWAYS run (no done marker), also with --stage eval.
  local C=("$py" -m "$PKGMOD.evaluate" price-coverage --groups "$GROUPS_" --M "$MS" --price-dir "$PRICE_DIR" --arms "$ARMS")
  [ -n "$PFK" ] && C+=(--price-family-key "$PFK"); [ -n "$FAMILIES" ] && C+=(--families "$FAMILIES"); [ "$RC256" = 1 ] && C+=(--allow-resolution-check-256)
  PLAN_TAG+=("fullT_price_coverage"); PLAN_NAME+=("price_coverage"); PLAN_DEP+=(""); PLAN_REQ+=(""); PLAN_TEE+=(""); PLAN_KIND+=(coverage)
  PLAN_GROUP+=("-"); PLAN_M+=("$MS"); PLAN_CMD+=("$(printf '%q ' "${C[@]}")")
  [ "$STAGE" = prices ] && return 0
  for M in ${MS//,/ }; do for G in ${GROUPS_//,/ }; do plan_cell "$py" "$pool" "$G" "$M" ""; done; done
  if [ "$RC256" = 1 ]; then for G in T1 T5; do plan_cell "$py" "$pool" "$G" 256 --allow-resolution-check-256; done; fi
  [ "$STAGE" = plots ] && plan_keep_plots
  return 0
}
# --stage plots (replot only, 22 Oct): keep ONLY the summarize / compare / figure stages, from the rows already on disk; no stage 0,
# no coverage, no ladder / adaptive (no simulation, no timing, no price table touched); their done markers are ignored (FORCE=1)
plan_keep_plots() {
  local i k T=() N=() C=() D=() R=() E=() K=() G=() Mm=()
  for i in "${!PLAN_TAG[@]}"; do
    k="${PLAN_KIND[$i]}"; case "$k" in summarize|compare|figure) ;; *) continue ;; esac
    T+=("${PLAN_TAG[$i]}"); N+=("${PLAN_NAME[$i]}"); C+=("${PLAN_CMD[$i]}"); D+=(""); R+=("${PLAN_REQ[$i]}"); E+=("${PLAN_TEE[$i]}")
    K+=("$k"); G+=("${PLAN_GROUP[$i]}"); Mm+=("${PLAN_M[$i]}")
  done
  PLAN_TAG=("${T[@]}"); PLAN_NAME=("${N[@]}"); PLAN_CMD=("${C[@]}"); PLAN_DEP=("${D[@]}"); PLAN_REQ=("${R[@]}"); PLAN_TEE=("${E[@]}")
  PLAN_KIND=("${K[@]}"); PLAN_GROUP=("${G[@]}"); PLAN_M=("${Mm[@]}")
}
plan_cell() {   # py pool group M [--allow-resolution-check-256]
  local py="$1" pool="$2" G="$3" M="$4" xf=() fam=() A sa st sc tl tg rows rtol cell adapt=0 ftol=() lt at pr=()
  [ -n "$5" ] && xf=("$5")
  pr=(--price-dir "$PRICE_DIR"); [ -n "$PFK" ] && pr+=(--price-family-key "$PFK")
  sa="$(short_sha "$ARMS")"; st="$(short_sha "$TOLS")"; sc="$(short_sha "$COMP")"
  tl="${FAMILIES:+_fam-${FAMILIES//,/-}}${CELLS:+_cells-$(short_sha "$(cat "$CELLS")")}"
  [ -n "$FAMILIES" ] && fam=(--families "$FAMILIES")
  cell="${G}_M$M"; rows="$RES/csv/rows_$cell.csv"; rtol="$RES/csv/rows_tol_$cell.csv"; tg="${cell}_arms-$sa${tl}_cost-ledger1"
  [ "$WITH_ADAPT" = 1 ] && case ",$ADAPT_GROUPS," in *",$G,"*) adapt=1 ;; esac      # B8: adaptive only with --with-adaptive
  [ "$M" -lt 512 ] && adapt=0                                  # the resolution check is ladder-only
  add() { PLAN_TAG+=("$1"); PLAN_NAME+=("$2"); PLAN_DEP+=("$3"); PLAN_REQ+=("$4"); PLAN_TEE+=("$5"); PLAN_KIND+=("$6")
          PLAN_GROUP+=("$G"); PLAN_M+=("$M"); PLAN_CMD+=("$(printf '%q ' "${A[@]}")"); }
  # ======================= PYTHON INVOCATIONS (the only place the v3 evaluate CLI is spelled out; V3_R2_LANES item 3) =============
  lt="fullT_ladder_$tg"
  A=("$py" -m "$PKGMOD.evaluate" ladder "$rows" --M "$M" --group "$G" "${xf[@]}" --arms "$ARMS" --workers "$pool" "${fam[@]}" "${pr[@]}" --no-ref-cap "$NOREF_CAP")
  [ -n "$CELLS" ] && A+=(--cells "$CELLS")
  add "$lt" "ladder_$cell" "" "" "" ladder
  if [ "$adapt" = 1 ]; then
    at="fullT_adaptive_${tg}_tols-$st"
    A=("$py" -m "$PKGMOD.evaluate" adaptive "$rtol" --M "$M" --group "$G" --with-adaptive --tols "$TOLS" --arms "$ARMS" --workers "$pool" "${fam[@]}" "${pr[@]}")
    add "$at" "adaptive_$cell" "" "" "" adaptive
    A=("$py" -m "$PKGMOD.evaluate" summarize "$rows" "$rtol" --csv-prefix "$RES/csv/summary_$cell")
    add "fullT_summarize_${tg}_tols-$st" "summarize_$cell" "$lt $at" "$rows $rtol" "" summarize
    ftol=(--tol "$rtol")
  else
    A=("$py" -m "$PKGMOD.evaluate" summarize "$rows" --csv-prefix "$RES/csv/summary_$cell")
    add "fullT_summarize_$tg" "summarize_$cell" "$lt" "$rows" "" summarize
  fi
  if [ "$G" != val ]; then
    A=("$py" -m "$PKGMOD.evaluate" compare "$rows" --group "$G" --M "$M" "${xf[@]}" --comparators "${CMPDIR[$G]:-<unresolved>}"
       --csv-prefix "$RES/csv/compare_$cell" "${PNGARGS[@]}")
    add "fullT_compare_${tg}_comp-$sc" "compare_$cell" "$lt" "$rows" "" compare
  fi
  if [ "${FT_PER_ARM:-0}" != 1 ]; then   # --per-arm-plots: no all-arms figure (OUTPUT_TREE_SPEC: never several ML arms on one canvas)
  A=("$py" -m "$PKGMOD.evaluate" figure "$rows" "fig_$cell" "${PNGARGS[@]}" "${ftol[@]}")
  add "fullT_figure_${tg}${ftol:+_tols-$st}" "figure_$cell" "$lt${ftol:+ fullT_adaptive_${tg}_tols-$st}" "$rows${ftol:+ $rtol}" "" figure
  fi
  # ==============================================================================================================================
}
# --seed-base / --seed-arms (job side, with --run-tag): the untagged run's rows of the seed arms (default base) -> the tagged
# run (read only on $RES0). For every $RES0/csv/rows_<group>_M<M>.csv: the header + the rows of the seed arms, untouched, plus
# seeded_from / seeded_src / seeded_note (same csv module). Every requested arm must have rows in every old rows file, else the
# job FAILS before anything is written. A tagged copy that exists already is never overwritten: the seed arms it lacks are
# appended. --seed-recost: every seeded row is re-priced with $PRICE_DIR by group.ledger_cost_fields (the pipeline's cost code)
# from the counts of its ledger sidecar; the old-price cost columns are kept as <col>_seedprice. The val base states
# $RES0/state/base_uT/<label>.npy are copied when missing (a missing one is rebuilt by evaluate itself: one plain base run).
seed_base_rows() {   # $1 python
  [ -n "$RUN_TAG" ] || die "--seed-base needs --run-tag (the untagged rows are the source, never the target)"
  "$1" - "$RES0" "$RES" "${SEED_ARMS:-base}" "${SEED_JOB:-}" "${SEED_RECOST:-0}" "$PRICE_DIR" "$PFK" "$BUNDLE" <<'PY'
import csv, os, re, shutil, sys, json, hashlib, time
src, dst, arms_s, job, recost, price_dir, pfk, bundle = sys.argv[1:9]; arms = [a for a in arms_s.split(',') if a]; recost = recost == '1'
seeded = []
NOTE = (f'{",".join(arms)} rows copied from the untagged run (an EARLIER job{" " + job if job else ""}): counts, error and wall from that run; '
        'its wall times were measured in that job, so only Cmeas ratios against it are like-for-like (wall ratios are cross-job)')
sd, dd = os.path.join(src, 'csv'), os.path.join(dst, 'csv'); os.makedirs(dd, exist_ok=True)
files = [fn for fn in (sorted(os.listdir(sd)) if os.path.isdir(sd) else []) if re.match(r'^rows_[A-Za-z0-9]+_M\d+\.csv$', fn)]
if not files: sys.exit(f'seed: FAILED: no rows_<group>_M<M>.csv under {sd}')
SRC = {}
for fn in files:                         # every requested arm in every old rows file, checked BEFORE anything is written
    with open(os.path.join(sd, fn), newline='') as fh:
        r = csv.DictReader(fh); SRC[fn] = (list(r.fieldnames or []), list(r))
    have = {x.get('arm') for x in SRC[fn][1]}; miss = [a for a in arms if a not in have]
    if miss: sys.exit(f'seed: FAILED: arm(s) {miss} have no rows in {os.path.join(sd, fn)} (arms present: {sorted(a for a in have if a)})')
COST_OUT = None
if recost:
    sys.path.insert(0, bundle)
    from HighOrderIntegration.benchmark import group as BG
    mapping = BG.parse_family_key(pfk)
    ledger_dst = os.path.join(dst, 'json', 'ledger_seed')
def reprice(x):
    """the row re-priced on price_dir from its ledger sidecar counts (group.ledger_cost_fields: the cost code of every new row)"""
    lj = x.get('ledger_json') or ''
    cand = [lj, os.path.join(src, 'json', 'ledger', os.path.basename(lj))] if lj else []
    path = next((c for c in cand if c and os.path.isfile(c)), None)
    if path is None: sys.exit(f"seed: FAILED: --seed-recost: ledger sidecar of {x.get('arm')} {x.get('label')} not found ({cand})")
    doc = json.load(open(path))
    counts = {(comp, key): n for comp, d in doc['counts_by_component'].items() for key, n in d.items()}
    try: wall = float(x.get('wall'))
    except (TypeError, ValueError): wall = None
    fam = doc.get('family') or x.get('family'); M = int(doc.get('M') or x.get('M'))
    new = BG.ledger_cost_fields(counts, fam, M, wall, f"seed_{x.get('arm')}__{x.get('label')}", ledger_dst, price_dir=price_dir, mapping=mapping,
                                extra=dict(arm=x.get('arm'), seeded_from=job or path, source_ledger_json=path))
    old = {f'{k}_seedprice': x.get(k, '') for k in new}
    x.update(old); x.update({k: ('' if v is None else v) for k, v in new.items()}); x.update(price_dir=price_dir, seed_recost=1)
    return list(old) + list(new) + ['price_dir', 'seed_recost']
n = nrows = 0
for fn in files:
    hdr0, rows0 = SRC[fn]; src_csv = os.path.join(sd, fn); out = os.path.join(dd, fn)
    cur_hdr, cur = [], []
    if os.path.exists(out):
        with open(out, newline='') as fh: r = csv.DictReader(fh); cur_hdr = list(r.fieldnames or []); cur = list(r)
    have = {x.get('arm') for x in cur}; todo = [a for a in arms if a not in have]
    if not todo: print(f'seed: {fn}: tagged copy holds every seed arm: kept'); continue
    rows = [dict(x) for x in rows0 if x.get('arm') in todo]; extra = ['seeded_from', 'seeded_src', 'seeded_note']
    for x in rows:
        x.update(seeded_from=job or src_csv, seeded_src=src_csv, seeded_note=NOTE)
        if recost: extra += [k for k in reprice(x) if k not in extra]
    hdr = list(cur_hdr or hdr0)
    for k in hdr0 + extra:
        if k not in hdr: hdr.append(k)
    tmp = out + '.tmp_seed'
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=hdr, restval=''); w.writeheader(); w.writerows(cur + rows)
    os.replace(tmp, out); n += 1; nrows += len(rows)
    seeded.append(dict(rows_file=fn, source=src_csv, arms=todo, rows=len(rows), appended_to_existing=bool(cur_hdr), recost=recost,
                       source_sha256=hashlib.sha256(open(src_csv, 'rb').read()).hexdigest()))
    print(f'seed: {fn}: {len(rows)} rows of {",".join(todo)} -> {out}{" (appended)" if cur_hdr else ""}{" (re-priced: " + price_dir + ")" if recost else ""}')
ss, ds = os.path.join(src, 'state', 'base_uT'), os.path.join(dst, 'state', 'base_uT'); k = 0
for fn in sorted(os.listdir(ss)) if os.path.isdir(ss) else []:
    if fn.endswith('.npy') and not os.path.exists(os.path.join(ds, fn)):
        os.makedirs(ds, exist_ok=True); shutil.copy2(os.path.join(ss, fn), os.path.join(ds, fn)); k += 1
JOBS = {}                     # the job(s) that wrote the source ladder rows: their done markers (job_id, deployed commit)
for fn in sorted(os.listdir(os.path.join(src, 'json'))) if os.path.isdir(os.path.join(src, 'json')) else []:
    if fn.startswith('done_fullT_ladder_') and fn.endswith('.json'):
        try: d = json.load(open(os.path.join(src, 'json', fn))); JOBS[fn] = dict(job_id=d.get('job_id'), deployed_commit=d.get('deployed_commit'), date=d.get('date'))
        except (OSError, ValueError): JOBS[fn] = dict(error='unreadable')
if job and JOBS and not any(str(v.get('job_id')) == job for v in JOBS.values()):
    print(f'seed: WARNING: --seed-job {job} is not among the source done markers {sorted({str(v.get("job_id")) for v in JOBS.values()})}')
os.makedirs(os.path.join(dst, 'json'), exist_ok=True)
with open(os.path.join(dst, 'json', 'seeded_base.json'), 'w') as fh:
    json.dump(dict(source_run=src, seed_arms=arms, seed_job=job, recost=recost, price_dir=(price_dir if recost else None), note=NOTE,
                   date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), files=seeded, states_copied=k, source_jobs=JOBS), fh, indent=1)
print(f'seed: seeded: {",".join(arms)} from {job or src}: {nrows} rows in {n} file(s), {k} val base state(s) copied'
      f'{"; costs re-priced on " + price_dir if recost else ""} (provenance json/seeded_base.json)')
PY
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  JC0="$-"; set +m   # job control: the mseas login profile (~/.bash_profile set -mb) turns it on in the SGE login shell
  echo "jobctl   : shell flags at job start \$-=$JC0 (job control $([[ $JC0 == *m* ]] && echo ON || echo off)); after set +m \$-=$-"
  MS="$(dec "${MS_HEX:-}")"; ARMS="$(dec "${ARMS_HEX:-}")"; TOLS="$(dec "${TOLS_HEX:-}")"; FAMILIES="$(dec "${FAMILIES_HEX:-}")"; FORCE="${FORCE:-0}"
  GROUPS_="$(dec "${GROUPS_HEX:-}")"; ADAPT_GROUPS="$(dec "${ADAPT_HEX:-}")"; COMP="$(dec "${COMP_HEX:-}")"; RC256="${RC256:-0}"
  PRICE_DIR="$(dec "${PRICE_DIR_HEX:-}")"; PFK="$(dec "${PFK_HEX:-}")"; STAGE="${STAGE:-all}"; WITH_ADAPT="${WITH_ADAPT:-0}"
  CELLS="$(dec "${CELLS_HEX:-}")"
  FT_WORK_DIR="$(dec "${FT_WORK_DIR_HEX:-}")"; FT_LOG_DIR="$(dec "${FT_LOG_DIR_HEX:-}")"; FT_PER_ARM="${FT_PER_ARM:-0}"; set_res
  SEED_ARMS="$(dec "${SEED_ARMS_HEX:-}")"; SEED_ARMS="${SEED_ARMS:-base}"; SEED_JOB="${SEED_JOB:-}"; SEED_RECOST="${SEED_RECOST:-0}"
  NOREF_CAP="${NOREF_CAP:-rhem3}"
  [ -n "$PRICE_DIR" ] || die "job started without PRICE_DIR_HEX"
  [ -n "$MS" ] && [ -n "$ARMS" ] && [ -n "$TOLS" ] && [ -n "$GROUPS_" ] && [ -n "$COMP" ] || die "job started without MS_HEX / ARMS_HEX / TOLS_HEX / GROUPS_HEX / COMP_HEX"
  for m in ${MS//,/ }; do [ $((10#$m)) -ge 512 ] || die "M=$m < 512 in the job's M list (256 only through --allow-resolution-check-256)"; done
  THREADS=1
  # -V carried the submit shell's environment: drop HOI_* switches that would silently change the runs; env.sh then re-sets
  # the ones it owns (HOI_BACKEND / HOI_EXPECT_BACKEND / HOI_DATA_BACKEND = banded, HOI_DATA_TRAIN / HOI_DATA_VAL, HOI_REF_DIR)
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads 1, commit, venv, $PYTHON
  # B8: references are never built by this job (evaluate reads the refcache only; missing -> status no_ref)
  [ -n "${HOI_REF_INLINE:-}" ] && echo "WARNING: env.sh set HOI_REF_INLINE=$HOI_REF_INLINE: unset (fullT never builds references)"
  unset HOI_REF_INLINE; export HOI_REF_NOBUILD=1
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  # matplotlib cache: node-local $TMPDIR, else a folder under the results log dir (never the shared home cache)
  if [ -n "${TMPDIR:-}" ]; then MPLCONFIGDIR="$TMPDIR/mpl"; else MPLCONFIGDIR="$LOGDIR/mpl_cache_${JOB_ID:-$$}"; fi
  export MPLCONFIGDIR; mkdir -p "$MPLCONFIGDIR"
  export HOI_DATA="$V3DATA" HOI_MODELS="$BUNDLE/models"; unset HOI_NET_MAP
  crlf_check
  check_arms "$ARMS"
  POOL="${NSLOTS:-${SLOTS:-1}}"
  hoi_banner "MODE=$MODE kind=$KIND" "M=$MS" "arms=$ARMS" "nets=${NETS:-none}" "tols=$TOLS" "families=${FAMILIES:-all}" \
             "groups=$GROUPS_" "with adaptive=$WITH_ADAPT" "adaptive groups=${ADAPT_GROUPS:-none}" "resolution check 256=$RC256" "comparators=$COMP" \
             "pool=$POOL (NSLOTS=${NSLOTS:-unset})" "force=$FORCE" "HOI_DATA=$HOI_DATA" "HOI_MODELS=$HOI_MODELS" \
             "stage=$STAGE" "price dir=$PRICE_DIR" "price family key=${PFK:-identity}"
  # imports + versions: torch (v3 nets load in the scheme), matplotlib (figure)
  MODS="numpy scipy torch matplotlib"
  "$PYTHON" -c 'import sys, importlib
for m in sys.argv[1:]:
    print("import   :", m, importlib.import_module(m).__version__)' $MODS || die "python import of ($MODS) failed"
  import_gate "$PYTHON" job            # stage(-1): before stage 0
  mkdir -p "$RES/csv" "$JSONDIR" "$LOGDIR"; [ "${FT_PER_ARM:-0}" = 1 ] || mkdir -p "$RES/png" "$RES/pdf"
  # provenance: commit + sha256 of every .py of the package, of the bundle copy of this script and of the copy SGE runs ($0)
  TMPD="${TMPDIR:-/tmp}"; SHAF="$TMPD/hoi_${RUN}_${KIND}_${JOB_ID:-$$}.sha"
  trap 'rm -f "$SHAF"' EXIT
  ( cd "$BUNDLE" && { sha256sum "scripts/$NAME"; find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort | xargs sha256sum; } ) > "$SHAF"
  SELF_SHA="$(sha256sum "$SELF" | cut -c1-64)"; SPOOL_SHA="$(sha256sum "$0" | cut -c1-64)"; SPOOL_PATH="$0"
  export SELF_SHA SPOOL_SHA SPOOL_PATH
  echo "deployed : $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
  echo "script   : sha256 $SELF_SHA $SELF (bundle copy)"
  echo "script   : sha256 $SPOOL_SHA $0 (the copy SGE runs)"
  [ "$SELF_SHA" = "$SPOOL_SHA" ] || echo "WARNING: the bundle copy of this script differs from the copy SGE runs (edited after the qsub)"
  echo "sha256 of this script and of $(grep -c '[.]py$' "$SHAF") package .py files:"; sed 's/^/  /' "$SHAF"
  write_json() {   # path stage status rc command
    RUN_NAME="$RUN" KIND="$KIND" NETS="$NETS" MS="$MS" ARMS="$ARMS" TOLS="$TOLS" FAMILIES="$FAMILIES" POOL="$POOL" \
    GROUPS_="$GROUPS_" ADAPT_GROUPS="$ADAPT_GROUPS" RC256="$RC256" COMP="$COMP" CMPDIRS="$CMPDIRS" \
    "$PYTHON" - "$1" "$2" "$3" "$4" "$5" "$SHAF" "$BUNDLE" <<'PY'
import json, os, sys, socket, time, hashlib
p, stage, status, rc, cmd, shaf, bundle = sys.argv[1:8]
sha = {}
for line in open(shaf):
    h, f = line.rstrip('\n').split(None, 1); sha[f.lstrip('*')] = h
nets = {}
for n in filter(None, os.environ.get('NETS', '').split(' ')):
    d = os.path.join(bundle, 'models', n); nets[n] = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        fp = os.path.join(d, f)
        if os.path.isfile(fp): nets[n][f] = hashlib.sha256(open(fp, 'rb').read()).hexdigest()
d = dict(run=os.environ['RUN_NAME'], kind=os.environ['KIND'], stage=stage, status=status, rc=int(rc), command=cmd,
         job_id=os.environ.get('JOB_ID', ''), host=socket.gethostname(), date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         deployed_commit=open(os.path.join(bundle, 'DEPLOYED_COMMIT.txt')).readline().strip(), bundle=bundle,
         args=dict(M=os.environ.get('MS'), arms=os.environ.get('ARMS'), tols=os.environ.get('TOLS'),
                   families=os.environ.get('FAMILIES') or None, pool=os.environ.get('POOL'),
                   groups=os.environ.get('GROUPS_'), adaptive_groups=os.environ.get('ADAPT_GROUPS') or None,
                   allow_resolution_check_256=os.environ.get('RC256') == '1', comparators=os.environ.get('COMP'),
                   comparator_rows_dirs=os.environ.get('CMPDIRS')),
         env={k: os.environ.get(k) for k in ('HOI_DATA', 'HOI_MODELS', 'HOI_ROOT', 'HOI_GIT_HASH', 'HOI_RESULTS', 'HOI_REF_DIR', 'VENV',
                                             'NSLOTS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'HOI_BACKEND')},
         python=sys.version.split()[0], nets=nets, sha256=sha,
         script_sha256=dict(bundle_copy=os.environ.get('SELF_SHA'), spooled_copy=os.environ.get('SPOOL_SHA'), spooled_path=os.environ.get('SPOOL_PATH')),
         hoi_env={k: v for k, v in sorted(os.environ.items()) if k.startswith('HOI_')})
tmp = os.path.join(os.path.dirname(p), '.tmp_' + os.path.basename(p))
with open(tmp, 'w') as fh: json.dump(d, fh, indent=1)
os.replace(tmp, p)
PY
  }
  # comparator rows dirs, resolved by the package (paths.rows_dir under the HOI_RESULTS env.sh set); a test group without one: fatal
  CMPDIRS=""
  for G in ${GROUPS_//,/ } $([ "$RC256" = 1 ] && echo T1 T5); do
    [ "$G" = val ] && continue
    CMPDIR[$G]="$(rows_dir_of "$PYTHON" "$G")"
    [ -n "${CMPDIR[$G]}" ] || die "could not resolve paths.rows_dir('$G') with $PYTHON (HOI_RESULTS=${HOI_RESULTS:-unset})"
    echo "comparators: $G rows dir ${CMPDIR[$G]}"; CMPDIRS="${CMPDIRS:+$CMPDIRS;}$G=${CMPDIR[$G]}"
  done
  if [ "${SEED_BASE:-0}" = 1 ]; then seed_base_rows "$PYTHON" || die "seeding failed (see the seed: lines above)"; fi
  if [ -n "$CELLS" ]; then      # --cells: every label resolves in the plan, BEFORE any run (evaluate check-cells)
    CC=("$PYTHON" -m "$PKGMOD.evaluate" check-cells --cells "$CELLS" --groups "$GROUPS_" --M "$MS"); [ "$RC256" = 1 ] && CC+=(--allow-resolution-check-256)
    "${CC[@]}" || die "--cells $CELLS: check-cells failed (a label does not resolve, or a cell lies outside the plan): nothing run"
  fi
  plan "$PYTHON" "$POOL"
  declare -A RAN=()
  RCMAX=0
  for i in "${!PLAN_TAG[@]}"; do
    tag="${PLAN_TAG[$i]}"; nm="${PLAN_NAME[$i]}"; cmd="${PLAN_CMD[$i]}"; tee_to="${PLAN_TEE[$i]}"
    forced=0; for dp in ${PLAN_DEP[$i]}; do [ -n "${RAN[$dp]:-}" ] && forced=1; done
    if [ "${PLAN_KIND[$i]}" != prices ] && [ "${PLAN_KIND[$i]}" != coverage ] && [ -f "$JSONDIR/done_$tag.json" ] && [ "$FORCE" != 1 ] && [ "$forced" = 0 ]; then
      echo "skip     : $nm (done marker json/done_$tag.json; --force reruns)"; continue
    fi
    miss=""; for f in ${PLAN_REQ[$i]}; do [ -f "$f" ] || miss="$miss $f"; done
    if [ -n "$miss" ]; then
      echo "skip     : $nm (missing input:$miss)"; [ "$RCMAX" -lt 5 ] && RCMAX=5; continue
    fi
    write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" started -1 "$cmd"
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') $nm"
    inv=0
    if [ "${PLAN_KIND[$i]}" = compare ]; then
      G="${PLAN_GROUP[$i]}"; M="${PLAN_M[$i]}"
      set +e; comparator_inventory "$PYTHON" "$G" "$M" "${CMPDIR[$G]}" "$RES/csv/comparator_inventory_${G}_M$M.csv"; inv=$?; set -e
      if [ "$inv" -ne 0 ] && [ "$inv" -ne 4 ]; then
        echo "ERROR: comparator inventory of $G M=$M failed (rc $inv): compare not run"; [ "$inv" -gt "$RCMAX" ] && RCMAX=$inv
        write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" failed "$inv" "$cmd"; continue
      fi
      if [ ! -d "${CMPDIR[$G]}" ]; then
        echo "WARNING: comparator rows dir of $G absent (${CMPDIR[$G]}): compare not run; rerun this job after the comparator job"
        [ "$RCMAX" -lt 4 ] && RCMAX=4
        write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" no_comparators 4 "$cmd"; continue
      fi
      [ "$inv" -eq 4 ] && echo "WARNING: comparators of $G M=$M incomplete (inventory above): compare runs on what exists; no done marker, the next job re-runs it"
    fi
    echo "+ $cmd"
    set +e
    if [ -n "$tee_to" ]; then eval "$cmd" 2>&1 | tee "$tee_to"; rc=${PIPESTATUS[0]}
    elif [ "${PLAN_KIND[$i]}" = prices ] || [ "${PLAN_KIND[$i]}" = coverage ]; then run_watched_stage "$nm" "$cmd"; rc=$?   # stage watchdog: a silent log -> rc 124
    else eval "$cmd"; rc=$?; fi
    set -e
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') $nm exit=$rc"
    RAN[$tag]=1
    [ "$rc" -gt "$RCMAX" ] && RCMAX=$rc
    if [ "${PLAN_KIND[$i]}" = prices ] && [ "$rc" -ne 0 ]; then   # no priced rows without the tables: stop the job
      write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" failed "$rc" "$cmd"; echo "ERROR: stage 0 (prices) failed: nothing evaluated"; break
    fi
    if [ "${PLAN_KIND[$i]}" = coverage ]; then   # never a done marker: the preflight runs in every job
      if [ "$rc" -ne 0 ]; then
        write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" failed "$rc" "$cmd"
        echo "ERROR: price coverage preflight failed (rc $rc$([ "$rc" = 3 ] && echo ': keys MISSING from the price tables, listed above')): no ladder is started"; break
      fi
      write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" covered 0 "$cmd"; continue
    fi
    if [ "$rc" -eq 0 ] && [ "$inv" -eq 4 ]; then
      [ "$RCMAX" -lt 4 ] && RCMAX=4
      write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" partial_comparators 4 "$cmd"
    elif [ "$rc" -eq 0 ]; then write_json "$JSONDIR/done_$tag.json" "$nm" done 0 "$cmd"
    else write_json "$JSONDIR/provenance_${nm}_${JOB_ID:-$$}.json" "$nm" failed "$rc" "$cmd"; fi
  done
  rm -f "$SHAF"
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$RCMAX"; exit $RCMAX
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; SLOTS="${SLOTS:-24}"; VMEM="${VMEM:-}"; DRY_RUN=0; FORCE=0
MS="512,1024,2048"; ARMS="$DEFAULT_ARMS"; TOLS="$DEFAULT_TOLS"; FAMILIES=""
GROUPS_="$DEFAULT_GROUPS"; ADAPT_GROUPS="val"; COMP="$DEFAULT_COMP"; RC256=0; LOOP_NET="n2_v3_loop1"
STAGE=all; PRICE_DIR="$RES0/prices"; PFK=""; WITH_ADAPT=0; ADAPT_SET=0; NOREF_CAP=rhem3; SEED_BASE=0; INLINE=0; CELLS=""
SEED_ARMS=base; SEED_JOB=""; SEED_RECOST=0
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,80p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)  DRY_RUN=1; shift ;;
    --force)    FORCE=1; shift ;;
    --M)        need "$@"; MS="$2"; shift 2 ;;
    --arms)     need "$@"; ARMS="$2"; shift 2 ;;
    --tols)     need "$@"; TOLS="$2"; shift 2 ;;
    --families) need "$@"; FAMILIES="$2"; shift 2 ;;
    --groups)   need "$@"; GROUPS_="$2"; shift 2 ;;
    --adaptive-groups) [ $# -ge 2 ] || die "--adaptive-groups needs a value ('' = none)"; ADAPT_GROUPS="$2"; ADAPT_SET=1; shift 2 ;;
    --with-adaptive) WITH_ADAPT=1; shift ;;
    --comparators) need "$@"; COMP="$2"; shift 2 ;;
    --allow-resolution-check-256) RC256=1; shift ;;
    --no-ref-cap) need "$@"; NOREF_CAP="$2"; shift 2 ;;
    --loop-net) need "$@"; LOOP_NET="$2"; shift 2 ;;
    --slots)    need "$@"; SLOTS="$2"; shift 2 ;;
    --pe)       need "$@"; PE="$2"; shift 2 ;;
    --queue)    need "$@"; QUEUE="$2"; shift 2 ;;
    --vmem)     need "$@"; VMEM="$2"; shift 2 ;;
    --stage)    need "$@"; STAGE="$2"; shift 2 ;;
    --price-dir) need "$@"; PRICE_DIR="$2"; shift 2 ;;
    --price-family-key) need "$@"; PFK="$2"; shift 2 ;;
    --run-tag)  need "$@"; RUN_TAG="$2"; shift 2 ;;
    --seed-base) SEED_BASE=1; shift ;;
    --cells)     need "$@"; CELLS="$2"; shift 2 ;;
    --seed-arms) need "$@"; SEED_ARMS="$2"; SEED_BASE=1; shift 2 ;;
    --seed-job)  need "$@"; SEED_JOB="$2"; shift 2 ;;
    --seed-recost) SEED_RECOST=1; shift ;;
    --inline)   INLINE=1; shift ;;
    --work-dir) need "$@"; FT_WORK_DIR="$2"; shift 2 ;;
    --log-dir)  need "$@"; FT_LOG_DIR="$2"; shift 2 ;;
    --per-arm-plots) FT_PER_ARM=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
case "$SLOTS" in ''|*[!0-9]*|0) die "--slots must be a positive integer" ;; esac
[[ "$MS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--M takes a comma list of integers, e.g. 512,1024,2048"
for m in ${MS//,/ }; do [ $((10#$m)) -ge 512 ] || die "--M $m: every M must be >= 512 (Sanaa, 21 Oct; default 512,1024,2048). M = 256 enters only through --allow-resolution-check-256 (T1, T5, evaluation only)"; done
[[ "$GROUPS_" =~ ^[A-Za-z0-9]+(,[A-Za-z0-9]+)*$ ]] || die "--groups takes a comma list, e.g. val,T1hiM,T5hiM"
for g in ${GROUPS_//,/ }; do case "$g" in val|T1hiM|T5hiM) ;; T1|T5) die "--groups $g: T1 / T5 enter only through --allow-resolution-check-256 (M = 256)" ;; *) die "--groups $g: allowed val, T1hiM, T5hiM" ;; esac; done
[ "$ADAPT_SET" = 1 ] && [ "$WITH_ADAPT" != 1 ] && [ -n "$ADAPT_GROUPS" ] && die "--adaptive-groups needs --with-adaptive (adaptive is off by default: fixed-dt ladders only)"
[ "$WITH_ADAPT" = 1 ] || ADAPT_GROUPS=""
[ -z "$ADAPT_GROUPS" ] || [[ "$ADAPT_GROUPS" =~ ^[A-Za-z0-9]+(,[A-Za-z0-9]+)*$ ]] || die "--adaptive-groups takes a comma list, e.g. val"
for g in ${ADAPT_GROUPS//,/ }; do case ",$GROUPS_," in *",$g,"*) ;; *) die "--adaptive-groups $g is not in --groups $GROUPS_" ;; esac; done
[[ "$COMP" =~ ^[A-Za-z0-9_.+-]+( [A-Za-z0-9_.+-]+)*$ ]] || die "--comparators takes a space-separated scheme list"
[[ "$TOLS" =~ ^[0-9.eE+-]+(,[0-9.eE+-]+)*$ ]] || die "--tols takes a comma list of numbers, e.g. 1e-4,1e-6"
[ -z "$FAMILIES" ] || [[ "$FAMILIES" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || die "--families takes a comma list, e.g. F3,F4"
case "$NOREF_CAP" in rhem3|comparators|ladder) ;; *) die "--no-ref-cap must be rhem3, comparators or ladder (got '$NOREF_CAP')" ;; esac
case "$STAGE" in all|prices|eval|plots) ;; *) die "--stage must be all, prices, eval or plots (got '$STAGE')" ;; esac
[ "$STAGE" = plots ] && FORCE=1      # replot only: the summarize / compare / figure done markers are ignored
[ -z "$PFK" ] || [[ "$PFK" =~ ^[A-Za-z0-9_]+=[A-Za-z0-9_]+(,[A-Za-z0-9_]+=[A-Za-z0-9_]+)*$ ]] || die "--price-family-key takes family=table pairs, e.g. F6=F1,F5=F5"
[ -z "$RUN_TAG" ] || [[ "$RUN_TAG" =~ ^[A-Za-z0-9]+(_[A-Za-z0-9]+)*$ ]] || die "--run-tag takes a plain name (letters, digits, single underscores), e.g. NN2only_nobk_20261022 (got '$RUN_TAG')"
[ "$SEED_BASE" = 1 ] && [ -z "$RUN_TAG" ] && die "--seed-base needs --run-tag (the untagged folder is the source, never the target)"
if [ -n "$CELLS" ]; then
  [[ "$CELLS" == /* ]] || die "--cells must be an absolute path (got '$CELLS')"
  [ -f "$CELLS" ] || die "--cells $CELLS: no such file"
  [ "$WITH_ADAPT" = 1 ] && die "--cells restricts the fixed-dt ladder only: not with --with-adaptive"
fi
[[ "$SEED_ARMS" =~ ^[A-Za-z0-9_.+-]+(,[A-Za-z0-9_.+-]+)*$ ]] || die "--seed-arms takes a comma list of arm keys, e.g. base,est,NE,NEloop"
[ -z "$SEED_JOB" ] || [[ "$SEED_JOB" =~ ^[A-Za-z0-9_.-]+$ ]] || die "--seed-job takes a plain job id (got '$SEED_JOB')"
[ "$SEED_RECOST" = 1 ] && [ "$SEED_BASE" != 1 ] && die "--seed-recost needs --seed-base / --seed-arms"
[ -z "$FT_WORK_DIR" ] || [[ "$FT_WORK_DIR" == /* ]] || die "--work-dir must be an absolute path (got '$FT_WORK_DIR')"
[ -z "$FT_LOG_DIR" ] || [[ "$FT_LOG_DIR" == /* ]] || die "--log-dir must be an absolute path (got '$FT_LOG_DIR')"
set_res
[[ "$PRICE_DIR" == /* ]] || die "--price-dir must be an absolute path (got '$PRICE_DIR')"
[ -f "$VENV/bin/activate" ] || die "VENV='$VENV' has no bin/activate"
for f in "$SELF" "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" "$BUNDLE/HighOrderIntegration/ml/$RUN/evaluate.py" \
         "$BUNDLE/HighOrderIntegration/integrators/registry.py"; do
  [ -f "$f" ] || die "$f is missing"
done
crlf_check
# the in-loop setting (Sanaa: BOTH settings evaluated): arm NEloop with the in-loop retrained N2, only when that net is finished
if [ "$LOOP_NET" != none ]; then
  [[ "$LOOP_NET" =~ ^[A-Za-z0-9_.-]+$ ]] || die "--loop-net '$LOOP_NET' is not a model name"
  d="$BUNDLE/models/$LOOP_NET"
  if [[ ";$ARMS" == *";NEloop="* ]]; then echo "in-loop  : arm NEloop already in --arms (kept as given)"
  elif [ -f "$d/manifest.json" ] && [ -f "$d/weights.pt" ] && grep -Eq '"framework"[[:space:]]*:[[:space:]]*"torch"' "$d/manifest.json"; then
    ARMS="$ARMS;NEloop=rHEM3-est:pass_net=$LOOP_NET,est_model=n3_v3,E1=0.1"; echo "in-loop  : arm NEloop added (pass_net=$LOOP_NET)"
  else echo "in-loop  : arm NEloop SKIPPED: models/$LOOP_NET has no finished torch net (manifest.json naming torch + weights.pt); out-of-loop arms only"
  fi
fi
check_arms "$ARMS"
if [ "$SEED_BASE" = 1 ]; then for a in ${SEED_ARMS//,/ }; do [[ ";$ARMS" == *";$a="* ]] || die "--seed-arms $a is not an arm of --arms (a seeded arm must be evaluated too)"; done; fi
MEM=(); [ -n "$VMEM" ] && MEM=(-l "h_vmem=$VMEM")
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,SLOTS=$SLOTS,FORCE=$FORCE,MS_HEX=$(enc "$MS"),ARMS_HEX=$(enc "$ARMS"),TOLS_HEX=$(enc "$TOLS"),FAMILIES_HEX=$(enc "$FAMILIES"),GROUPS_HEX=$(enc "$GROUPS_"),ADAPT_HEX=$(enc "$ADAPT_GROUPS"),COMP_HEX=$(enc "$COMP"),RC256=$RC256,NOREF_CAP=$NOREF_CAP,WITH_ADAPT=$WITH_ADAPT,STAGE=$STAGE,PRICE_DIR_HEX=$(enc "$PRICE_DIR"),PFK_HEX=$(enc "$PFK"),RUN_TAG=$RUN_TAG,SEED_BASE=$SEED_BASE,SEED_ARMS_HEX=$(enc "$SEED_ARMS"),SEED_JOB=$SEED_JOB,SEED_RECOST=$SEED_RECOST,CELLS_HEX=$(enc "$CELLS"),FT_WORK_DIR_HEX=$(enc "$FT_WORK_DIR"),FT_LOG_DIR_HEX=$(enc "$FT_LOG_DIR"),FT_PER_ARM=$FT_PER_ARM"
Q=(qsub -N "${RUN}_${KIND}${RUN_TAG:+_$RUN_TAG}" -pe "$PE" "$SLOTS" -q "$QUEUE" "${MEM[@]}" -o "$LOGDIR/${RUN}_${KIND}${RUN_TAG:+_$RUN_TAG}.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
# the ONE-job rule (Sanaa, 21 Oct): no array, no hold, exactly one qsub in this file's submit path
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*) echo "ERROR: internal: the qsub line has -t or -hold_jid" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "=================================================================="
echo "${RUN}_${KIND}  (ONE job, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
echo "  M        : $MS   tols $TOLS   families ${FAMILIES:-all}   force $FORCE"
echo "  groups   : $GROUPS_   adaptive: $([ "$WITH_ADAPT" = 1 ] && echo "ON (--with-adaptive) on ${ADAPT_GROUPS:-none}" || echo "OFF (fixed-dt ladders only; --with-adaptive)")"
echo "  refs     : refcache only, never built at M >= 512 (HOI_REF_INLINE unset, HOI_REF_NOBUILD=1; missing -> status no_ref, Nt cap --no-ref-cap $NOREF_CAP)"
echo "  val      : exact = the rHEM3 base arm (err_vs_base), no Radau"
echo "  res-check: $([ "$RC256" = 1 ] && echo "ON: T1 and T5 at M = 256 (evaluation only, existing comparator rows; M = 256 Radau refs built in-job into the refcache)" || echo "off (--allow-resolution-check-256)")"
echo "  compare  : $COMP"
echo "  stage    : $STAGE   (stage 0 = price tables, ALONE before the evaluation; prices dir $PRICE_DIR; family key ${PFK:-identity})"
echo "  watchdog : $(watchdog_setting)"
echo "  arms     : $ARMS"
echo "  nets     : ${NETS:-none}"
echo "  slots    : -pe $PE $SLOTS on $QUEUE (evaluate pool of $SLOTS single-threaded workers)"
echo "  memory   : ${VMEM:+h_vmem=$VMEM}${VMEM:-not requested (queue default)}"
echo "  venv     : $VENV"
if [ "$FT_PER_ARM" = 1 ]; then echo "  results  : work root $RES/{csv,json,state}/ (rows, ledger sidecars, base states, done markers; no canvas: --per-arm-plots); log $LOGDIR/"
else echo "  results  : $RES/{csv,png,pdf,json,log}/"; fi
[ -n "$CELLS" ] && echo "  cells    : $CELLS ($(grep -c '"label"' "$CELLS") cells; the ladder runs ONLY these (setting, N_t) rungs, no floor stop)"
[ -n "$RUN_TAG" ] && echo "  run tag  : $RUN_TAG (untagged folder $RES0 never written$([ "$SEED_BASE" = 1 ] && echo "; seeded: $SEED_ARMS from ${SEED_JOB:-it} in the job$([ "$SEED_RECOST" = 1 ] && echo ", re-priced on $PRICE_DIR")"))"
echo "=================================================================="
cd "$BUNDLE"
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  echo "job-side commands (pool = \$NSLOTS = $SLOTS; a stage with json/done_<tag>.json is skipped unless --force or its input stage reran):"
  # comparator rows dirs: the package's own paths.rows_dir under the HOI_RESULTS env.sh sets (resolved in a subshell)
  for G in ${GROUPS_//,/ } $([ "$RC256" = 1 ] && echo T1 T5); do
    [ "$G" = val ] && continue
    CMPDIR[$G]="$( ( set +e; source "$BUNDLE/scripts/env.sh" >/dev/null 2>&1; rows_dir_of "${PYTHON:-$VENV/bin/python}" "$G" ) )"
    if [ -z "${CMPDIR[$G]}" ]; then echo "  comparators $G: rows dir NOT RESOLVED here (the job resolves it after env.sh)"; continue; fi
    if [ -d "${CMPDIR[$G]}" ]; then
      echo "  comparators $G: ${CMPDIR[$G]}"
      for M in $([ "$G" = T1 ] || [ "$G" = T5 ] && echo 256 || echo "${MS//,/ }"); do
        line=""; for sc in $COMP; do n=$(find "${CMPDIR[$G]}" -maxdepth 1 -name "*__N${M}_*__${sc}.csv" 2>/dev/null | wc -l); line="$line $sc=$((n))"; done
        echo "      M=$M row files:$line"
      done
    else echo "  comparators $G: ${CMPDIR[$G]} ABSENT (compare is skipped and logged until the comparator job writes it)"; fi
  done
  GPY="$(gate_python)" || die "dry run: no python found for the stage(-1) import gate"
  import_gate "$GPY" dry
  plan python3 "$SLOTS"
  for i in "${!PLAN_TAG[@]}"; do
    t="${PLAN_TAG[$i]}"; s=""
    [ "${PLAN_KIND[$i]}" != prices ] && [ -f "$JSONDIR/done_$t.json" ] && [ "$FORCE" != 1 ] && s="   [SKIP if inputs unchanged: done marker exists]"
    [ "${PLAN_KIND[$i]}" = prices ] && s="   (stage 0: ALONE, sequential, single thread; base tables present are reused, missing net / feature keys of the arms are appended)"
    [ "${PLAN_KIND[$i]}" = coverage ] && s="   (preflight, every job, no done marker: rc 3 = keys missing -> the job stops before any ladder)"
    [ -n "${PLAN_TEE[$i]}" ] && s="   (stdout also -> ${PLAN_TEE[$i]})$s"
    [ "${PLAN_KIND[$i]}" = compare ] && echo "  [inventory_${PLAN_GROUP[$i]}_M${PLAN_M[$i]}] comparator inventory -> $RES/csv/comparator_inventory_${PLAN_GROUP[$i]}_M${PLAN_M[$i]}.csv (done marker withheld while incomplete)"
    echo "  [${PLAN_NAME[$i]}] ${PLAN_CMD[$i]}$s"
  done
  # the coverage preflight against the real price dir now (tables read only; nets loaded, no timing); never fatal in a dry run
  if [ "$STAGE" != plots ]; then   # replot only: no price table is read or touched
  if [ -n "$CELLS" ]; then
    CC=("$GPY" -m "$PKGMOD.evaluate" check-cells --cells "$CELLS" --groups "$GROUPS_" --M "$MS"); [ "$RC256" = 1 ] && CC+=(--allow-resolution-check-256)
    set +e; ( cd "$BUNDLE" && PYTHONPATH="$BUNDLE${PYTHONPATH:+:$PYTHONPATH}" "${CC[@]}" ) 2>&1 | tail -2 | sed 's/^/  cells check: /'; ccrc=${PIPESTATUS[0]}; set -e
    [ "$ccrc" = 0 ] || echo "  cells check: WOULD FAIL (rc $ccrc): the job refuses to start"
  fi
  echo "price coverage now (gate python $GPY, price dir $PRICE_DIR; the job re-runs it after stage 0):"
  CV=("$GPY" -m "$PKGMOD.evaluate" price-coverage --groups "$GROUPS_" --M "$MS" --price-dir "$PRICE_DIR" --arms "$ARMS" --static-only)   # login node: static enumeration, no time step
  [ -n "$PFK" ] && CV+=(--price-family-key "$PFK"); [ -n "$FAMILIES" ] && CV+=(--families "$FAMILIES"); [ "$RC256" = 1 ] && CV+=(--allow-resolution-check-256)
  TO=(); command -v timeout >/dev/null 2>&1 && TO=(timeout 600)
  set +e
  ( cd "$BUNDLE" && PYTHONPATH="$BUNDLE${PYTHONPATH:+:$PYTHONPATH}" HOI_MODELS="$BUNDLE/models" HOI_DATA="$V3DATA" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1       OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg "${TO[@]}" "${CV[@]}" ) 2>&1 | sed 's/^/    /'
  cvrc=${PIPESTATUS[0]}
  set -e
  case "$cvrc" in
    0) echo "  price coverage: OK (every key the arms can emit is priced)" ;;
    3) echo "  price coverage: WOULD FAIL (rc 3: keys missing, listed above; stage 0 of the job appends them, the job-side preflight re-checks)" ;;
    *) echo "  price coverage: could not be checked here (rc $cvrc; the job-side preflight is authoritative)" ;;
  esac
  fi
  echo "(dry run: nothing submitted; qsub calls that would be made: 1)"
  exit 0
fi
if [ "$INLINE" = 1 ]; then   # --inline: the job side runs HERE (inside an enclosing job), no qsub; same variables as the qsub -v list
  echo "inline   : no qsub; the job side runs in this shell (MODE=job, pool --slots $SLOTS)"
  mkdir -p "$LOGDIR"; IFS=',' read -ra KV <<< "$VARS"
  env "${KV[@]}" NSLOTS="$SLOTS" bash "$SELF"; exit $?
fi
mkdir -p "$LOGDIR"
count_qsub
OUT="$("${Q[@]}")" || { echo "ERROR: qsub refused the job: $OUT" >&2; exit 1; }
[ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: $NQSUB qsub calls" >&2; exit 3; }
ID="$(echo "$OUT" | head -1 | cut -d. -f1)"
case "$ID" in ''|*[!0-9]*) echo "ERROR: qsub returned no job id: $OUT" >&2; exit 1 ;; esac
cat <<EOF
submitted: job $ID  (qsub calls made: 1)
Watch:   qstat -u \$USER        tail -f $LOGDIR/${RUN}_${KIND}${RUN_TAG:+_$RUN_TAG}.$ID.log
Results: $RES/{csv,png,pdf,json,log}/
EOF
echo "JOBID ${RUN}_${KIND}${RUN_TAG:+_$RUN_TAG} $ID"
