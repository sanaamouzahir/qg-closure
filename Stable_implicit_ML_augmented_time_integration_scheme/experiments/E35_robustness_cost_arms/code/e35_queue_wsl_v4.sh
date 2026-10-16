#!/bin/bash
# E35 laptop queue runner v4 (2026-10-15 23:20, Opus code lane; LOG [INCIDENT] 23:20).  NOT LAUNCHED.  Adopt only after
# v3 (pid 11050) exits naturally (QUEUE EMPTY or STOP_E35); never swap a running runner (bash reads scripts incrementally).
# Items: code/queue_E35.txt ('<est_gb> <tag> <args>'); lines starting with '#' are skipped (#HELD_E36, #HELD_ORCD, notes).
#
# v4 = v3 + the laptop RAM rule as a machine check (second occurrence: rep_L1_x10_j198_fail_R2 admitted twice by v3's
# gate need <= MemAvailable, no margin, no cap; each attempt paused 90 min and was yield-killed, ~2 h lost per loop):
#   (a) admission: need_MB + MARGIN_MB (1536) <= MemAvailable      (v3: need_MB <= MemAvailable)
#   (b) refusal:   need_MB > MemTotal - MARGIN_MB -> never started on this laptop; logged REFUSE, skipped (not marked
#                  failed or done) -> move it to ORCD or hold it with '#HELD_ORCD ' in the queue file.
#   (c) cap:       every item runs under `systemd-run --user --scope -q -p MemoryMax=<need_MB + MARGIN_MB>M` (same
#                  mechanism as X4 x4_eform_run.sh, MemoryMax=2400M).  A breach of the cap is reclaimed into swap and,
#                  if that fails, OOM-killed by the kernel inside the scope (rc 137 -> queue_E35.failed, not retried):
#                  an under-declared estimate then fails once instead of looping.
# Static check of the queue against (b): python3 check_e35_queue.py (run it before adopting v4 and after every queue edit).
# Everything else is v3 unchanged: skip-ahead, barriers (chk_*, e35_tables.py), save->replay dependency, parked
# (queue_E35.moved), named-lane priority yield, PAUSE (SIGSTOP) < 768 MB / RESUME >= 1536 MB, yield on true pressure or
# after PAUSE_MAX_MIN, jaxlib gate, winbig start deferral, STOP_E35 file.  need_MB = max(1536, est_gb*1024) as in v3.
# Dry run: E35_DRYRUN=<free MB> bash e35_queue_wsl_v4.sh
cd "$(dirname "$0")"
PY=$HOME/venvs/u1wsl/bin/python
export PYTHONPATH=/mnt/c/Users/mouza/u1reg/stock/src
MARGIN_MB=${MARGIN_MB:-1536}
PAUSE_MB=${PAUSE_MB:-768}; RESUME_MB=${RESUME_MB:-1536}; PAUSE_MAX_MIN=${PAUSE_MAX_MIN:-90}
swapfreemb() { awk '/SwapFree/ {printf "%d", $2/1024}' /proc/meminfo; }
totalmb() { awk '/MemTotal/ {printf "%d", $2/1024}' /proc/meminfo; }
WINBIG_KB=${WINBIG_KB:-1536000}
winbig() {
  local t i
  for i in 1 2 3 4 5; do
    t=$(timeout 10 tasklist.exe /FI "IMAGENAME eq python.exe" /FO CSV /NH 2>/dev/null </dev/null); [ $? -eq 0 ] && break
    t=UNKNOWN; sleep 60
  done
  if [ "$t" = UNKNOWN ]; then echo 99; return; fi
  printf "%s" "$t" | tr -d "\r" | awk -F'","' -v lim="$WINBIG_KB" '{m=$5; gsub(/[^0-9]/,"",m); if (m+0 > lim) c++} END {print c+0}'
}
wslnamed() { pgrep -af "python" | grep -E "(l1_|a1_|a2_|a5_|x1_|e[0-9][0-9]?_)[A-Za-z0-9_]*\.py" | grep -vE "e35_" | grep -vc pgrep; }
others() { echo $(( $(winbig) + $(wslnamed) )); }
freemb() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
jaxok() { "$PY" -c "import jaxlib._jax" >/dev/null 2>&1 && echo 1 || echo 0; }
pick() {  # $1 = free MB, $2 = MemTotal MB -> "RUN|tag|need|head|hneed|args" | "WAIT|||head|hneed" | "EMPTY"
  # an item is admissible iff need + margin <= free; items with need > total - margin are refused (skipped, see refused()).
  awk -v free="$1" -v total="$2" -v margin="$MARGIN_MB" '
    FILENAME == "queue_E35.done"   { if ($2 == "rc=0") ok[$1] = 1; next }
    FILENAME == "queue_E35.failed" { bad[$0] = 1; next }
    FILENAME == "queue_E35.moved"  { if ($2 == "MOVED_TO_ORCD") mv[$1] = 1; next }
    $1 == "" || $1 ~ /^#/ { next }
    $3 == "e35_save.py" { hassave[$4] = 1 }
    { tag = $2; if (ok[tag] || bad[tag] || mv[tag]) next
      if ($3 == "e35_replay.py" && hassave[$5] && !ok["save_" $5] && !ok["chk_save_" $5]) next
      need = $1 * 1024; if (need < 1536) need = 1536; need = int(need)
      if (need > total - margin) next
      args = $0; sub(/^[^ ]+ +[^ ]+ +/, "", args)
      if (head == "") { head = tag; hneed = need }
      if (tag ~ /^chk_/ || $3 == "e35_tables.py") { if (tag == head && need + margin <= free) sel = 1; exit }
      if (need + margin <= free) { sel = 1; exit } }
    END { if (sel) print "RUN|" tag "|" need "|" head "|" hneed "|" args
          else if (head != "") print "WAIT|||" head "|" hneed
          else print "EMPTY" }' queue_E35.done queue_E35.failed queue_E35.moved queue_E35.txt
}
refused() {  # pending (not done/failed/parked, not commented) items that can never be admitted on this machine
  awk -v total="$1" -v margin="$MARGIN_MB" '
    FILENAME == "queue_E35.done"   { if ($2 == "rc=0") ok[$1] = 1; next }
    FILENAME == "queue_E35.failed" { bad[$0] = 1; next }
    FILENAME == "queue_E35.moved"  { if ($2 == "MOVED_TO_ORCD") mv[$1] = 1; next }
    $1 == "" || $1 ~ /^#/ { next }
    { if (ok[$2] || bad[$2] || mv[$2]) next
      need = $1 * 1024; if (need < 1536) need = 1536; need = int(need)
      if (need > total - margin) printf "%s(%d) ", $2, need }' queue_E35.done queue_E35.failed queue_E35.moved queue_E35.txt
}
mkdir -p ../logs
touch queue_E35.done queue_E35.failed queue_E35.moved
T=$(totalmb)
if [ -n "${E35_DRYRUN:-}" ]; then
  pick "$E35_DRYRUN" "$T"
  echo "MemTotal=$T MB margin=$MARGIN_MB MB max_admissible_need=$((T - MARGIN_MB)) MB"
  echo "REFUSED (need > MemTotal - margin): $(refused "$T")"
  echo "jaxok=$(jaxok) winbig=$(winbig) wslnamed=$(wslnamed) start_gate=$(others) WINBIG_KB=$WINBIG_KB"
  exit 0
fi
command -v systemd-run >/dev/null || { echo "$(date +%FT%T) FATAL: systemd-run not found - v4 refuses to run uncapped"; exit 3; }
while true; do
  [ -e STOP_E35 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  r=$(refused "$T"); [ -n "$r" ] && echo "$(date +%FT%T) REFUSE (need > MemTotal $T - margin $MARGIN_MB MB; hold with #HELD_ORCD or park): $r"
  while true; do
    o=$(others); f=$(freemb)
    IFS='|' read -r st next nneed head hneed nargs <<< "$(pick "${f:-0}" "$T")"
    [ "$st" = "EMPTY" ] && { echo "$(date +%FT%T) QUEUE EMPTY (parked: $(awk '{printf "%s ", $1}' queue_E35.moved); refused: $(refused "$T"))"; exit 0; }
    j=1; [ "$o" = "0" ] && [ "$st" = "RUN" ] && j=$(jaxok)
    [ "$o" = "0" ] && [ "$st" = "RUN" ] && [ "$j" = "1" ] && break
    [ "$st" = "RUN" ] && { head=$next; hneed=$nneed; }
    [ "$j" != "1" ] && echo "$(date +%FT%T) WAIT $head: jaxlib native module BLOCKED (Windows App Control?) - not starting anything"
    echo "$(date +%FT%T) WAIT $head (L1/L-A/X1 python procs: $o, free RAM: $f MB, need $hneed + margin $MARGIN_MB MB)"
    sleep 300
    [ -e STOP_E35 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  done
  [ "$next" != "$head" ] && echo "$(date +%FT%T) SKIP-AHEAD $next (need $nneed MB) runs before $head (need $hneed MB, free RAM $f MB)"
  cap=$((nneed + MARGIN_MB))
  echo "$(date +%FT%T) RUN $next ($nargs) MemAvailable $f MB >= need $nneed + margin $MARGIN_MB; MemoryMax=${cap}M"
  # --scope: systemd-run registers the scope and execs the command in place, so $! is the python PID (STOP/CONT/kill
  # below act on the item itself, as in v3).  No /usr/bin/time wrapper for that reason.
  E35_TAG="$next" systemd-run --user --scope -q -p MemoryMax=${cap}M $PY -u -W ignore $nargs --e35tag "$next" > "../logs/$next.out" 2>&1 &
  pid=$!
  yielded=0; paused=0; pmin=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    o=$(wslnamed); f=$(freemb); s=$(swapfreemb)
    [ $paused -eq 1 ] && pmin=$((pmin + 1))
    case "${f:-x}${s:-x}" in ''|*[!0-9]*) echo "$(date +%FT%T) WARN $next: unreadable meminfo (MemAvailable '$f', SwapFree '$s'), no action"; continue;; esac
    why=""
    [ "$o" != "0" ] && why="WSL-side named lane procs: $o"
    [ -z "$why" ] && [ $((f + s)) -lt $PAUSE_MB ] && why="true RAM pressure: MemAvailable $f MB + SwapFree $s MB < $PAUSE_MB MB"
    [ -z "$why" ] && [ $paused -eq 1 ] && [ $pmin -ge $PAUSE_MAX_MIN ] && why="paused $pmin min >= $PAUSE_MAX_MIN"
    if [ -n "$why" ]; then
      kill $pid 2>/dev/null; [ $paused -eq 1 ] && kill -CONT $pid 2>/dev/null
      echo "$(date +%FT%T) YIELD $next ($why; MemAvailable $f MB): stopped own PID $pid; stays queued"
      yielded=1
      break
    fi
    if [ $paused -eq 0 ] && [ "$f" -lt $PAUSE_MB ]; then
      kill -STOP $pid 2>/dev/null && { paused=1; pmin=0; echo "$(date +%FT%T) PAUSE $next (MemAvailable $f MB < $PAUSE_MB, SwapFree $s MB): SIGSTOP own PID $pid"; }
    elif [ $paused -eq 1 ] && [ "$f" -ge $RESUME_MB ]; then
      kill -CONT $pid 2>/dev/null; paused=0
      echo "$(date +%FT%T) RESUME $next (MemAvailable $f MB >= $RESUME_MB, paused $pmin min): SIGCONT own PID $pid"
    fi
  done
  wait $pid 2>/dev/null
  rc=$?
  [ $yielded -eq 1 ] && continue
  [ $rc -eq 137 ] && echo "$(date +%FT%T) NOTE $next rc=137: SIGKILL, most likely the MemoryMax=${cap}M cap (estimate too low) - raise the estimate or move to ORCD"
  echo "$(date +%FT%T) END $next rc=$rc"
  echo "$next rc=$rc" >> queue_E35.done
  [ $rc -ne 0 ] && echo "$next" >> queue_E35.failed
  case "$next" in chk_*) [ $rc -ne 0 ] && { echo "$(date +%FT%T) STOP: gate check $next failed (rc=$rc) - report to the code lane, run nothing else"; exit 2; };; esac
done
