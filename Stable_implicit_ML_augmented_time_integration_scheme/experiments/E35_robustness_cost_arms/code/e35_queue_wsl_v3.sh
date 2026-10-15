#!/bin/bash
# E35 laptop queue runner (for the Sonnet launcher).  Items: code/queue_E35.txt ('<est_gb> <tag> <args>').
# Priority (Sanaa / SPEC_INDEX v3 row 6b): L-A2 section 2b and the X1 improvement queue go BEFORE E35.  An item STARTS only
# when no L1 / L-A / X1 python process is running AND free RAM >= max(1.5 GB, the item's estimate); while it runs, if a
# WSL-side L1 / L-A / X1 / E-lane python process appears or free RAM drops below 0.75 GB, the item is stopped (Windows-side
# python.exe defer starts only, see winbig below) (own PIDs only, found by the
# item's unique tag in the command line, stopped by numeric PID) and stays queued (it restarts from scratch later).
# Done = a marker line in code/queue_E35.done ('<tag> rc=<rc>'); rc != 0 -> queue_E35.failed (not retried).  Re-reads the
# queue after every item.  Below-normal priority is set inside every E35 process (e35_common.set_cpu_policy).
# Stop the queue: touch code/STOP_E35 (checked between items).
# Skip-ahead (2026-10-15, coordinator): the item that STARTS is the first eligible one whose RAM need fits the current free
# RAM, so a RAM-WAITing item no longer blocks smaller items behind it.  Eligible = not done / failed / parked; a replay
# ('e35_replay.py rep|rk3 <SAVE>') only after save_<SAVE> (or chk_save_<SAVE>) has rc=0 when the queue has that save (saves precede replays in the file).  Barriers (never jump, nothing
# jumps them): chk_* gate checks and e35_tables.py.  Parked: '<tag> MOVED_TO_ORCD ...' in code/queue_E35.moved (not run
# here; its replays stay blocked until its save has rc=0 in queue_E35.done).  Dry run: E35_DRYRUN=<free MB> bash e35_queue.sh
cd "$(dirname "$0")"
PY=$HOME/venvs/u1wsl/bin/python
export PYTHONPATH=/mnt/c/Users/mouza/u1reg/stock/src
# 2026-10-15 15:49 gate split (Opus judgment lane, LOG [DECISION+CODE] 15:49): wall time on the laptop is NOT a reported
# metric (spec: f and counted f-equivalents only), so CPU contention does not invalidate results; the gate protects RAM
# and the 6b priority only.  winbig = Windows python.exe with working set > WINBIG_KB (default 1.5 GB; tasklist shows no
# command line, so small X3/X4 lane checks ~0.5 GB no longer count); it defers STARTS only and never stops a running item.
# v2 (2026-10-15, coordinator): lo1_ removed from wslnamed - L-O1 may run beside E35 under its own RAM rule (lo1_queue_wsl_v2.sh);
# the low-RAM stop (< 768 MB) stays.  wslnamed = WSL-side other-lane python identified by script name; it defers starts AND stops a running item (priority).
# v3 (2026-10-15 16:50, Opus lane; LOG [INCIDENT] 16:50): low RAM PAUSES the running item instead of killing it.  The 16:26
# loss (save_KHm64_x200, 34 min) came from a 7-min X3 WSL check (check_perstep.py, peak RSS 3.46 GB) that the name gate does
# not see; the save itself was within its declared need.  MemAvailable < PAUSE_MB (768) -> SIGSTOP the item (its pages can go
# to WSL swap, 8 GB); MemAvailable >= RESUME_MB (1536) -> SIGCONT.  The item is killed (yield, stays queued) only under TRUE
# pressure: MemAvailable + SwapFree < PAUSE_MB, or paused longer than PAUSE_MAX_MIN (90).  Named-lane priority yield unchanged.
PAUSE_MB=${PAUSE_MB:-768}; RESUME_MB=${RESUME_MB:-1536}; PAUSE_MAX_MIN=${PAUSE_MAX_MIN:-90}
swapfreemb() { awk '/SwapFree/ {printf "%d", $2/1024}' /proc/meminfo; }
WINBIG_KB=${WINBIG_KB:-1536000}
winbig() {
  # no powershell (hung when detached). tasklist.exe with timeout; unknown after 5 tries -> 99 (wait); never hang.
  local t i
  for i in 1 2 3 4 5; do
    t=$(timeout 10 tasklist.exe /FI "IMAGENAME eq python.exe" /FO CSV /NH 2>/dev/null </dev/null); [ $? -eq 0 ] && break
    t=UNKNOWN; sleep 60
  done
  if [ "$t" = UNKNOWN ]; then echo 99; return; fi
  printf "%s" "$t" | tr -d "" | awk -F'","' -v lim="$WINBIG_KB" '{m=$5; gsub(/[^0-9]/,"",m); if (m+0 > lim) c++} END {print c+0}'
}
wslnamed() { pgrep -af "python" | grep -E "(l1_|a1_|a2_|a5_|x1_|e[0-9][0-9]?_)[A-Za-z0-9_]*\.py" | grep -vE "e35_" | grep -vc pgrep; }
others() { echo $(( $(winbig) + $(wslnamed) )); }   # start gate
freemb() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
jaxok() {  # 2026-10-15 incident: Windows Smart App Control blocked jaxlib DLLs after a restart -> every item rc=1 in ~65 s.
  # Gate: an item starts only if the venv can load jaxlib's native module; otherwise WAIT (nothing is marked failed).
  "$PY" -c "import jaxlib._jax" >/dev/null 2>&1 && echo 1 || echo 0
}
pick() {  # $1 = free MB -> "RUN|tag|need|head|hneed|args" | "WAIT|||head|hneed" | "EMPTY"
  awk -v free="$1" '
    FILENAME == "queue_E35.done"   { if ($2 == "rc=0") ok[$1] = 1; next }
    FILENAME == "queue_E35.failed" { bad[$0] = 1; next }
    FILENAME == "queue_E35.moved"  { if ($2 == "MOVED_TO_ORCD") mv[$1] = 1; next }
    $1 == "" || $1 ~ /^#/ { next }
    $3 == "e35_save.py" { hassave[$4] = 1 }
    { tag = $2; if (ok[tag] || bad[tag] || mv[tag]) next
      if ($3 == "e35_replay.py" && hassave[$5] && !ok["save_" $5] && !ok["chk_save_" $5]) next
      need = $1 * 1024; if (need < 1536) need = 1536; need = int(need)
      args = $0; sub(/^[^ ]+ +[^ ]+ +/, "", args)
      if (head == "") { head = tag; hneed = need }
      if (tag ~ /^chk_/ || $3 == "e35_tables.py") { if (tag == head && need <= free) sel = 1; exit }
      if (need <= free) { sel = 1; exit } }
    END { if (sel) print "RUN|" tag "|" need "|" head "|" hneed "|" args
          else if (head != "") print "WAIT|||" head "|" hneed
          else print "EMPTY" }' queue_E35.done queue_E35.failed queue_E35.moved queue_E35.txt
}
mkdir -p ../logs
touch queue_E35.done queue_E35.failed queue_E35.moved
if [ -n "${E35_DRYRUN:-}" ]; then pick "$E35_DRYRUN"; echo "jaxok=$(jaxok) winbig=$(winbig) wslnamed=$(wslnamed) start_gate=$(others) WINBIG_KB=$WINBIG_KB"; exit 0; fi
while true; do
  [ -e STOP_E35 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  while true; do
    o=$(others); f=$(freemb)
    IFS='|' read -r st next nneed head hneed nargs <<< "$(pick "${f:-0}")"
    [ "$st" = "EMPTY" ] && { echo "$(date +%FT%T) QUEUE EMPTY (parked: $(awk '{printf "%s ", $1}' queue_E35.moved))"; exit 0; }
    j=1; [ "$o" = "0" ] && [ "$st" = "RUN" ] && j=$(jaxok)
    [ "$o" = "0" ] && [ "$st" = "RUN" ] && [ "$j" = "1" ] && break
    [ "$st" = "RUN" ] && { head=$next; hneed=$nneed; }
    [ "$j" != "1" ] && echo "$(date +%FT%T) WAIT $head: jaxlib native module BLOCKED (Windows App Control?) - not starting anything"
    echo "$(date +%FT%T) WAIT $head (L1/L-A/X1 python procs: $o, free RAM: $f MB, need $hneed MB)"
    sleep 300
    [ -e STOP_E35 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  done
  [ "$next" != "$head" ] && echo "$(date +%FT%T) SKIP-AHEAD $next (need $nneed MB) runs before $head (need $hneed MB, free RAM $f MB)"
  echo "$(date +%FT%T) RUN $next ($nargs)"
  E35_TAG="$next" $PY -u -W ignore $nargs --e35tag "$next" > "../logs/$next.out" 2>&1 &
  pid=$!
  yielded=0; paused=0; pmin=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    o=$(wslnamed); f=$(freemb); s=$(swapfreemb)   # running item: never stopped by Windows-side procs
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
  echo "$(date +%FT%T) END $next rc=$rc"
  echo "$next rc=$rc" >> queue_E35.done
  [ $rc -ne 0 ] && echo "$next" >> queue_E35.failed
  case "$next" in chk_*) [ $rc -ne 0 ] && { echo "$(date +%FT%T) STOP: gate check $next failed (rc=$rc) - report to the code lane, run nothing else"; exit 2; };; esac
done
