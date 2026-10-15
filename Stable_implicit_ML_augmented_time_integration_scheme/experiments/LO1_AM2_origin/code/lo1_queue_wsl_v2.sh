#!/bin/bash
# L-O1 laptop queue runner (for the Sonnet launcher).  Items: code/queue_LO1.txt ('<est_gb> <tag> <script> <args>').
# Gate before an item STARTS: no other study's python running (L1 / L-A / X1 / E-lane scripts, matched by script-name
# prefix in the command line; L-O1's own lo1_* never counts) AND free RAM >= max(1.5 GB, the item's estimate).  While
# the gate is closed the runner waits (polls every 5 min).  It NEVER stops or kills any process, its own included: once
# an item has started it runs to the end.
# Skip-if-done: a line '<tag> rc=0' in code/queue_LO1.done; rc != 0 -> queue_LO1.failed (not retried); a failed chk_*
# item stops the queue (report to the code lane).  Every script is also resumable per M inside its result json.
# Stop the queue between items: create code/STOP_LO1.
# Start DETACHED (parent PID 1), from experiments/LO1_AM2_origin:
#   (nohup bash code/lo1_queue.sh >> logs/queue.log 2>&1 &)
cd "$(dirname "$0")"
PY=$HOME/venvs/u1wsl/bin/python
export PYTHONPATH=/mnt/c/Users/mouza/u1reg/stock/src
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
unset LO1_RES
others() {
  # 2026-10-15: no powershell (hung when detached). WSL side: read-only pgrep; Windows side: tasklist.exe count of python.exe (no cmdline available).
  # Timeout/unknown -> wait 60 s and retry; never hang.
  local w n t i
  for i in 1 2 3 4 5; do
    t=$(timeout 10 tasklist.exe /FI "IMAGENAME eq python.exe" /FO CSV /NH 2>/dev/null </dev/null); [ $? -eq 0 ] && break
    t=UNKNOWN; sleep 60
  done
  if [ "$t" = UNKNOWN ]; then echo 99; return; fi
  w=$(printf "%s" "$t" | tr -d "" | awk -F'","' -v lim="${WINBIG_KB:-1536000}" '{m=$5; gsub(/[^0-9]/,"",m); if (m+0 > lim) c++} END {print c+0}')  # 2026-10-15 15:49: Windows python.exe with working set > 1.5 GB (was 500 MB: small X3/X4 lane checks ~0.5 GB held the queue; laptop wall is not reported, LO1 spec "costs not reported")
  n=$(pgrep -af "python" | grep -E "(l1_|a1_|a2_|a5_|x1_|e[0-9][0-9]?_)[A-Za-z0-9_]*\.py" | grep -vE "lo1_|e35_" | grep -vc pgrep)
  echo $((w+n))
}
# v2 (2026-10-15, coordinator): a running E35 item no longer blocks; instead it reserves RAM.  e35hr = max(0, E35 item's declared
# need (queue_E35.txt, max(1.5 GB, est)) - its current RSS) + 1024 MB margin, or 0 when no E35 item runs.  Start rule:
# free >= L-O1 need + e35hr.  L-O1 still never kills anything; E35's own low-RAM stop (< 768 MB) stays in its runner.
E35Q=../../E35_robustness_cost_arms/code/queue_E35.txt
e35hr() {
  local line pid tag rss need
  line=$(pgrep -af "python" | grep -E "e35_[A-Za-z0-9_]*\.py .*--e35tag " | grep -v pgrep | head -n 1)
  [ -z "$line" ] && { echo 0; return; }
  pid=${line%% *}; tag=$(printf "%s" "$line" | sed -E 's/.*--e35tag ([^ ]+).*/\1/')
  rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' '); rss=${rss:-0}
  need=$(awk -v t="$tag" '$2 == t {x=$1*1024; if (x<1536) x=1536; printf "%d", x; f=1; exit} END {if (!f) print 5632}' "$E35Q")
  awk -v n="$need" -v r="$rss" 'BEGIN{h=n-r/1024; if (h<0) h=0; printf "%d", h+1024}'
}
freemb() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }
mkdir -p ../logs
if [ -n "${LO1_DRYRUN:-}" ]; then echo "others=$(others) free=$(freemb) MB e35hr=$(e35hr) MB WINBIG_KB=${WINBIG_KB:-1536000}"; exit 0; fi
echo "$(date +%FT%T) QUEUE START pid=$$ ppid=$PPID"
while true; do
  [ -e STOP_LO1 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  next=""
  while read -r est tag args; do
    case "$est" in ''|\#*) continue;; esac
    grep -q "^$tag rc=0" queue_LO1.done 2>/dev/null && continue
    grep -qx "$tag" queue_LO1.failed 2>/dev/null && continue
    next="$tag"; nest="$est"; nargs="$args"; break
  done < queue_LO1.txt
  [ -z "$next" ] && { echo "$(date +%FT%T) QUEUE EMPTY"; exit 0; }
  need=$(awk -v e="$nest" 'BEGIN{x=e*1024; if (x<1536) x=1536; printf "%d", x}')
  while true; do
    o=$(others); f=$(freemb); h=$(e35hr)
    [ "$o" = "0" ] && [ "$f" -ge $((need + h)) ] && break
    echo "$(date +%FT%T) WAIT $next (other studies' python procs: $o, free RAM: $f MB, need $need MB + E35 reserve $h MB)"
    sleep 300
    [ -e STOP_LO1 ] && { echo "$(date +%FT%T) STOP file: queue stopped"; exit 0; }
  done
  echo "$(date +%FT%T) RUN $next ($nargs)"
  $PY -u -W ignore $nargs --lo1tag "$next" > "../logs/$next.out" 2>&1
  rc=$?
  echo "$(date +%FT%T) END $next rc=$rc"
  echo "$next rc=$rc" >> queue_LO1.done
  if [ $rc -ne 0 ]; then
    echo "$next" >> queue_LO1.failed
    case "$next" in chk_*) echo "$(date +%FT%T) STOP: gate check $next failed (rc=$rc) - report to the code lane, run nothing else"; exit 2;; esac
  fi
done
