#!/bin/bash
# Unit test of the ORCD rate limit (orcd_call.sh + orcd_stamp.sh).  NEVER touches ORCD: a fake `wsl` on PATH answers
# `ssh -O check` with 0 and logs every would-be login.  Runs on copies of the two scripts in a throwaway tree, so the
# real shared stamp experiments/E11_overnight_autonomy/ORCD_LAST_CALL is never read or written.
# Usage: bash test_orcd_rate_limit.sh [workdir]      exit 0 = all PASS
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
W="${1:-$(mktemp -d)}"; mkdir -p "$W"; W="$(cd "$W" && pwd)"   # POSIX path: a "C:/..." entry would split PATH at the colon
T="$W/tree"; C="$T/experiments/E27_order4_recovery/code"
mkdir -p "$C" "$T/experiments/E27_order4_recovery/results" "$T/experiments/E11_overnight_autonomy" "$W/bin"
cp "$SRC/orcd_call.sh" "$SRC/orcd_stamp.sh" "$C/"
STAMP="$T/experiments/E11_overnight_autonomy/ORCD_LAST_CALL"; LOG="$W/logins.log"
rm -f "$STAMP" "$LOG"; rmdir "$STAMP.lock" 2>/dev/null
cat > "$W/bin/wsl" <<EOF
#!/bin/bash
# fake wsl: 'wsl ssh -O check orcdw' -> 0; any other ssh = a login, logged, echoes stdin back
for a in "\$@"; do [ "\$a" = "-O" ] && exit 0; done
sleep 0.3; echo "login \$\$ \$(date +%s)" >> "$LOG"; cat; exit 0
EOF
chmod +x "$W/bin/wsl"
export PATH="$W/bin:$PATH"; unset ORCD_RATE_OVERRIDE ORCD_STAMP_FILE
# HARD GUARD (incident 2026-10-14 17:17: a Windows-style workdir split PATH, the shim was skipped and the first run of
# this test reached the REAL wsl -> 8 real ORCD sessions).  Abort before any call unless the fake wsl is what resolves.
[ "$(command -v wsl)" = "$W/bin/wsl" ] || { echo "ABORT: wsl resolves to $(command -v wsl), not the fake $W/bin/wsl -- no call made"; exit 2; }
[ "$(command -v timeout)" != "" ] && [ "$(PATH="$PATH" bash -c 'command -v wsl')" = "$W/bin/wsl" ] || { echo "ABORT: child shells do not see the fake wsl"; exit 2; }
fail=0; ok() { echo "PASS: $*"; }; ko() { echo "FAIL: $*"; fail=1; }
call() { echo 'echo hello' | bash "$C/orcd_call.sh"; }
logins() { [ -f "$LOG" ] && wc -l < "$LOG" | tr -d ' ' || echo 0; }

out=$(call 2>&1); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q hello && [ "$(logins)" = 1 ] && [ -s "$STAMP" ]; } \
  && ok "1st call passes and writes the stamp (rc $rc)" || ko "1st call rc=$rc out=$out logins=$(logins)"

out=$(call 2>&1); rc=$?
{ [ $rc -eq 96 ] && [ "$(logins)" = 1 ] && echo "$out" | grep -q "Next allowed call"; } \
  && ok "2nd call within 1800 s refused with 96, no login: $(echo "$out" | grep 'Next allowed')" || ko "2nd call rc=$rc logins=$(logins) out=$out"

out=$(echo 'echo hello' | ORCD_RATE_OVERRIDE=1 bash "$C/orcd_call.sh" 2>&1); rc=$?
{ [ $rc -eq 0 ] && [ "$(logins)" = 2 ] && echo "$out" | grep -q OVERRIDDEN; } \
  && ok "override (Sanaa only) passes (rc $rc)" || ko "override rc=$rc logins=$(logins) out=$out"

echo $(( $(date +%s) - 1801 )) > "$STAMP"
out=$(call 2>&1); rc=$?
{ [ $rc -eq 0 ] && [ "$(logins)" = 3 ]; } && ok "call passes once 1800 s have elapsed" || ko "elapsed rc=$rc out=$out"

for trial in 1 2 3 4 5; do   # concurrency: 2 simultaneous invocations on an expired stamp -> exactly one login
  echo $(( $(date +%s) - 4000 )) > "$STAMP"; rm -f "$LOG"
  call >"$W/a.out" 2>&1 & pa=$!; call >"$W/b.out" 2>&1 & pb=$!
  wait $pa; ra=$?; wait $pb; rb=$?
  n=$(logins); codes=$(printf '%s\n' $ra $rb | sort | tr '\n' ' ')
  { [ "$n" = 1 ] && [ "$codes" = "0 96 " ]; } && ok "concurrent trial $trial: rc {$codes} logins $n" \
    || ko "concurrent trial $trial: rc {$codes} logins $n ($(cat "$W/a.out" "$W/b.out"))"
done

# helper check is read-only; acquire on a fresh stamp refuses
echo $(( $(date +%s) - 10 )) > "$STAMP"; before=$(cat "$STAMP")
ORCD_STAMP_FILE="$STAMP" bash "$C/orcd_stamp.sh" check 2>/dev/null; rc=$?
{ [ $rc -eq 96 ] && [ "$(cat "$STAMP")" = "$before" ]; } && ok "orcd_stamp.sh check: 96, stamp untouched" || ko "check rc=$rc"
[ ! -d "$STAMP.lock" ] && ok "no lock left behind" || ko "lock dir left behind"

[ $fail -eq 0 ] && echo "ORCD RATE LIMIT TEST: ALL PASS" || echo "ORCD RATE LIMIT TEST: FAILURES"
exit $fail
