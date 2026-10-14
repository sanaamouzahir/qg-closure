#!/bin/bash
# Unit test of the ORCD rate limit (orcd_call.sh + orcd_stamp.sh): <=1 call per lane per 1800 s, 120 s global floor,
# ORCD_LANE required.  NEVER touches ORCD: a fake `wsl` on PATH answers `ssh -O check` with 0 and logs every would-be
# login.  Runs on copies of the two scripts in a throwaway tree; the real stamps are never read or written.
# Usage: bash test_orcd_rate_limit.sh [workdir]      exit 0 = all PASS, 2 = aborted by the shim guard (no call made)
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
W="${1:-$(mktemp -d)}"; mkdir -p "$W"; W="$(cd "$W" && pwd)"   # POSIX path: a "C:/..." entry would split PATH at the colon
LOG="$W/logins.log"; mkdir -p "$W/bin"
cat > "$W/bin/wsl" <<EOF
#!/bin/bash
# fake wsl: '--fake-probe' -> sentinel; 'ssh -O check orcdw' -> 0; any other ssh = a login, logged, echoes stdin back
[ "\${1:-}" = "--fake-probe" ] && { echo FAKE_WSL_OK; exit 0; }
for a in "\$@"; do [ "\$a" = "-O" ] && exit 0; done
sleep 0.3; echo "login \$\$ \$(date +%s)" >> "$LOG"; cat; exit 0
EOF
chmod +x "$W/bin/wsl"
export PATH="$W/bin:$PATH"; unset ORCD_RATE_OVERRIDE ORCD_STAMP_DIR ORCD_LANE

# ---- HARD GUARD, before anything else (incident 2026-10-14 17:17: a Windows-style workdir split PATH, the shim was
# skipped and the first version of this test reached the REAL wsl -> 8 real ORCD sessions).  Abort unless the fake runs,
# as resolved by this shell, by a child shell, and as actually executed through `timeout` (the wrapper's call form).
[ "$(command -v wsl)" = "$W/bin/wsl" ] || { echo "ABORT: wsl resolves to $(command -v wsl), not the fake -- no call made"; exit 2; }
[ "$(bash -c 'command -v wsl')" = "$W/bin/wsl" ] || { echo "ABORT: child shell does not see the fake wsl -- no call made"; exit 2; }
[ "$(timeout 5 wsl --fake-probe </dev/null 2>/dev/null)" = "FAKE_WSL_OK" ] || { echo "ABORT: timeout does not execute the fake wsl -- no call made"; exit 2; }
echo "GUARD: fake wsl verified ($W/bin/wsl, via shell, child shell and timeout)"

T="$W/tree"; C="$T/experiments/E27_order4_recovery/code"; SD="$T/experiments/E11_overnight_autonomy"
mkdir -p "$C" "$T/experiments/E27_order4_recovery/results" "$SD"
cp "$SRC/orcd_call.sh" "$SRC/orcd_stamp.sh" "$C/"
rm -f "$LOG" "$SD"/ORCD_LAST_CALL*; rmdir "$SD/ORCD_LAST_CALL.lock" 2>/dev/null
fail=0; ok() { echo "PASS: $*"; }; ko() { echo "FAIL: $*"; fail=1; }
call() { echo 'echo hello' | ORCD_LANE="$1" bash "$C/orcd_call.sh"; }   # call <lane>  ('' = unset)
logins() { [ -f "$LOG" ] && wc -l < "$LOG" | tr -d ' ' || echo 0; }
ago() { echo $(( $(date +%s) - $1 )); }
setst() { echo "$(ago "$2")" > "$SD/ORCD_LAST_CALL$1"; }                # setst <''|.LANE> <seconds ago>

out=$(echo 'echo hello' | bash "$C/orcd_call.sh" 2>&1); rc=$?
{ [ $rc -eq 96 ] && [ "$(logins)" = 0 ] && echo "$out" | grep -q "ORCD_LANE is unset"; } \
  && ok "unset ORCD_LANE refused with 96, no login" || ko "unset lane rc=$rc out=$out"

out=$(call E31 2>&1); rc=$?
{ [ $rc -eq 0 ] && echo "$out" | grep -q hello && [ "$(logins)" = 1 ] && [ -s "$SD/ORCD_LAST_CALL.E31" ] && [ -s "$SD/ORCD_LAST_CALL" ]; } \
  && ok "first call (E31) passes, writes lane + global stamps" || ko "first call rc=$rc out=$out logins=$(logins)"

setst "" 200                                                             # global floor clear, E31 lane stamp fresh
out=$(call E31 2>&1); rc=$?
{ [ $rc -eq 96 ] && [ "$(logins)" = 1 ] && echo "$out" | grep -q "per-lane gap"; } \
  && ok "same lane within 1800 s refused 96: $(echo "$out" | grep 'Next allowed')" || ko "same lane rc=$rc out=$out"

setst "" 121; out=$(call HB 2>&1); rc=$?
{ [ $rc -eq 0 ] && [ "$(logins)" = 2 ]; } && ok "other lane (HB) 121 s after any call passes" || ko "other lane >120 s rc=$rc out=$out"

setst "" 30; out=$(call CDX 2>&1); rc=$?
{ [ $rc -eq 96 ] && [ "$(logins)" = 2 ] && echo "$out" | grep -q "global floor"; } \
  && ok "other lane (CDX) 30 s after any call refused 96: $(echo "$out" | grep 'Next allowed')" || ko "other lane <120 s rc=$rc out=$out"

out=$(echo 'echo hello' | ORCD_LANE=E31 ORCD_RATE_OVERRIDE=1 bash "$C/orcd_call.sh" 2>&1); rc=$?
{ [ $rc -eq 0 ] && [ "$(logins)" = 3 ] && echo "$out" | grep -q OVERRIDDEN; } \
  && ok "override (Sanaa only) passes" || ko "override rc=$rc out=$out"

setst "" 1801; setst .E31 1801; out=$(call E31 2>&1); rc=$?
{ [ $rc -eq 0 ] && [ "$(logins)" = 4 ]; } && ok "same lane passes once 1800 s have elapsed" || ko "elapsed rc=$rc out=$out"

for trial in 1 2 3; do   # same lane, two simultaneous calls, both stamps expired -> exactly one login
  rm -f "$LOG"; setst "" 4000; setst .E36 4000
  call E36 >"$W/a.out" 2>&1 & pa=$!; call E36 >"$W/b.out" 2>&1 & pb=$!
  wait $pa; ra=$?; wait $pb; rb=$?; codes=$(printf '%s\n' $ra $rb | sort | tr '\n' ' ')
  { [ "$(logins)" = 1 ] && [ "$codes" = "0 96 " ]; } && ok "concurrent same-lane trial $trial: rc {$codes} logins 1" \
    || ko "concurrent same-lane trial $trial: rc {$codes} logins $(logins) ($(cat "$W/a.out" "$W/b.out"))"
done
for trial in 1 2 3; do   # two DIFFERENT lanes simultaneously -> the 120 s floor lets exactly one through
  rm -f "$LOG"; setst "" 4000; setst .VIDEO 4000; setst .LO1 4000
  call VIDEO >"$W/a.out" 2>&1 & pa=$!; call LO1 >"$W/b.out" 2>&1 & pb=$!
  wait $pa; ra=$?; wait $pb; rb=$?; codes=$(printf '%s\n' $ra $rb | sort | tr '\n' ' ')
  { [ "$(logins)" = 1 ] && [ "$codes" = "0 96 " ]; } && ok "concurrent cross-lane trial $trial: rc {$codes} logins 1" \
    || ko "concurrent cross-lane trial $trial: rc {$codes} logins $(logins) ($(cat "$W/a.out" "$W/b.out"))"
done

setst "" 10; before=$(cat "$SD/ORCD_LAST_CALL")
ORCD_STAMP_DIR="$SD" ORCD_LANE=HB bash "$C/orcd_stamp.sh" check 2>/dev/null; rc=$?
{ [ $rc -eq 96 ] && [ "$(cat "$SD/ORCD_LAST_CALL")" = "$before" ]; } && ok "orcd_stamp.sh check: 96, stamps untouched" || ko "check rc=$rc"
[ ! -d "$SD/ORCD_LAST_CALL.lock" ] && ok "no lock left behind" || ko "lock dir left behind"

[ $fail -eq 0 ] && echo "ORCD RATE LIMIT TEST: ALL PASS" || echo "ORCD RATE LIMIT TEST: FAILURES"
exit $fail
