#!/bin/bash
# One ORCD call through the WSL master socket (stdin = remote script).  Refuses to run while results/ORCD_DOWN exists;
# creates it on an authentication failure (exit 255 with "Permission denied") so that no loop keeps retrying a login
# (incident 2026-10-10).  Also refuses while the SHARED marker experiments/E11_overnight_autonomy/ORCD_DOWN exists and
# writes it on an auth failure -- usable by every lane as the single ORCD entry point.
# Usage: bash orcd_call.sh <<'EOF' ... EOF       (exit 97 = refused by a marker, 98 = auth failure,
#                                                 96 = refused by the ORCD rate limit or ORCD_LANE unset)
# ORCD_LANE=<lane> is REQUIRED (e.g. ORCD_LANE=E31 bash orcd_call.sh <<'EOF' ...).
# Rate limit (incident 2026-10-14, second breach of the 30-min rule): orcd_stamp.sh acquire enforces <=1 call per lane
# per 1800 s plus a 120 s global floor (stamps in experiments/E11_overnight_autonomy/ORCD_LAST_CALL[.<lane>]) under a
# lock and writes the stamps BEFORE the ssh call.
# ORCD_RATE_OVERRIDE=1 bypasses the refusal -- SANAA ONLY, never set by any agent (see orcd_stamp.sh).
L="$(cd "$(dirname "$0")" && pwd)"; M="$L/../results/ORCD_DOWN"
S="$L/../../E11_overnight_autonomy/ORCD_DOWN"            # shared marker (all lanes; coordinator 2026-10-10)
for m in "$M" "$S"; do [ -e "$m" ] && { echo "ORCD_DOWN marker present ($m: $(head -c 200 "$m")): refusing" >&2; exit 97; }; done
# Pre-check the master socket WITHOUT logging in (incident 2026-10-12: an expired master still cost one failed login).
# The check reads </dev/null so it cannot eat the heredoc on stdin.
if ! timeout 20 wsl ssh -O check orcdw </dev/null >/dev/null 2>&1 ; then date > "$M"; date > "$S"; echo "NO MASTER SOCKET: markers written, no login attempted" >&2; exit 98; fi
bash "$L/orcd_stamp.sh" acquire </dev/null || exit 96   # rate limit: refuse (96) or stamp now, before the call
out=$(timeout 60 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw 'bash -s' 2>&1); rc=$?
if [ $rc -eq 255 ] && echo "$out" | grep -q "Permission denied"; then date > "$M"; date > "$S"; echo "AUTH FAILURE: markers written (lane + shared), no retries" >&2; exit 98; fi
echo "$out" | grep -v "post-quantum\|store now, decrypt later\|openssh.com/pq.html"
exit $rc
