#!/bin/bash
# One ORCD call through the WSL master socket (stdin = remote script).  Refuses to run while results/ORCD_DOWN exists;
# creates it on an authentication failure (exit 255 with "Permission denied") so that no loop keeps retrying a login
# (incident 2026-10-10).  Also refuses while the SHARED marker experiments/E11_overnight_autonomy/ORCD_DOWN exists and
# writes it on an auth failure -- usable by every lane as the single ORCD entry point.
# Usage: bash orcd_call.sh <<'EOF' ... EOF       (exit 97 = refused by a marker, 98 = auth failure)
L="$(cd "$(dirname "$0")" && pwd)"; M="$L/../results/ORCD_DOWN"
S="$L/../../E11_overnight_autonomy/ORCD_DOWN"            # shared marker (all lanes; coordinator 2026-10-10)
for m in "$M" "$S"; do [ -e "$m" ] && { echo "ORCD_DOWN marker present ($m: $(head -c 200 "$m")): refusing" >&2; exit 97; }; done
out=$(timeout 60 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw 'bash -s' 2>&1); rc=$?
if [ $rc -eq 255 ] && echo "$out" | grep -q "Permission denied"; then date > "$M"; date > "$S"; echo "AUTH FAILURE: markers written (lane + shared), no retries" >&2; exit 98; fi
echo "$out" | grep -v "post-quantum\|store now, decrypt later\|openssh.com/pq.html"
exit $rc
