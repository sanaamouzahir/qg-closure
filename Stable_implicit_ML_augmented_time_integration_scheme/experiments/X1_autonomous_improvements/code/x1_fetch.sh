#!/bin/bash
# X1 data fetch (copy of L1 l1_fetch.sh) from ORCD: ONE ssh call per batch, data READ ONLY (tar + base64 over stdout, decoded locally).
# Same safety as E27 code/orcd_call.sh (the lane's single ORCD entry point): refuses while either ORCD_DOWN marker
# exists (exit 97); pre-checks the WSL master socket without logging in, and writes both markers + exits 98 on a
# missing socket or an auth failure (never retries a login).  No python / JAX on the login node; bounded paths only.
# The only difference from orcd_call.sh: binary payload streamed through a pipe (not a shell variable) and a longer
# timeout (orcd_call.sh captures stdout in a variable with a 60 s cap, unusable for 0.7 GB files).
# Usage: bash l1_fetch.sh <dest_dir> <timeout_s> <remote_base> <relpath> [<relpath> ...]
set -o pipefail
L="$(cd "$(dirname "$0")" && pwd)"; E27="$L/../../E27_order4_recovery"
M="$E27/results/ORCD_DOWN"; S="$L/../../E11_overnight_autonomy/ORCD_DOWN"
for m in "$M" "$S"; do [ -e "$m" ] && { echo "ORCD_DOWN marker present ($m): refusing" >&2; exit 97; }; done
if ! timeout 20 wsl ssh -O check orcdw </dev/null >/dev/null 2>&1 ; then date > "$M"; date > "$S"; echo "NO MASTER SOCKET: markers written" >&2; exit 98; fi
dest="$1"; to="$2"; base="$3"; shift 3
mkdir -p "$dest"
{ echo "cd $base || exit 3"; echo "tar chf - $* | base64 -w 0"; } | timeout "$to" wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw 'bash -s' 2>"$dest/.fetch_err" | tr -d '\r' | base64 -d | tar xf - -C "$dest"
rc=$?
if grep -q "Permission denied" "$dest/.fetch_err"; then date > "$M"; date > "$S"; echo "AUTH FAILURE: markers written" >&2; exit 98; fi
grep -v "post-quantum\|store now, decrypt later\|openssh.com/pq.html" "$dest/.fetch_err" >&2
exit $rc
