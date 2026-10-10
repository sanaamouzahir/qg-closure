#!/bin/bash
# Machine check (incident 2026-10-09 E27 O1, second occurrence): no `wsl ssh ... orcdw '<cmd with $>'` in scripts --
# the local WSL shell would expand $VAR / $(...) before ssh. Remote logic must go through 'bash -s' on stdin.
# Usage: bash check_orcd_calls.sh [dir ...]   (default: this code/ dir). Exit 1 on a hit.
set -u
dirs=("$@"); [ ${#dirs[@]} -eq 0 ] && dirs=("$(cd "$(dirname "$0")" && pwd)")
hits=$(grep -rnE "orcdw +'[^']*\$" "${dirs[@]}" --include=*.sh --include=*.slurm --include=*.py | grep -v check_orcd_calls.sh)
if [ -n "$hits" ]; then echo "FAIL: \$ inside a wsl ssh orcdw '...' argument:"; echo "$hits"; exit 1; fi
echo "ORCD CALL CHECK PASS"
