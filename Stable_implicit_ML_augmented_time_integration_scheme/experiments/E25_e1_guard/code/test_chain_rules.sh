#!/bin/bash
# E25 static checks: no scancel / scontrol anywhere; no CR bytes; bash -n on every script; python compiles; the guard unit
# test passes (CPU, no jax).
set -u
cd "$(dirname "$0")"
ok=1
if grep -n -E '^[^#]*\b(scancel|scontrol)\b' *.slurm *.sh | grep -v test_chain_rules.sh; then echo "FAIL: scancel/scontrol used"; ok=0; fi
for f in *.py *.slurm *.sh; do grep -U -q $'\r' "$f" && { echo "FAIL: CR bytes in $f"; ok=0; }; done
for f in *.slurm *.sh; do bash -n "$f" || { echo "FAIL: bash -n $f"; ok=0; }; done
PYB=${PYB:-python}
for f in *.py; do $PYB -m py_compile "$f" || { echo "FAIL: compile $f"; ok=0; }; done
$PYB test_e25_guard.py > /dev/null || { echo "FAIL: guard unit test"; ok=0; }
grep -q 'GEN" -lt 4' e25_job.slurm || { echo "FAIL: generation cap"; ok=0; }
[ $ok -eq 1 ] && echo "TEST PASS" || { echo "TEST FAIL"; exit 1; }
