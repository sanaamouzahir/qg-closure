#!/bin/bash
# E26 static checks (no jax): no scancel / scontrol in any script; no CR bytes; bash -n; python compiles; the guard unit
# test passes; the entry order puts every prerequisite earlier in its group (machine check added after the two E17
# smoke incidents); generation cap present; the chain jobs are nice 400 (behind E23 / E25).
set -u
cd "$(dirname "$0")"
ok=1
if grep -n -E '^[^#]*\b(scancel|scontrol)\b' *.slurm *.sh | grep -v test_chain_rules.sh; then echo "FAIL: scancel/scontrol used"; ok=0; fi
for f in *.py *.slurm *.sh; do grep -U -q $'\r' "$f" && { echo "FAIL: CR bytes in $f"; ok=0; }; done
for f in *.slurm *.sh; do bash -n "$f" || { echo "FAIL: bash -n $f"; ok=0; }; done
PYB=${PYB:-python}
for f in *.py; do $PYB -m py_compile "$f" || { echo "FAIL: compile $f"; ok=0; }; done
$PYB test_e26_guard.py > /dev/null || { echo "FAIL: guard unit test"; ok=0; }
E26_RES=${TMPDIR:-/tmp}/e26_order_check $PYB e26_gpu.py --check-order || { echo "FAIL: entry order"; ok=0; }
grep -q 'GEN" -lt 6' e26_job.slurm || { echo "FAIL: generation cap"; ok=0; }
grep -q 'nice=400' e26_job.slurm || { echo "FAIL: nice 400"; ok=0; }
[ $ok -eq 1 ] && echo "TEST PASS" || { echo "TEST FAIL"; exit 1; }
