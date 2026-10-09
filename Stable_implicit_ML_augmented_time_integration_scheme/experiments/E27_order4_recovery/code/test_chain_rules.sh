#!/bin/bash
# E27 static checks (no jax): no scancel / scontrol; no CR bytes; bash -n; python compiles; entry bookkeeping works on
# an empty results dir (smoke first); generation cap present.
set -u
cd "$(dirname "$0")"
ok=1
if grep -n -E '^[^#]*\b(scancel|scontrol)\b' *.slurm *.sh | grep -v test_chain_rules.sh; then echo "FAIL: scancel/scontrol used"; ok=0; fi
for f in *.py *.slurm *.sh; do grep -U -q $'\r' "$f" && { echo "FAIL: CR bytes in $f"; ok=0; }; done
for f in *.slurm *.sh; do bash -n "$f" || { echo "FAIL: bash -n $f"; ok=0; }; done
PYB=${PYB:-python}
for f in *.py; do $PYB -m py_compile "$f" || { echo "FAIL: compile $f"; ok=0; }; done
T=${TMPDIR:-/tmp}/e27_chain_check_$$
n=$(E27_RES=$T $PYB e27_gpu.py --next); [ "$n" = "SMOKE__KRY__TGVL_128" ] || { echo "FAIL: first entry $n"; ok=0; }
grep -q 'GEN" -lt 4' e27_job.slurm || { echo "FAIL: generation cap"; ok=0; }
[ $ok -eq 1 ] && echo "TEST PASS" || { echo "TEST FAIL"; exit 1; }
