#!/bin/bash
# E15 chain-rule test (no jax; laptop or login node).  Fails loudly (exit 1) if:
#  (1) any E15 Slurm/shell script can cancel a job (scancel) -- the 2026-10-08 E12 strong-heater incident: a chain
#      cancelled a queued successor that still had gated work;
#  (2) --remaining reports 0 for a case while its gates (probe, plan, reference check) are unresolved;
#  (3) the plan built after a probe does not list the M_run march, or --remaining reaches 0 with entries unrecorded.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
fail=0
if grep -n -E '^[^#]*scancel' e15_*.slurm deploy_e15.sh 2>/dev/null; then echo "FAIL (1): scancel present"; fail=1; else echo "ok (1): no scancel"; fi
T=$(mktemp -d)
for c in $(E15_RES=$T $PY e15_gpu.py --cases); do
  n=$(E15_RES=$T $PY e15_gpu.py --remaining $c)
  if [ "${n:-0}" -gt 0 ]; then echo "ok (2): $c remaining $n with nothing recorded"; else echo "FAIL (2): $c remaining $n"; fail=1; fi
done
# (3) weak heater: fake probe (M_obs = 150) -> plan with M_run 150; REFCHK unrecorded -> gate counted
mkdir -p $T/entries
echo '{"entry_id": "PROBE|Q1a_128|a", "row": {"status": "ok", "M_obs": 150}}' > $T/entries/PROBE__Q1a_128__a.json
out=$(E15_RES=$T $PY -c "
import e15_gpu as X
E, u = X.entries('Q1a_128')
assert 'NEW|Q1a_128|x150|a' in E, E
assert u >= 1, u
assert X.remaining('Q1a_128') == sum(1 for e in E if not X.done(e)) + u
p = X.get_plan('Q1a_128'); assert p['M_run'] == 150 and p['K'] == 2700, p
print('ok (3): plan M_run', p['M_run'], 'entries', len(E), 'unresolved', u)
") || { echo "FAIL (3)"; fail=1; }
echo "$out"
echo '{"entry_id": "REFCHK|Q1a_128", "row": {"status": "matched"}}' > $T/entries/REFCHK__Q1a_128.json
E15_RES=$T $PY -c "
import e15_gpu as X
E, u = X.entries('Q1a_128')
assert u == 0 and 'REF4|Q1a_128' not in E and X.remaining('Q1a_128') == len(E) - 2, (u, len(E), X.remaining('Q1a_128'))
print('ok (3b): gates resolved; remaining', X.remaining('Q1a_128'), 'of', len(E))
" || { echo "FAIL (3b)"; fail=1; }
echo '{"entry_id": "REFCHK|Q1a_128", "row": {"status": "mismatch"}}' > $T/entries/REFCHK__Q1a_128.json
E15_RES=$T $PY -c "
import e15_gpu as X
E, u = X.entries('Q1a_128')
assert 'REF4|Q1a_128' in E and 'REF2|Q1a_128' in E, E
print('ok (3c): reference mismatch adds own references')
" || { echo "FAIL (3c)"; fail=1; }
echo "(temp dir $T left in place; not deleted)"
[ $fail -eq 0 ] && echo "TEST PASS" || { echo "TEST FAIL"; exit 1; }
