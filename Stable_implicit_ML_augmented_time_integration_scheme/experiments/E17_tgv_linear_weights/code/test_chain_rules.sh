#!/bin/bash
# E17 chain-rule test (no jax; laptop or login node).  Fails loudly (exit 1) if:
#  (1) any E17 Slurm/shell script can cancel a job (scancel), or a GPU script lacks --nice=300;
#  (2) --remaining reports 0 while the plan (probe gate) is unresolved;
#  (3) the plan built after a fake probe misses the ladder (2..70h), M_obs, the end-time rule, or the checkpoints.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
fail=0
if grep -n -E '^[^#]*scancel' e17_*.slurm deploy_e17.sh 2>/dev/null; then echo "FAIL (1): scancel present"; fail=1; else echo "ok (1): no scancel"; fi
for s in e17_chain.slurm e17_smoke.slurm e17_final.slurm; do grep -q -- '--nice=300' $s || { echo "FAIL (1b): $s without --nice=300"; fail=1; }; done
grep -q 'sbatch --parsable --nice=300' e17_chain.slurm || { echo "FAIL (1c): successor without --nice"; fail=1; }
T=$(mktemp -d)
for c in $(E17_RES=$T $PY e17_gpu.py --cases); do
  n=$(E17_RES=$T $PY e17_gpu.py --remaining $c)
  if [ "${n:-0}" -gt 0 ]; then echo "ok (2): $c remaining $n with nothing recorded"; else echo "FAIL (2): $c remaining $n"; fail=1; fi
done
mkdir -p $T/entries
echo '{"entry_id": "PROBE|TGVL_128|a", "row": {"status": "ok", "M_obs": 45}}' > $T/entries/PROBE__TGVL_128__a.json
E17_RES=$T $PY -c "
import e17_gpu as X
E, u = X.entries('TGVL_128')
assert u == 0, u
for M in (2, 5, 10, 20, 30, 40, 50, 60, 70, 45):
    for a in ('a', 'cb'):
        assert 'NEW|TGVL_128|x%d|%s' % (M, a) in E, (M, a)
for M in (2, 5, 10, 20):
    assert 'SPLc|TGVL_128|x%d|t10' % M in E
assert 'SPLFc|TGVL_128|t10' in E and 'RK3c|TGVL_128' in E and E[:4] == ['SETUP|TGVL_128', 'REF4|TGVL_128', 'REF2|TGVL_128', 'PROBE|TGVL_128|a'], E[:4]
p = X.get_plan('TGVL_128')
assert p['T_M'] == {'2': 400, '5': 400, '10': 400, '20': 400, '30': 390, '40': 400, '45': 360, '50': 400, '60': 360, '70': 350}, p['T_M']
C = set(p['C'])
for M, T in p['T_M'].items():
    assert T in C, (M, T)
    assert int(M) * (int(T) // int(M)) == T
    assert p['err_intervals'][M][-1] == int(T) // int(M), (M, p['err_intervals'][M])
assert {45 * j for j in range(1, 9)} <= C and set(range(10, 401, 10)) <= C, sorted(C)
assert X.remaining('TGVL_128') == len(E) - 1, (X.remaining('TGVL_128'), len(E))
print('ok (3): plan ladder + M_obs 45; T_M', p['T_M'], '; checkpoints', len(C), '; entries', len(E))
" || { echo "FAIL (3)"; fail=1; }
echo '{"entry_id": "PROBE|TGVL_128|a", "row": {"status": "ok", "M_obs": 250}}' > $T/entries/PROBE__TGVL_128__a.json
rm -f $T/plan_TGVL_128.json
E17_RES=$T $PY -c "
import e17_gpu as X
E, u = X.entries('TGVL_128')
assert 'NEW|TGVL_128|x250|a' not in E
p = X.get_plan('TGVL_128'); assert p['M_obs'] == 250 and p['M_obs_in_ladder'] is False
print('ok (3b): M_obs 250 > K/2 is not marched (no new-scheme step fits)')
" || { echo "FAIL (3b)"; fail=1; }
echo "(temp dir $T left in place; not deleted)"
[ $fail -eq 0 ] && echo "TEST PASS" || { echo "TEST FAIL"; exit 1; }
