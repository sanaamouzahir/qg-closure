#!/bin/bash
# E16 chain-rule test (no jax; laptop or login node).  Fails loudly (exit 1) if:
#  (1) any E16 Slurm/shell script can cancel a job (scancel);
#  (2) --remaining reports 0 for a case with nothing recorded;
#  (3) the case-B gate: --remaining counts the gate while 1500/2000 are unrecorded, and adds 1750 / 1250 / nothing
#      by the rule (1500 counts and 2000 fails -> 1750; both fail -> 1250; otherwise nothing).
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
fail=0
if grep -n -E '^[^#]*scancel' e16_*.slurm deploy_e16.sh 2>/dev/null; then echo "FAIL (1): scancel present"; fail=1; else echo "ok (1): no scancel"; fi
if grep -n -E 'sbatch ' e16_chain.slurm | grep -v -E 'nice=200|e16_final' ; then echo "FAIL (1b): chain sbatch without --nice=200"; fail=1; else echo "ok (1b): successor sbatch carries --nice=200"; fi
T=$(mktemp -d)
for c in $(E16_RES=$T $PY e16_gpu.py --cases); do
  n=$(E16_RES=$T $PY e16_gpu.py --remaining $c)
  if [ "${n:-0}" -gt 0 ]; then echo "ok (2): $c remaining $n with nothing recorded"; else echo "FAIL (2): $c remaining $n"; fail=1; fi
done
E16_RES=$T $PY - <<'PYEOF' || { echo "FAIL (3)"; fail=1; }
import json, os
import e16_gpu as X
os.makedirs(X.ENT, exist_ok=True)
def put(M, ok):
    n = 20
    ss = [{"j": j, "stop_fired": "E1", "failed": False} for j in range(2, n + 2)] if ok else \
         [{"j": 2, "stop_fired": "cap_hit", "failed": True}]
    json.dump({"entry_id": "x", "row": {"status": "ok" if ok else "failed_step", "n_steps_planned": n, "steps": ss}},
              open(X.epath(X.new_id("H1_128", M, "i")), "w"))
E, u = X.entries("H1_128"); assert u == 1, (E, u)
put(1500, True); E, u = X.entries("H1_128"); assert u == 1, "gate must stay open with 2000 unrecorded"
put(2000, False); E, u = X.entries("H1_128"); assert u == 0 and X.new_id("H1_128", 1750, "i") in E, E
put(1500, False); E, u = X.entries("H1_128"); assert u == 0 and X.new_id("H1_128", 1250, "i") in E, E
put(1500, True); put(2000, True); E, u = X.entries("H1_128")
assert u == 0 and not any(("x1750" in e or "x1250" in e) for e in E), E
print("ok (3): gate 1750 / 1250 / nothing; remaining counts the open gate")
PYEOF
echo "(temp dir $T left in place; not deleted)"
[ $fail -eq 0 ] && echo "TEST PASS" || { echo "TEST FAIL"; exit 1; }
