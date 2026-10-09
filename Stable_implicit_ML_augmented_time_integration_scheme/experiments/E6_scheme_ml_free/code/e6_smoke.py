"""E6 pre-launch smoke test of every production code path (E5d incident rule: GPU smoke test before an unattended
campaign).  Imports jax -> Slurm only.  Entries go to results/smoke/ (E6_RESULTS_SUB=smoke), never to the production
entries.      E6_RESULTS_SUB=smoke python e6_smoke.py
Paths: MARCH (2 steps), T3 march (1 step, all checks), T2 (one multiple), SMK code (at 64^3), T4 'none' (1 step),
T6 frozen L (1 step), W1 with frozen L.  Heater 64^3 at 20x; blast 64^3 T3 (non-smooth flags).
"""
import os
import sys

assert os.environ.get("E6_RESULTS_SUB") == "smoke", "run with E6_RESULTS_SUB=smoke"
import e6_paths as P          # noqa: E402
import e6_worker as WK        # noqa: E402

c = P.cfg()
ents = [
    dict(P.march_entry("T1", "heater", 64, 20, c, nsteps=2), entry_id="SMOKE|march|Q1a_64|x20"),
    dict(P.march_entry("T3", "heater", 64, 10, c, nsteps=1), entry_id="SMOKE|T3|Q1a_64|x10", kind="T3"),
    dict(P.march_entry("T3", "blast", 64, 10, c, nsteps=1), entry_id="SMOKE|T3|B2_64|x10", kind="T3"),
    {"entry_id": "SMOKE|T2|Q1a_64|x20", "kind": "T2", "case": "heater", "state": "Q1a", "grid": 64, "h_mult": 20,
     "cfg": c},
    {"entry_id": "SMOKE|SMK|Q1a_64", "kind": "SMK", "case": "heater", "state": "Q1a", "grid": 64, "h_mult": 20,
     "cfg": c},
    dict(P.march_entry("T4", "heater", 64, 20, P.cfg(prec="none", inner_cap=300), nsteps=1),
         entry_id="SMOKE|T4none|Q1a_64|x20"),
    dict(P.march_entry("T6", "heater", 64, 20, P.cfg(L="frozen"), nsteps=1), entry_id="SMOKE|T6|Q1a_64|x20"),
    {"entry_id": "SMOKE|W1frozen|Q1a_64", "kind": "W1", "case": "heater", "state": "Q1a", "grid": 64, "L": "frozen"},
]
WK.run_group("SMOKE", {"kind": "MULTI"}, ents)
bad = []
for e in ents:
    d = P.load_entry(e["entry_id"])
    st = None if d is None else d["row"].get("status")
    print("SMOKE", e["entry_id"], st, (d or {}).get("extra", {}).get("error"))
    if st is None or str(st).startswith("error") or st == "OOM":
        bad.append(e["entry_id"])
print("SMOKE RESULT", "PASS" if not bad else "FAIL %s" % bad)
sys.exit(0 if not bad else 1)
