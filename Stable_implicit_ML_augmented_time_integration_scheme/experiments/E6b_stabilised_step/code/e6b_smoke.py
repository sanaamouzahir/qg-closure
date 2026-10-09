"""E6b pre-launch smoke test of the production code paths (E5d rule).  Imports jax -> Slurm only.
    E6B_RESULTS_SUB=smoke python e6b_smoke.py      (entries in results/smoke/, never production)"""
import os
import sys

assert os.environ.get("E6B_RESULTS_SUB") == "smoke", "run with E6B_RESULTS_SUB=smoke"
import e6b_paths as P          # noqa: E402
import e6b_worker as WK        # noqa: E402

c = P.cfg()
ents = [
    dict(P.march_entry("S1", "heater", 64, 20, c, nsteps=2), entry_id="SMOKE|march|Q1a_64|x20"),
    dict(P.march_entry("A1", "heater", 64, 20, P.cfg(pred="ab2", w4="const"), nsteps=1), entry_id="SMOKE|A1ii|Q1a_64|x20"),
    dict(P.march_entry("A1", "heater", 64, 20, P.cfg(pred="sbdf2", w4="poly"), nsteps=1), entry_id="SMOKE|A1i|Q1a_64|x20"),
    dict(P.march_entry("T3", "heater", 64, 10, c, nsteps=1, kind="T3"), entry_id="SMOKE|T3|Q1a_64|x10"),
    {"entry_id": "SMOKE|T3X|Q1a_64", "kind": "T3X", "case": "heater", "state": "Q1a", "grid": 64, "cfg": c},
    {"entry_id": "SMOKE|T2|Q1a_64|x20", "kind": "T2", "case": "heater", "state": "Q1a", "grid": 64, "h_mult": 20,
     "cfg": c},
    dict(P.march_entry("T6", "heater", 64, 20, P.cfg(L="frozen"), nsteps=1), entry_id="SMOKE|T6|Q1a_64|x20"),
    dict(P.march_entry("S1", "blast", 64, 20, c, nsteps=2), entry_id="SMOKE|march|B2_64|x20"),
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
