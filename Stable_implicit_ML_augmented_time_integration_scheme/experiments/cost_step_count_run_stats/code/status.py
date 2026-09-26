"""E2 status (pure python, no jax: safe on the ORCD login node).

    ~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python status.py [--failures] [--results results]

Prints: states verified; entries done / planned per measurement; statuses; failed entries (with --failures);
active claims; attempts; running / queued E2 jobs; last lines of progress.log.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--failures", action="store_true")
ap.add_argument("--results", default=None, help="results store (default results; e.g. results_pilot)")
a = ap.parse_args()
if a.results:
    os.environ["E2_RESULTS_DIR"] = a.results

from e2_paths import (STATE_ORDER, GRIDS, state_files, ENTRIES_DIR, CLAIMS_DIR, ATTEMPTS_DIR,  # noqa: E402
                      PROGRESS_LOG, RESULTS_DIR)
from e2_plan import build_plan  # noqa: E402
import e2_results as RS  # noqa: E402

print("== results store:", RESULTS_DIR)
print("== states")
for s in STATE_ORDER:
    for n in GRIDS:
        p = state_files(s, n)["meta"]
        try:
            m = json.load(open(p))
            print("  %s_%d verified=%s t=%s h_RK3=%s" % (s, n, m.get("verified"), m.get("t"), m.get("h_RK3")))
        except Exception:
            print("  %s_%d (not built)" % (s, n))

plan = build_plan()
ids = RS.recorded_ids()
planned, done, stat = Counter(), Counter(), defaultdict(Counter)
fails = []
for g in plan:
    for e in g["entries"]:
        m = e["measurement"]
        planned[m] += 1
        if RS.is_recorded_fast(e["entry_id"], ids):
            done[m] += 1
            try:
                st = json.load(open(RS.entry_path(e["entry_id"])))["row"]["status"]
            except Exception:
                st = "unreadable"
            stat[m][st.split(":")[0] if st.startswith("error") else st] += 1
            if st != "ok":
                fails.append((e["entry_id"], st))
print("== entries done / planned")
for m in sorted(planned):
    print("  %-3s %4d / %4d   %s" % (m, done[m], planned[m], dict(stat[m])))
print("  all %4d / %4d   non-ok %d" % (sum(done.values()), sum(planned.values()), len(fails)))
if a.failures:
    print("== non-ok entries")
    for eid, st in fails:
        print("  %-80s %s" % (eid, st[:120]))
act = []
for p in glob.glob(os.path.join(CLAIMS_DIR, "*.json")):
    try:
        c = json.load(open(p))
        if c.get("status") == "active":
            act.append((os.path.basename(p)[:-5], c.get("job"), c.get("started")))
    except Exception:
        pass
print("== active claims:", len(act))
for x in act:
    print("  ", *x)
nat = []
for p in glob.glob(os.path.join(ATTEMPTS_DIR, "*.json")):
    try:
        A = json.load(open(p))
        nat.append((os.path.basename(p)[:-5], A.get("n"), [h.get("reason") for h in A.get("history", [])]))
    except Exception:
        pass
print("== groups with failed attempts:", len(nat))
for x in nat:
    print("  ", *x)
try:
    q = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i %j %T %M %R"],
                       capture_output=True, text=True, timeout=60).stdout
    print("== E2 jobs (squeue)")
    for line in q.splitlines():
        if " e2_" in line:
            print("  ", line)
except Exception as ex:
    print("== squeue failed:", ex)
try:
    lines = open(PROGRESS_LOG).read().splitlines()
    print("== progress.log (last 8 of %d lines)" % len(lines))
    for line in lines[-8:]:
        print("  ", line)
except Exception:
    print("== no progress.log yet")
