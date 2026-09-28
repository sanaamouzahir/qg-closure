"""E4 status (pure python, no jax: safe on the ORCD login node).
    ~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python status.py [--failures] [--results results]
Prints: states verified; entries done / planned per launch and measurement; statuses (a CHK entry recorded ok but
with pass False shows as check_FAILED); non-ok entries (--failures); blocked groups; active claims; attempts;
E4 jobs; last lines of progress.log.
"""
import argparse
import glob
import json
import os
import subprocess
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--failures", action="store_true")
ap.add_argument("--results", default=None)
a = ap.parse_args()
if a.results:
    os.environ["E4_RESULTS_DIR"] = a.results

from e4_paths import (all_states, GRIDS, state_files, CLAIMS_DIR, ATTEMPTS_DIR, PROGRESS_LOG, RESULTS_DIR)  # noqa
from e4_plan import build_plan  # noqa: E402
import e4_results as RS  # noqa: E402
from e4_driver import gate_status  # noqa: E402

print("== results store:", RESULTS_DIR)
print("== states")
for s, info in all_states().items():
    for n in GRIDS:
        try:
            m = json.load(open(state_files(s, n)["meta"]))
            print("  %-7s_%d %-7s verified=%s t=%s h_RK3=%s" % (s, n, info["source"], m.get("verified"), m.get("t"),
                                                               m.get("h_RK3")))
        except Exception:
            print("  %-7s_%d %-7s (not built)" % (s, n, info["source"]))
plan = build_plan()
ids = RS.recorded_ids()
planned, done, stat = Counter(), Counter(), defaultdict(Counter)
fails, blocked = [], []
for g in plan:
    pend = False
    for e in g["entries"]:
        m = e["launch"] + "/" + e["measurement"]
        planned[m] += 1
        if RS.is_recorded_fast(e["entry_id"], ids):
            done[m] += 1
            try:
                r = json.load(open(RS.entry_path(e["entry_id"])))["row"]
                st = r["status"]
                if e["measurement"] == "CHK" and st == "ok" and not (r.get("count_detail") or {}).get("pass"):
                    st = "check_FAILED"
            except Exception:
                st = "unreadable"
            stat[m][st.split(":")[0] if st.startswith("error") else st] += 1
            if st != "ok":
                fails.append((e["entry_id"], st))
        else:
            pend = True
    if pend:
        gs = gate_status(g)
        if gs.startswith("blocked"):
            blocked.append((g["gid"], gs))
print("== entries done / planned")
for m in sorted(planned):
    print("  %-10s %5d / %5d   %s" % (m, done[m], planned[m], dict(stat[m])))
print("  all        %5d / %5d   non-ok %d" % (sum(done.values()), sum(planned.values()), len(fails)))
if a.failures:
    print("== non-ok entries")
    for eid, st in fails:
        print("  %-90s %s" % (eid, st[:120]))
print("== blocked groups:", len(blocked))
for x in blocked[:20]:
    print("  ", *x)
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
    print("== E4 jobs (squeue)")
    for line in q.splitlines():
        if " e4_" in line:
            print("  ", line)
except Exception as ex:
    print("== squeue failed:", ex)
try:
    lines = open(PROGRESS_LOG).read().splitlines()
    print("== progress.log (last 10 of %d lines)" % len(lines))
    for line in lines[-10:]:
        print("  ", line)
except Exception:
    print("== no progress.log yet")
