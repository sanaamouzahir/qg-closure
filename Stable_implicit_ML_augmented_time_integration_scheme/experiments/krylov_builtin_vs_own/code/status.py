"""KB status (pure python, no jax: safe on the ORCD login node).
    ~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python status.py [--failures] [--results results]
Prints entries done / planned per op; statuses; failed checks; non-ok entries (--failures); blocked groups; active
claims; KB jobs; last lines of progress.log.
"""
import argparse
import json
import os
import subprocess
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--failures", action="store_true")
ap.add_argument("--results", default=None)
a = ap.parse_args()
if a.results:
    os.environ["KB_RESULTS_DIR"] = a.results

from kb_paths import CLAIMS_DIR, PROGRESS_LOG, RESULTS_DIR  # noqa: E402
from kb_plan import build_plan  # noqa: E402
import kb_results as RS  # noqa: E402
from kb_driver import gate_status  # noqa: E402

print("== results store:", RESULTS_DIR)
plan = build_plan()
ids = RS.recorded_ids()
planned, done, stat = Counter(), Counter(), defaultdict(Counter)
fails, blocked = [], []
for g in plan:
    pend = False
    for e in g["entries"]:
        planned[e["op"]] += 1
        if RS.is_recorded_fast(e["entry_id"], ids):
            done[e["op"]] += 1
            r = RS.load_entry(e["entry_id"])["row"]
            st = r["status"]
            if e["op"] == "chk" and not (r.get("count_detail") or {}).get("pass"):
                st = "check_FAILED"
            stat[e["op"]][st.split(":")[0] + (":" + st.split(":")[1] if st.startswith("error") else "")] += 1
            if st != "ok":
                fails.append((e["entry_id"], st))
        else:
            pend = True
    if pend:
        gs = gate_status(g)
        if gs.startswith("blocked"):
            blocked.append((g["gid"], gs))
for op in planned:
    print("  %-7s %4d / %4d  %s" % (op, done[op], planned[op], dict(stat[op])))
print("== total %d / %d" % (sum(done.values()), sum(planned.values())))
print("== non-ok entries: %d" % len(fails))
if a.failures:
    for f in fails:
        print("   ", f)
print("== blocked groups: %d" % len(blocked))
for b in blocked[:10]:
    print("   ", b)
if os.path.isdir(CLAIMS_DIR):
    for fn in sorted(os.listdir(CLAIMS_DIR)):
        if fn.endswith(".json"):
            try:
                c = json.load(open(os.path.join(CLAIMS_DIR, fn)))
            except Exception:
                continue
            if c.get("status") == "active":
                print("== active claim", fn[:-5], c.get("job"), c.get("started"))
try:
    print(subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i %j %T %M %R"],
                         capture_output=True, text=True, timeout=60).stdout)
except Exception:
    pass
try:
    print("".join(open(PROGRESS_LOG).readlines()[-8:]))
except Exception:
    pass
