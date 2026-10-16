"""E31 DXA paired-cell rescore, version 2 (Opus judge 2026-10-16).  Same 22 ids, same sha gate and same scoring as v1
(code/DXA/dxa_rescore_paired_v1.py, sha fa58b56e), which ran as ORCD job 26040187: rc=0, 18 of 22 files.

Why v2: two defects of v1, both reporting, neither changes a number.
  1. Silent skip.  e31_rescore.py does `continue` with no output when a cell has no states folder; v1 only listed the
     ids without a file under "no_file" and ASSERTED in a note that they were failed_start cells, without checking.
     v2 checks every id BEFORE scoring: states folder present?  entry status?  An id with no states whose entry is not
     failed_start (or has no entry) is SKIP-UNEXPECTED -> exit 5 (a STOP for the judge), never rc 0.
  2. Empty files counted as written.  A cell whose saved states fall on units the reference never saved gets a file
     with errs {} (v1: B2_128 x1 lastgood 421, x2 lastgood 306).  v1 counted them in "written" (18); v2 counts them
     as EMPTY with their missing reference units.  26040187 really scored 16 cells, not 18.
Every id gets one printed line: SCORED n | EMPTY (missing ref units) | SKIP-EXPECTED (failed_start, no states) |
SKIP-UNEXPECTED.  Exit: 0 clean, 3 e31_rescore rc != 0, 5 any SKIP-UNEXPECTED, 2 sha gate.

    python DXA/dxa_rescore_paired_v2.py                  (ORCD, from code/: gate, classify, score, classify again)
    python DXA/dxa_rescore_paired_v2.py --audit-local    (laptop: classify the FETCHED v1 output from local entries +
                                                          rescore files; reads only, writes nothing, no pool access)
"""
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
E31 = os.path.dirname(CODE)
sys.path.insert(0, HERE)
from dxa_rescore_paired_v1 import IDS, SHAS, sha  # noqa: E402  (same ids and gate as v1, by import)

POOL_STATES_R = "/orcd/pool/005/sanaamz/E31/states/R"
ENT = os.path.join(E31, "results", "R", "entries")
RS = os.path.join(E31, "results", "R", "rescore")
EXPECTED_SKIP_STATUS = ("failed_start",)          # failed_start writes no state (march: last_valid has no state_saved)


def entry_status(i):
    p = os.path.join(ENT, i + ".json")
    if not os.path.exists(p):
        return None
    return (json.load(open(p)).get("row") or {}).get("status")


def classify(i, has_states):
    """One id -> (class, detail).  has_states: the states folder exists (ORCD) / a rescore file exists (audit)."""
    st = entry_status(i)
    q = os.path.join(RS, i + ".json")
    if not has_states:
        if st in EXPECTED_SKIP_STATUS:
            return "SKIP-EXPECTED", "entry status %s, no saved states" % st
        return "SKIP-UNEXPECTED", "entry status %r but no saved states" % (st,)
    if not os.path.exists(q):
        return "SKIP-UNEXPECTED", "states present but no rescore file written (entry status %r)" % (st,)
    r = json.load(open(q))
    errs = {k: v for k, v in (r.get("errs") or {}).items() if v is not None}
    if not errs:
        return "EMPTY", "entry status %s; reference has no state at unit(s) %s" % (st, r.get("missing_ref_units"))
    return "SCORED", "%d error(s), entry status %s, missing ref units %s" % (len(errs), st, r.get("missing_ref_units"))


def report(cls):
    n = {}
    for i in IDS:
        c, d = cls[i]
        n[c] = n.get(c, 0) + 1
        print("%-16s %-36s %s" % (c, i, d))
    print("== DXA RESCORE PAIRED v2: " + ", ".join("%s %d" % (k, n[k]) for k in sorted(n)) + " (of %d)" % len(IDS))
    return n


def main():
    if "--audit-local" in sys.argv:
        cls = {i: classify(i, os.path.exists(os.path.join(RS, i + ".json"))) for i in IDS}
        n = report(cls)
        return 5 if n.get("SKIP-UNEXPECTED") else 0
    got = {os.path.relpath(p, CODE): (sha(p) if os.path.exists(p) else None) for p in SHAS}
    bad = [k for k, p in zip(got, SHAS) if got[k] != SHAS[p]]
    if bad:
        print("DXA RESCORE PAIRED v2 REFUSED: sha mismatch %s (got %s)" % (bad, got))
        return 2
    states = {i: os.path.isdir(os.path.join(POOL_STATES_R, i)) for i in IDS}
    pre = {i: classify(i, states[i])[0] for i in IDS if not states[i]}
    for i, c in sorted(pre.items()):
        print("PRE  %-16s %s" % (c, i))
    t0 = time.time()
    cp = subprocess.run([sys.executable, os.path.join(CODE, "e31_rescore.py"), "R"] + IDS, cwd=CODE)
    cls = {i: classify(i, states[i]) for i in IDS}
    n = report(cls)
    rec = {"version": "dxa_rescore_paired_v2", "job": os.environ.get("SLURM_JOB_ID"), "started_unix": t0,
           "wall_s": time.time() - t0, "rc_e31_rescore": cp.returncode, "shas": got, "ids": IDS,
           "class": {i: {"class": cls[i][0], "detail": cls[i][1]} for i in IDS}, "counts": n}
    out = os.path.join(E31, "results", "R", "dxa", "rescore_paired_v2.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    os.replace(out + ".tmp", out)
    if cp.returncode != 0:
        return 3
    return 5 if n.get("SKIP-UNEXPECTED") else 0


if __name__ == "__main__":
    sys.exit(main())
