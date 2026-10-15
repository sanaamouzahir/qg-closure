"""X3: identity-cell gate for non-runner jobs (spec 0.7).  Reads the runner entry of the switch-off identity cell
SMOKE|TGVm_64|x10|n<k> (lead registry: n34 = item 2a) and requires the recorded errors at units 10 / 20 / 30 to equal the reference to ALL digits
(5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09).  Exit 0 = identical, 2 = missing, 3 = differs.
Usage: python x3_idcheck.py ID_SUFFIX [entries_dir]   e.g. n34   (default dir: E31_lock_scheme/results/R/entries)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EID = "SMOKE__TGVm_64__x10__%s"
REF = {"10": 5.218646823913908e-09, "20": 5.344722958653048e-09, "30": 5.484508254404822e-09}


def main():
    eid = EID % sys.argv[1]
    d = sys.argv[2] if len(sys.argv) > 2 else os.path.join(EXP, "E31_lock_scheme", "results", "R", "entries")
    p = os.path.join(d, eid + ".json")
    if not os.path.exists(p):
        print("IDCHECK MISSING %s" % p)
        return 2
    errs = json.load(open(p))["row"]["errs"]
    bad = {k: errs.get(k) for k, v in REF.items()
           if not (isinstance(errs.get(k), float) and math.isfinite(errs[k]) and errs[k] == v)}
    if bad:
        print("IDCHECK DIFFERS %s (expected %s)" % (bad, REF))
        return 3
    print("IDCHECK OK %s" % {k: errs[k] for k in REF})
    return 0


if __name__ == "__main__":
    sys.exit(main())
