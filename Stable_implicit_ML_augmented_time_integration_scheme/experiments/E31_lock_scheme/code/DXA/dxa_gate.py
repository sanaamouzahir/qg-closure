"""E31 DXA per-case gate (pure python, CPU; DXA-FIX 2026-10-14).  The first chain gated every reference chain on ONE
afterok of the whole state check, so the TGVL pair's FAIL cancelled the KHr / B2 / H1 / Q1a / HOT references.  Now each
reference chain waits on its OWN gate job:
    python dxa_gate.py KHr,B2          (DS refs)      python dxa_gate.py H1,Q1a,HOT     (DH refs)
exit 0 iff every named case passed: pairs KHr / B2 / H1 / Q1a / TGVL from results/R/dxa/state_check.json
("pairs"[case]["pass"]), HOT from results/R/dxa/hot_prep.json ("pass"; the bump has no parent run, its checks are the
prep's).  Exit 4 = a named case failed or its record is missing (the case's chain is then cancelled by afterok, and
only that chain).  Prints one line per case.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
DXA_RES = os.path.join(E31, "results", "R", "dxa")
CASES = ("KHr", "B2", "H1", "Q1a", "TGVL", "HOT")


def verdict(case, res=None):
    res = res or DXA_RES
    try:
        if case == "HOT":
            r = json.load(open(os.path.join(res, "hot_prep.json")))
            return bool(r.get("pass") is True), "hot_prep.json pass=%s" % r.get("pass")
        p = json.load(open(os.path.join(res, "state_check.json")))["pairs"].get(case)
        if p is None:
            return False, "state_check.json has no pair %s" % case
        why = "pass=%s fine %s / coarse %s, identity %.1e" % (
            p.get("pass"), p["fine"].get("admission", p["fine"].get("builder_ok")),
            p["coarse"].get("admission", p["coarse"].get("builder_ok")), p.get("restriction_preserves_totals_rel", -1))
        return bool(p.get("pass") is True), why
    except Exception as ex:
        return False, "record unreadable: %s %s" % (type(ex).__name__, ex)


def main(argv):
    names = [c for c in (argv[1].split(",") if len(argv) > 1 else []) if c]
    if not names or any(c not in CASES for c in names):
        print("usage: dxa_gate.py <cases from %s, comma-separated>" % (",".join(CASES),))
        return 2
    ok = True
    for c in names:
        v, why = verdict(c)
        ok = ok and v
        print("== DXA GATE %s %s (%s)" % (c, "PASS" if v else "FAIL", why))
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main(sys.argv))
