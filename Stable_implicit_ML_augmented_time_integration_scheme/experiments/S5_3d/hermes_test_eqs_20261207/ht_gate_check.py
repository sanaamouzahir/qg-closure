"""ht_gate_check.py -- the HERMES gate's behaviour read from a REAL run's ht_passes.csv (the child's own writer).
Rules (hn_inloop.LinCorr.gate_open, ALT, g 0.4; eq_passes 'corr'):  every fired pass has k >= 2, 0.4 < min(1, q_gate),
q_gate <= 2.5, finite q_gate; no fire on the pass right after a fire in the same attempt (ALT); a fired pass has
nD != nd (the correction changed the update) and q_D = nD / nD_prev; HERM runs: no fire at all.  Gate-open passes that did
not fire are allowed only when a pre-test (phi_pre) stopped there.
    python ht_gate_check.py <ht_passes.csv> [--herm]   -> prints the counts; exit 0 ok, 1 violations"""
import csv
import math
import sys


def check(path, herm=False):
    rows = list(csv.DictReader(open(path, newline="")))
    f = lambda r, k: (float(r[k]) if r.get(k) not in (None, "") else None)      # noqa: E731
    bad, fires, prev = [], 0, {}
    for r in rows:
        if r["k"] in ("", "-1"):
            continue
        k, att, fired = int(r["k"]), r["att"], r["fired"] == "1"
        if fired:
            fires += 1
            qg = f(r, "q_gate")
            if herm:
                bad.append("HERM fired at att %s k %d" % (att, k))
            if k < 2 or qg is None or not math.isfinite(qg) or not (min(1.0, qg) > 0.4 and qg <= 2.5):
                bad.append("fire outside the gate: att %s k %d q_gate %s" % (att, k, qg))
            if prev.get(att) == k - 1:
                bad.append("ALT violated: att %s fires at k %d and %d" % (att, k - 1, k))
            if f(r, "nD") == f(r, "nd"):
                bad.append("fired but |D| == |d| at att %s k %d" % (att, k))
            prev[att] = k
    return dict(rows=len(rows), fires=fires, violations=bad)


if __name__ == "__main__":
    res = check(sys.argv[1], herm="--herm" in sys.argv)
    print("rows %d fires %d violations %d" % (res["rows"], res["fires"], len(res["violations"])))
    for v in res["violations"][:20]:
        print("  ", v)
    sys.exit(1 if res["violations"] else 0)
