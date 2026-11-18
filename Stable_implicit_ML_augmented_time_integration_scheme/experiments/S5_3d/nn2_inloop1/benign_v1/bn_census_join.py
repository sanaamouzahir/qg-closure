"""bn_census_join.py -- additive repair for census_3 (job 29567024): bn_herm wrote bn_scalars.csv with EMPTY step / solve
columns (the pass recorder's _last_row did not carry them), so the census tables found no scalars (C5 empty).  The rows
are in pass order, full-step passes k >= 1 only, so they are joined back to their solve by walking the run's solves.csv
(kind full, in solve order): a full solve with npass P owns the next P - 1 rows, k = 1 .. P - 1.  Validation per row:
k matches, and ch22 == log10(max(q_k, 1e-3)) with q_k from the solve's own q_phi_list (|diff| <= 1e-12); any mismatch
refuses the run (no partial join).  Also writes a minimal row.json (dt, N, T) from steps.csv for bn_census.tables.
    python -B bn_census_join.py --src TREE --dst TREE2     (TREE = <case>/N<NNNN>/plain/{solves,steps,bn_scalars}.csv)"""
import argparse
import csv
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bn_classes as BC  # noqa: E402


def join_one(src, dst):
    sol = [r for r in csv.DictReader(open(os.path.join(src, "solves.csv"), newline="")) if r["kind"] == "full"]
    sc = list(csv.DictReader(open(os.path.join(src, "bn_scalars.csv"), newline="")))
    i, out = 0, []
    for s in sol:
        q = BC.parse_list(s["q_phi_list"])
        for k in range(1, int(s["npass"])):
            if i >= len(sc):
                raise ValueError("ran out of scalar rows at solve %s k %d" % (s["solve"], k))
            r = sc[i]
            if int(r["k"]) != k:
                raise ValueError("row %d: k %s != %d (solve %s)" % (i, r["k"], k, s["solve"]))
            want = math.log10(max(q[k] if q[k] is not None else 1.0, 1e-3))
            if abs(float(r["ch22"]) - want) > 1e-12:
                raise ValueError("row %d: ch22 %r != log10 q %r" % (i, r["ch22"], want))
            out.append(dict(r, step=s["step"], solve=s["solve"]))
            i += 1
    if i != len(sc):
        raise ValueError("%d scalar rows left over" % (len(sc) - i))
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "bn_scalars.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sc[0].keys()) if sc else ["step"])
        w.writeheader()
        for r in out:
            w.writerow(r)
    st = list(csv.DictReader(open(os.path.join(src, "steps.csv"), newline="")))
    for f in ("solves.csv", "steps.csv"):
        with open(os.path.join(src, f), "rb") as a, open(os.path.join(dst, f), "wb") as b:
            b.write(a.read())
    dt = float(st[0]["dt"])
    N = int(os.path.basename(os.path.dirname(dst.rstrip("/\\")))[1:])
    T = float(st[-1]["t"])
    with open(os.path.join(dst, "row.json"), "w") as fh:
        json.dump(dict(dt=dt, N=N, T=T, note="minimal row from steps.csv (bn_census_join)"), fh)
    return len(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args(argv)
    bad, n = [], 0
    for d in sorted(glob.glob(os.path.join(a.src, "*", "N*", "plain"))):
        rel = os.path.relpath(d, a.src)
        try:
            n += join_one(d, os.path.join(a.dst, rel))
        except (ValueError, OSError, KeyError) as ex:
            bad.append("%s: %s" % (rel, ex))
    print("joined %d scalar rows; %d runs refused %s" % (n, len(bad), bad[:5]))
    return 0 if not bad else 4


if __name__ == "__main__":
    sys.exit(main())
