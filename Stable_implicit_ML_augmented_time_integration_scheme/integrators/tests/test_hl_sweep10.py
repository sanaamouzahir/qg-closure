"""test_hl_sweep10.py -- the sweep-under-the-lock job (experiments/S5_3d/hermlocked/hl_job10.py), laptop, no jax:
  (1) the plan: 5 TGV conductions x 22 rungs + KH 0.0336 x 19 rungs, x {herm_lock6, hermes_lock6} = 258 rows, the
      cs16 ladders exactly; every case has a pinned reference sha and its own cs16 table;
  (2) per fetched case (TGV kappa0 0.8 N 130, KH kappa0 0.0336 N 160): its own measured net price from its own table,
      and the published cs16 HERM / HERMES costs of those runs reproduced exactly by the job's pricer.
HL_ITEM7_FETCH = the folder holding the fetched ORCD files under their absolute paths; without it (2) is skipped.
    python integrators/tests/test_hl_sweep10.py"""
import csv
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SI)
sys.path.insert(1, os.path.join(SI, "experiments", "S5_3d", "hermlocked"))
import hl_job10 as J10  # noqa: E402
import hl_job8 as J8  # noqa: E402

OK = []


def check(name, ok):
    OK.append((name, bool(ok)))
    print("%s %s" % ("OK  " if ok else "FAIL", name), flush=True)


def plan():
    rows = J10.plan_rows10("/x")
    by = {}
    for r in rows:
        by.setdefault(r["case"], set()).add(r["rung"])
    check("plan: %d rows; cases %s; TGV ladders 22 rungs (6..1470), KH 19 rungs (6..1810); both arms" % (
        len(rows), sorted(by)), len(rows) == 258 and len(by) == 6 and
        all(sorted(v) == list(J10.LADDER_TGV) for c, v in by.items() if c.startswith("TGV")) and
        sorted(by["KHk0p0336_64"]) == list(J10.LADDER_KH) and {r["arm"] for r in rows} == set(J8.ARMS8))
    check("cases: each has a pinned reference sha, its own cs16 table, and is priced through hl_job8's helpers",
          all(len(c["reference_sha256"]) == 64 and c["tables"] == ("%s__main.json" % k,) and k in J8.CASES8
              for k, c in J10.CASES10.items()))


def prices(fetch):
    import hl_v2price as V
    cs = os.path.join(fetch, "orcd", "scratch", "orcd", "010", "sanaamz", "inloop1", "cs16", "run_1")
    pub = os.path.join(cs, "report", "runs_all.csv")
    rows = list(csv.DictReader(open(pub, newline="", encoding="utf-8")))
    tmp = tempfile.mkdtemp()
    try:
        for case, N in J10.SHORT10:
            price, parts = V.net_price_of(os.path.join(cs, "tables", "%s__main.json" % case))
            P = J8.price8(None, case, N, wp_out=cs)
            check("%s: own net price %.4f (feq %.4f + norm %.4f + axpy %.4f) = the pricer's %.4f; no agree.json -> {}" % (
                case, price, parts["feq_measured"], parts["norm"], parts["axpy"], P.net_price),
                abs(P.net_price - price) < 1e-12 and P.ag == {})
            keep = [dict(r, dir=os.path.join(fetch, r["dir"].lstrip("/"))) for r in rows
                    if r["case"] == case and r["N"] == str(N) and r["arm"] in ("HERM", "HERMES")]
            p = os.path.join(tmp, case + ".csv")
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(keep)
            rep = J8.reproduce8(None, case, wp_out=cs, published=p)
            check("%s N %d: published HERM / HERMES costs reproduced %s" % (
                case, N, [(x["arm"], x["published"], x["recomputed"]) for x in rep["rows"]]), rep["ok"] and rep["n"] == 2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    plan()
    fetch = os.environ.get("HL_ITEM7_FETCH")
    if not fetch:
        print("SKIP the data tests: HL_ITEM7_FETCH not set")
    else:
        prices(fetch)
    nf = [n for n, ok in OK if not ok]
    print("test_hl_sweep10: %d/%d %s" % (len(OK) - len(nf), len(OK), "OK" if not nf else "FAILED: %s" % nf))
    return 0 if not nf else 1


if __name__ == "__main__":
    sys.exit(main())
