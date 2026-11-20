"""test_hl_item7.py -- the item-7 job (experiments/S5_3d/hermlocked/hl_job8.py) on the laptop, no jax:
  (1) the plan: 2 cases x 4 rungs x 2 arms = 16 rows, lock6 flag sets, both arms;
  (2) the same lock: every LOCK_FILES sha of this tree == the ruling-7 run's recorded CODE_SHA256_hl.txt (fetched
      read-only), and a changed byte is caught;
  (3) each case's own measured net price from its own table (KHr_64 0.2902; TGVk0p1_64 the cs16 table's sum);
  (4) the pricer reproduces the published HERM / HERMES costs of the fetched stored runs of each case (KHr_64 N 160 from
      the work-precision job, TGVk0p1_64 N 130 from the conduction sweep: no agree.json there), to 1e-9 relative.
HL_ITEM7_FETCH = the folder holding the fetched ORCD files under their absolute paths (orcd/scratch/...); without it the
data tests are skipped and said so.
    python integrators/tests/test_hl_item7.py"""
import csv
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SI)
HLDIR = os.path.join(SI, "experiments", "S5_3d", "hermlocked")
sys.path.insert(1, HLDIR)
import hl_job8 as J8  # noqa: E402
import hl_driver as D  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

OK = []


def check(name, ok):
    OK.append((name, bool(ok)))
    print("%s %s" % ("OK  " if ok else "FAIL", name), flush=True)


def plan():
    rows = J8.plan_rows8("/x")
    cells = {(r["case"], r["rung"], r["arm"]) for r in rows}
    check("plan: 16 rows = {KHr_64, TGVk0p1_64} x {130, 260, 520, 1040} x {herm_lock6, hermes_lock6} (%d)" % len(rows),
          len(rows) == 16 and len(cells) == 16 and {c for c, _, _ in cells} == {"KHr_64", "TGVk0p1_64"} and
          {n for _, n, _ in cells} == {130, 260, 520, 1040} and {a for _, _, a in cells} == {"herm_lock6", "hermes_lock6"})
    check("plan: both arms on the lock6 flag set, HERM and HERMES",
          all(D.flags_of(a) == HL.FLAGSETS["lock6"] for a in J8.ARMS8) and
          sorted(D.who_of(a) for a in J8.ARMS8) == ["HERM", "HERMES"])


def lock(fetch):
    run7 = os.path.join(fetch, "orcd", "scratch", "orcd", "010", "sanaamz", "hermlocked3d", "run_1")
    ok, rows = J8.lock_same(run7, SI)
    check("same lock: %d lock files of this tree == the ruling-7 run's recorded sha (%s)" % (
        len(rows), [r["file"] for r in rows if not r["same"]]), ok and len(rows) == len(J8.LOCK_FILES))
    tmp = tempfile.mkdtemp()
    try:
        f = J8.LOCK_FILES[0]
        dst = os.path.join(tmp, *f.split("/"))
        for g in J8.LOCK_FILES:
            p = os.path.join(tmp, *g.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copy2(os.path.join(SI, *g.split("/")), p)
        with open(dst, "a") as fh:
            fh.write("\n# one changed byte\n")
        ok2, rows2 = J8.lock_same(run7, tmp)
        check("same lock: one changed lock file is caught (%s)" % [r["file"] for r in rows2 if not r["same"]],
              not ok2 and [r["file"] for r in rows2 if not r["same"]] == [f])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def prices(fetch):
    import hl_v2price as V
    base = os.path.join(fetch, "orcd", "scratch", "orcd", "010", "sanaamz", "inloop1")
    wp_out = {"KHr_64": os.path.join(base, "wp16", "run_1"), "TGVk0p1_64": os.path.join(base, "cs16", "run_1")}
    for case, c in J8.CASES8.items():
        tab = os.path.join(wp_out[case], "tables", c["tables"][0])
        price, parts = V.net_price_of(tab)
        P = J8.price8(None, case, 130, wp_out=wp_out[case])
        check("%s: own measured net price %.4f = feq %.4f + norm %.4f + axpy %.4f; the pricer's own %.4f%s" % (
            case, price, parts["feq_measured"], parts["norm"], parts["axpy"], P.net_price,
            "" if c["net_price_expected"] is None else " (expected %.4f)" % c["net_price_expected"]),
            abs(P.net_price - price) <= 1e-12 and (c["net_price_expected"] is None or
                                                   abs(price - c["net_price_expected"]) <= J8.NET_PRICE_TOL))
    check("TGVk0p1_64: the sweep wrote no agree.json; the pricer reads none (agreement {})",
          not os.path.exists(os.path.join(wp_out["TGVk0p1_64"], "tables", "agree.json")) and
          J8.price8(None, "TGVk0p1_64", 130, wp_out=wp_out["TGVk0p1_64"]).ag == {})
    import json
    for case, sub, rung in (("KHr_64", "wp16/run_1/solver/HERMES/KHr_64/N0160/IL2", 130),
                            ("TGVk0p1_64", "cs16/run_1/solver/HERMES/TGVk0p1_64/N0130/IL2", 1040)):
        rw = json.load(open(os.path.join(base, *sub.split("/"), "row.json")))
        P = J8.price8(None, case, rung, wp_out=wp_out[case])
        c = P.run_cost(rw["ledger"], (rw.get("ledger_by_comp") or {}).get("start") or {})
        fit = P.WR.choose_fit(P.fits, P.ag.get("hermes"), "hermes", "hermes_r", "joint", rung)[1]
        check("%s at item-7 rung N %d: a stored HERMES ledger prices with no missing key (%s), fit rule '%s', C %.1f" % (
            case, rung, P.missing(rw["ledger"]), fit.get("rule"), c), not P.missing(rw["ledger"]) and c > 0)
    pubs = {"KHr_64": (os.path.join(wp_out["KHr_64"], "report_wp_report2", "runs_all.csv"), "160"),
            "TGVk0p1_64": (os.path.join(wp_out["TGVk0p1_64"], "report", "runs_all.csv"), "130")}
    tmp = tempfile.mkdtemp()
    try:
        for case, (pub, N) in pubs.items():
            rows = list(csv.DictReader(open(pub, newline="", encoding="utf-8")))
            keep = []
            for r in rows:
                if r["case"] == case and r["N"] == N and r["arm"] in ("HERM", "HERMES"):
                    r = dict(r, dir=os.path.join(fetch, r["dir"].lstrip("/")))
                    keep.append(r)
            p = os.path.join(tmp, case + ".csv")
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(keep)
            rep = J8.reproduce8(None, case, wp_out=wp_out[case], published=p)
            check("%s N %s: published HERM / HERMES costs reproduced by the item-7 pricer %s" % (
                case, N, [(x["arm"], x["published"], x["recomputed"]) for x in rep["rows"]]),
                rep["ok"] and rep["n"] == 2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def dry8_step_costs(fetch):
    """the REAL records of dry8 job 29721644 (fixtures dry8_29721644_<case>_<arm>_hl_rec.json + d8_<flow>_<who>/solves_k.csv,
    fetched read-only; hl_rec shas a7e08234 / b753ad45 / fd88f3f7 / d6c24f98): the Section 9 steps.csv carries no cost
    (the job's per-step check read an absent column and failed all 4 runs); step_costs prices every step with every
    solve at its own k, the attribution of solves to steps is verified, and the steps sum to the run's cost exactly"""
    import copy
    import json
    import hl_tables as T
    base = os.path.join(fetch, "orcd", "scratch", "orcd", "010", "sanaamz", "inloop1")
    wp_out = {"KHr_64": os.path.join(base, "wp16", "run_1"), "TGVk0p1_64": os.path.join(base, "cs16", "run_1")}
    for case in J8.CASES8:
        for arm in J8.ARMS8:
            stem = os.path.join(HERE, "fixtures", "dry8_29721644_%s_%s" % (case, arm))
            d = json.load(open(stem + "_hl_rec.json"))
            rd = T.RecData(d["rec"])
            run_dir = os.path.join(HERE, "fixtures", "d8_%s_%s" % (case.split("_")[0], arm.split("_")[0]))   # short:
            P = J8.price8(None, case, 130, run_dir, wp_out=wp_out[case])          # Windows path length
            tabs = T.build(rd, dict(d["meta"], counted_steps=len(rd.steps)), P)
            C = tabs["runs"][0]["C"]
            sc, att = J8.step_costs(rd, P, d["meta"]["run"])
            ssum = sum(r["C_step"] for r in sc)
            herm = D.who_of(arm) == "HERM"
            check("dry8 real records %s %s: steps.csv has no cost column (%s); %d steps C_step %s sum %.6f == run C %.6f; "
                  "solves attributed %s %s; net calls %s" % (
                      case, arm, "cost" in tabs["steps"][0], len(sc), [round(r["C_step"], 2) for r in sc], ssum, C,
                      att["ok"], att["n_solves"], [r["net_calls"] for r in sc]),
                  "cost" not in tabs["steps"][0] and P.solves is not None and len(sc) == len(rd.steps) == 3 and att["ok"]
                  and abs(ssum - C) <= 1e-9 * C and all(r["C_step"] > 0 for r in sc) and
                  all(abs(r["C_net"] - r["net_calls"] * P.net_price) < 1e-12 for r in sc) and
                  (all(r["net_calls"] == 0 for r in sc) if herm else sum(r["net_calls"] for r in sc) > 0))
            parts = [abs(r["C_step"] - r["C_accepted_attempt"] - r["C_rejected_attempts"] - r["C_fallback_pieces"] -
                         r["C_other"]) for r in sc]
            check("dry8 real records %s %s: parts + remainder = C_step; remainder (non-solve work) %s" % (
                case, arm, [round(r["C_other"], 3) for r in sc]),
                all(x <= 1e-9 * max(1.0, r["C_step"]) for x, r in zip(parts, sc)))
            P2 = copy.copy(P)
            P2.solves = [dict(r) for r in P.solves]
            run_rows = [r for r in P2.solves if r["phase"] != "start"]
            run_rows[0]["k"] += 1
            _sc2, att2 = J8.step_costs(rd, P2, d["meta"]["run"])
            check("dry8 real records %s %s: one solve's k changed -> the attribution check fails (%s)" % (
                case, arm, att2["bad"][:1]), not att2["ok"])


def main():
    plan()
    fetch = os.environ.get("HL_ITEM7_FETCH")
    if not fetch:
        print("SKIP the data tests: HL_ITEM7_FETCH not set")
    else:
        lock(fetch)
        prices(fetch)
        dry8_step_costs(fetch)
    nf = [n for n, ok in OK if not ok]
    print("test_hl_item7: %d/%d %s" % (len(OK) - len(nf), len(OK), "OK" if not nf else "FAILED: %s" % nf))
    return 0 if not nf else 1


if __name__ == "__main__":
    sys.exit(main())
