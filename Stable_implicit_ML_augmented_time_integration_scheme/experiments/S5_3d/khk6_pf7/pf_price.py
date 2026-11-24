"""pf_price.py -- V2 pricing per solve of the variant runs ("HERM lock6 + piece floor 1e-7", NOT the lock) with the SAME
pricing the locked six-KH runs got (job 30083739 = benign_v1/bn_khk_price.py, reused, unchanged): sweep10's
hermlocked/hl_price10i.py (dry matcher first, then lane decisions 13-15: every solve at its own GMRES count, start ramp
excluded) and hl_price10kb.py (mean-count cross-check), each case on its OWN V2 main table (the six-KH job's
tables/<case>__main.json, staged sha-checked into the variant RUN/tables by pf_job stage).  No jax; read only on the runs.
The one difference from bn_khk_price.main: the pricers' registries are wired with the rungs THIS job ran for each case
(bn_khk_price.wire gives every case the full 28-rung ladder; the variant runs a per-case subset), and the delivery table
runs_by_rung.csv keeps only those rungs (bn_khk_price.post writes one row per (case, rung of its LADDER)).
    python -B pf_price.py --run RUN --hl HL --plan RUN/plan.json [--only controls|all]
Exit: 0 ok; 2 refused (inputs); 3 dry matcher failed; 4 a pricer failed; 6 a cross-check failed."""
import argparse
import csv
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (os.path.join(S5, "hermlocked"), BNV, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import bn_khk_price as BKP  # noqa: E402  (pure python at import)


def plan_rungs(plan, only="all"):
    """{case: [N, ...]} of the plan (only 'controls': the identity-control rungs)"""
    out = {}
    for r in plan["runs"]:
        if only == "controls" and not r["control"]:
            continue
        out.setdefault(r["case"], []).append(int(r["N"]))
    return {c: sorted(v) for c, v in out.items()}


def wire_subset(rungs):
    """bn_khk_price.wire, with each case's own rung list"""
    J8, J10 = BKP.wire(list(rungs))
    for c, ns in rungs.items():
        J10.CASES10[c]["rungs"] = tuple(ns)
        J8.CASES8[c] = J10.CASES10[c]
    return J8, J10


def filter_runs_csv(hl, rungs):
    """keep only the rows of the rungs this job ran (post wrote one per (case, LADDER rung)); returns (kept, dropped)"""
    p = os.path.join(hl, "khk_priced", "runs_by_rung.csv")
    rows = list(csv.DictReader(open(p, newline="")))
    keep = [r for r in rows if int(r["N"]) in rungs.get(r["case_code"], ())]
    for r in keep:
        r["scheme"] = "HERM lock6 + piece floor 1e-7 (NOT the lock)"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(keep)
    return len(keep), len(rows) - len(keep)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hl", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--only", choices=("controls", "all"), default="all")
    a = ap.parse_args(argv)
    plan = json.load(open(a.plan))
    planned = plan_rungs(plan, a.only)
    rungs, missing = {}, []
    for c, ns in planned.items():
        for n in ns:
            rec = os.path.join(a.run, "runs", BKP.ARM, c, "N%04d" % n, "plain", "hl_records", "hl_rec.json")
            if os.path.isfile(rec):
                rungs.setdefault(c, []).append(n)
            else:
                missing.append((c, n))
    cases = sorted(rungs)
    if not rungs:
        BKP.say("REFUSED: no planned run has records (%d planned)" % len(missing))
        return 4
    if not BKP.stage(a.run, a.hl, cases):
        return 2
    wire_subset(rungs)
    BKP.LADDER = tuple(sorted(set(n for ns in rungs.values() for n in ns)))   # post's row loop (filtered below)
    import hl_price10i as P13
    import hl_price10kb as PKB
    res = dict(rungs=rungs, only=a.only, planned_without_records=missing,
               note="a planned run without hl_records/hl_rec.json (guard abort / crash) is not priced; listed here")
    if not os.path.isfile(os.path.join(a.hl, "MATCH_OK.json")):
        rc = P13.main(["--hl", a.hl, "--dry"])
        res["dry_rc"] = rc
        if rc:
            BKP.say("dry matcher FAILED (%s): no pricing" % os.path.join(a.hl, "MATCH_FAIL.json"))
            BKP.wjson(os.path.join(a.hl, "khk_priced", "done.json"), dict(res, ok=False))
            return 3
    res["dry"] = json.load(open(os.path.join(a.hl, "MATCH_OK.json")))
    if not os.path.isfile(os.path.join(a.hl, "price10_ld13", "done.json")):
        res["ld13_rc"] = P13.main(["--hl", a.hl])
    res["ld13"] = json.load(open(os.path.join(a.hl, "price10_ld13", "done.json")))
    if not os.path.isfile(os.path.join(a.hl, "price10_fallback_kbar", "done.json")):
        res["kbar_rc"] = PKB.main(["--hl", a.hl])
    res["kbar"] = {k: v for k, v in json.load(open(os.path.join(a.hl, "price10_fallback_kbar", "done.json"))).items()
                   if k != "runs"}
    if not res["ld13"].get("ok"):
        BKP.wjson(os.path.join(a.hl, "khk_priced", "done.json"), dict(res, ok=False))
        return 4
    ok, cross = BKP.post(a.hl, cases)
    kept, dropped = filter_runs_csv(a.hl, rungs)
    if missing:
        BKP.say("planned runs WITHOUT records (not priced): %s" % missing)
    res.update(cross_ok=ok, ok=bool(ok), rows_kept=kept, rows_dropped_not_run=dropped)
    BKP.wjson(os.path.join(a.hl, "khk_priced", "done.json"), res)
    BKP.say("variant pricing (%s): %d rows kept, %d LADDER rows not run dropped; cross-checks %s" % (a.only, kept, dropped,
                                                                                                   ok))
    return 0 if ok else 6


if __name__ == "__main__":
    sys.exit(main())
