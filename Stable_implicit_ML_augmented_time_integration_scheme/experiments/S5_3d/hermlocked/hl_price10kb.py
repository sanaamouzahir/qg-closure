"""hl_price10kb.py -- the sweep under the lock priced with the FALLBACK of ruling 11a (lane decision 20 Nov, option (b);
NOT the headline until the diagnosis says so).  No jax; READ ONLY on the run folders; everything goes to the separate
folder HL10/price10_fallback_kbar/.
Rule (11a): wp_report.price_run C_v2 with every solve at its own GMRES count WHEN the run's solve record passes wp's own
check (solves_k_check.json ok); otherwise C_v2_kbar (the run's mean count per solve) -- hl_v2price.WPPrice does exactly
this (bind() keeps the records only when the check passes).
Per-step costs: record passes -> hl_job8.step_costs (per solve, matched, sums to the run cost: checked); record fails ->
each step priced from its own ledger at that STEP's mean count (step_costs_kbar), which does NOT sum to the run's
mean-count cost (the price is quadratic in the mean count): the per-step checks are then 'n/a (solve record failed
wp's own check)' and the gap is written.
Outputs: price10_fallback_kbar/<arm>/<case>/N..../{step_costs.csv, step_costs_check.json, section10.json};
price10_fallback_kbar/runs10_fallback_kbar.csv and done.json.
    python -B hl_price10kb.py --hl HL10"""
import argparse
import csv
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402
import hl_job10 as J10  # noqa: E402

OUT = "price10_fallback_kbar"


def step_costs_kbar(rd, P, run):
    """every step (and its parts) priced from its own ledger at its own mean count (P._price(led, None, None))"""
    import hl_v2price as V
    import hl_tables as T
    rows = []
    for st in rd.steps:
        atts = st["atts"] or []
        acc = atts[-1]["ledger"] if (atts and st["outcome"] == "full") else {}
        rej, pcs = {}, {}
        for a_ in (atts[:-1] if st["outcome"] == "full" else atts):
            rej = T._add(rej, a_["ledger"])
        for p in st["pieces"]:
            pcs = T._add(pcs, p["ledger"])
        c = P._price(st["ledger"], None, None)
        ca, cr, cp = (P._price(x, None, None) if x else 0.0 for x in (acc, rej, pcs))
        n = V.split_nn(st["ledger"])[1]
        rows.append(dict(run=run, step=st["step"], t=st.get("t"), outcome=st["outcome"], C_step=c, C_accepted_attempt=ca,
                         C_rejected_attempts=cr, C_fallback_pieces=cp, C_other=c - ca - cr - cp, net_calls=n,
                         C_net=n * P.net_price))
    return rows


def one(hl, case, arm, N, d, out):
    import hl_tables as T
    import hl_job7 as J7
    import hl_driver as D
    from integrators.scheme import hermlocked as HL
    j = J.rjson(os.path.join(d, "hl_records", "hl_rec.json"))
    rd = T.RecData(j["rec"])
    na, why = J.nof_accept(d, None)
    P = J8.price8(hl, case, N, d)                              # bound: per-solve iff the record passes wp's check
    rec_ok = P.solves is not None
    tabs = T.build(rd, j["meta"], P)
    s10 = J7.section10_7(tabs["checks"], tabs["runs"][0], tabs["steps"], HL.FLAGSETS[D.ARMS7[arm][1]])
    C = tabs["runs"][0]["C"]
    if rec_ok:
        sc, att = J8.step_costs(rd, P, j["meta"]["run"])
        ssum = sum(r["C_step"] for r in sc)
        chk = dict(rule="per solve (record passes)", attributed=att["ok"], sum_C_step=ssum, run_C=C,
                   sum_equals_run_C=abs(ssum - C) <= 1e-9 * max(1.0, abs(C)))
    else:
        sc = step_costs_kbar(rd, P, j["meta"]["run"])
        ssum = sum(r["C_step"] for r in sc)
        chk = dict(rule="per-step mean count (the solve record failed wp's own check): not additive", attributed="n/a",
                   sum_C_step=ssum, run_C=C, sum_equals_run_C="n/a", sum_over_run_C=(ssum / C if C else None))
    os.makedirs(out, exist_ok=True)
    J8.write_step_costs(out, sc)
    J.wjson(os.path.join(out, "step_costs_check.json"), chk)
    J.wjson(os.path.join(out, "section10.json"), dict(nof_accepted=na, nof=why, checks=s10))
    r0 = tabs["runs"][0]
    return dict(arm=arm, case=case, N=N, nof_accepted=na, nof=why, solve_record_passes=rec_ok,
                cost_rule=("wp C_v2 per solve" if rec_ok else "wp C_v2_kbar (fallback: record failed)"), C=C,
                section10_ok=all(s10.values()), section10_failed=";".join(k for k, v in s10.items() if not v),
                per_step_rule=chk["rule"], sum_C_step=ssum, step_sum_check=chk["sum_equals_run_C"],
                err_rel_l2=r0.get("err_rel_l2"), err_scheme_norm=r0.get("err_scheme_norm"), dt=r0.get("dt"),
                passes_total=r0.get("passes_total"), net_calls=r0.get("net_calls"),
                net_fire_share=r0.get("net_fire_share"), steps_stopped_pass0=r0.get("steps_stopped_pass0"))


COLS = ("arm", "case", "N", "dt", "nof_accepted", "solve_record_passes", "cost_rule", "C", "section10_ok",
        "section10_failed", "per_step_rule", "sum_C_step", "step_sum_check", "err_rel_l2", "err_scheme_norm",
        "passes_total", "net_calls", "net_fire_share", "steps_stopped_pass0", "nof")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hl", required=True)
    a = ap.parse_args(argv)
    import hl_driver as D
    import hl_tables as T
    root = os.path.join(a.hl, "runs10")
    rows, errs = [], []
    for r in J10.plan_rows10(root):
        d = D.run_folder(root, r["arm"], r["case"], r["rung"])
        out = os.path.join(a.hl, OUT, r["arm"], r["case"], "N%04d" % r["rung"])
        if not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
            errs.append(dict(run=d, error="no records"))
            continue
        try:
            rows.append(one(a.hl, r["case"], r["arm"], r["rung"], d, out))
        except Exception as ex:                                     # noqa: BLE001  recorded
            errs.append(dict(run=d, error="%s: %s" % (type(ex).__name__, str(ex)[:300])))
    os.makedirs(os.path.join(a.hl, OUT), exist_ok=True)
    with open(os.path.join(a.hl, OUT, "runs10_fallback_kbar.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for r in rows:
            w.writerow([T._f(r.get(c)) for c in COLS])
    acc = [r for r in rows if r["nof_accepted"]]
    bad = [r for r in acc if not r["section10_ok"] or r["step_sum_check"] is False]
    res = dict(tree_commit=J.tree(), n=len(rows), n_accepted=len(acc), n_errors=len(errs), errors=errs,
               n_record_failed=sum(1 for r in acc if not r["solve_record_passes"]),
               n_not_completed=sum(1 for r in rows if not r["nof_accepted"]),
               check_failed=[(r["arm"], r["case"], r["N"], r["section10_failed"], r["step_sum_check"]) for r in bad],
               ok=not errs and not bad)
    J.wjson(os.path.join(a.hl, OUT, "done.json"), res)
    J.say("price10 fallback_kbar %s: %d runs (%d accepted, %d on the kbar fallback, %d not completed), %d errors, "
          "%d check failures" % ("OK" if res["ok"] else "STOP", len(rows), len(acc), res["n_record_failed"],
                                 res["n_not_completed"], len(errs), len(bad)))
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
