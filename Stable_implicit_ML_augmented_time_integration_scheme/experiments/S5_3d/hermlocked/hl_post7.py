"""hl_post7.py -- after campaign7 (job 29720246) and the ruling-1..5 campaign (job 29607797), no jax, READ ONLY on the
run folders: for every run of HL/campaign7 (132) and HL/campaign (56), writes into a NEW folder HL/post7/:
  * the Section 10 record checks (hl_job7.section10_7 with the arm's own flag set) and nof's acceptance;
  * per-step costs (item 6) with hl_job8.step_costs: every solve at its own GMRES count, the solve-to-step matching
    check, and the sum of the step costs against an INDEPENDENT run total = the same price evaluated once on the run's
    aggregate ledger (run minus start) with all its run-phase solves;
  * the price per case:
      TGVL_64  the work-precision pricer (hl_v2price.WPPrice, bound to the run's solves_k) = the headline itself: its
               per-solve form IS the published convention, so the step costs sum to the headline C;
      TGC_64   the Part I V2 table (rcs quad_tables, the same a, b, c2, w) evaluated PER SOLVE (V2Solves).  The V2
               headline (ruling: mirror the V2 report) prices solves at the run's mean k (kbar), which is not additive
               over steps; rcs.py itself notes the kbar form is a lower bound by c2 n var(k).  So for TGC_64 the steps
               sum to the per-solve total, and BOTH totals are written (C_v2_headline, C_per_solve) with their ratio.
Outputs: post7/<campaign>/<arm>/<case>/N..../{step_costs.csv, step_costs_check.json, section10.json};
post7/runs_post7.csv (one row per run) and post7/post7.json (counts, failures).
    python -B hl_post7.py --hl HL"""
import argparse
import csv
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import hl_job as J  # noqa: E402

SOLVE_KEYS = ("solve_r", "solve_c", "gmres_it_r", "gmres_it_c", "warm_resid_r", "warm_resid_c")


class V2Solves(object):
    """the Part I V2 table priced per solve: non-solve keys exactly as rcs.priced_q (ops convention), each solve
    q_a + q_b k + q_c2 k^2 + q_w nA_r0 with its own k (solves_k.csv), net calls n x (net_price - axpy) as V2Price"""

    def __init__(self, table_json, net_price):
        import hl_v2price as V
        self.V = V
        self.P = V.V2Price(table_json, net_price=net_price)
        self.RC, self.tab, self.net_price = self.P.RC, self.P.tab, net_price
        self.solves = None

    def bind(self, run_dir):
        self.solves = None
        try:
            ok = json.load(open(os.path.join(run_dir, "solves_k_check.json"))).get("ok")
        except (OSError, ValueError):
            ok = False
        if ok:
            wp = os.path.join(J.S5, "nn2_inloop1", "wp16")
            if wp not in sys.path:
                sys.path.insert(0, wp)
            import wp_solvek as SK
            self.solves = SK.read(run_dir)
        return self

    def _price(self, led, start, seg):
        import hl_tables as T
        f, n = self.V.split_nn(led)
        if start:
            fs, ns = self.V.split_nn(start)
            f, n = {k: v for k, v in T._sub(f, fs).items() if v}, n - ns
        other = {k: v for k, v in f.items() if k not in SOLVE_KEYS}
        c, miss = self.RC.priced_q(other, self.tab, ops_only=True)
        if miss:
            raise self.V.MissingPrice("no V2 price for %s" % miss)
        t = self.tab
        for r in seg or ():
            g = r["g"]
            c += t["q_a_" + g] + t["q_b_" + g] * r["k"] + t["q_c2_" + g] * r["k"] ** 2
            if r["nA_r0"] and t.get("q_w_" + g) is not None and math.isfinite(t["q_w_" + g]):
                c += t["q_w_" + g] * r["nA_r0"]
        if n:
            c += n * (self.net_price - float(t[self.V.AXPY_N]))
        return float(c)


def runs_of(hl):
    out = []
    for camp in ("campaign7", "campaign"):
        root = os.path.join(hl, camp)
        for dp, _dn, fn in os.walk(root):
            if "hl_rec.json" in fn and os.path.basename(dp) == "hl_records":
                d = os.path.dirname(dp)
                arm, case, nn = os.path.relpath(d, root).split(os.sep)[:3]
                out.append((camp, arm, case, int(nn[1:]), d))
    return sorted(out)


def post_one(hl, camp, arm, case, N, d, out):
    import hl_tables as T
    import hl_job7 as J7
    import hl_job8 as J8
    import hl_driver as D
    from integrators.scheme import hermlocked as HL
    j = J.rjson(os.path.join(d, "hl_records", "hl_rec.json"))
    rd = T.RecData(j["rec"])
    meta = j["meta"]
    na, why = J.nof_accept(d, None)
    head = J7.price_for(hl, case, N, d)                     # the headline pricer (= price7)
    tabs = T.build(rd, meta, head)
    s10 = J7.section10_7(tabs["checks"], tabs["runs"][0], tabs["steps"], HL.FLAGSETS[D.ARMS7[arm][1]])
    C_head = tabs["runs"][0]["C"]
    if case == "TGC_64":
        P = V2Solves(os.path.join(J.paths(hl)["inputs"], "v2", "TGC_64.json"),
                     (J.done(hl, "stage7").get("net_price") or {}).get("price")).bind(d)
    else:
        P = head
    sc, att = J8.step_costs(rd, P, meta["run"])
    total, start = dict(rd.total_ledger), (rd.start or {}).get("ledger") or {}
    run_solves = [r for r in (P.solves or []) if r["phase"] != "start"]
    C_ps = P._price(total, start, run_solves) if P.solves is not None else None
    ssum = sum(r["C_step"] for r in sc)
    ident = C_ps is not None and abs(ssum - C_ps) <= 1e-9 * max(1.0, abs(C_ps))
    head_same = (case != "TGC_64" and C_ps is not None and abs(C_ps - C_head) <= 1e-9 * max(1.0, abs(C_head)))
    # ruling 11a (20 Nov): the headline is the case's published V2 rule (Part I: rcs mean count; TGVL: wp C_v2 per
    # solve); the OTHER convention is a second column: Part I -> per solve (C_ps); TGVL -> wp's mean-count C_v2_kbar
    if case == "TGC_64":
        C_alt, alt_rule = C_ps, "per solve (each solve at its own GMRES count), same V2 table"
    else:
        C_alt, alt_rule = head._price(total, start, None), "wp_report C_v2_kbar (mean GMRES count per solve)"
    os.makedirs(out, exist_ok=True)
    J8.write_step_costs(out, sc)
    J.wjson(os.path.join(out, "step_costs_check.json"), dict(
        attribution=att, sum_C_step=ssum, C_per_solve_independent=C_ps, identity=ident, C_headline=C_head,
        headline_rule=("V2 kbar (Part I ruling): not additive over steps" if case == "TGC_64" else
                       "WP per-solve = the per-solve total"), headline_equals_per_solve=head_same,
        C_other_convention=C_alt, other_convention=alt_rule))
    J.wjson(os.path.join(out, "section10.json"), dict(nof_accepted=na, nof=why, checks=s10))
    r0 = tabs["runs"][0]
    return dict(campaign=camp, arm=arm, case=case, N=N, nof_accepted=na, nof=why,
                section10_ok=all(s10.values()), section10_failed=";".join(k for k, v in s10.items() if not v),
                solves_attributed=att["ok"], step_sum_equals_per_solve_total=ident,
                C_headline=C_head, headline_rule=("rcs V2, mean GMRES count" if case == "TGC_64" else
                                                  "wp_report C_v2, per solve"),
                C_other_convention=C_alt, other_convention=alt_rule, C_per_solve=C_ps, sum_C_step=ssum,
                per_solve_over_headline=(C_ps / C_head if (C_ps and C_head) else None),
                status=r0.get("status"), err_rel_l2=r0.get("err_rel_l2"), err_scheme_norm=r0.get("err_scheme_norm"),
                passes_total=r0.get("passes_total"), counted_steps=r0.get("counted_steps"),
                steps_fell_back=r0.get("steps_fell_back"), net_calls=r0.get("net_calls"),
                net_fire_share=r0.get("net_fire_share"), steps_stopped_pass0=r0.get("steps_stopped_pass0"),
                C_net=r0.get("C_net"), dt=r0.get("dt"), dir=d)


COLS = ("campaign", "arm", "case", "N", "dt", "status", "nof_accepted", "section10_ok", "section10_failed",
        "solves_attributed", "step_sum_equals_per_solve_total", "C_headline", "headline_rule", "C_other_convention",
        "other_convention", "C_per_solve", "sum_C_step",
        "per_solve_over_headline", "err_rel_l2", "err_scheme_norm", "passes_total", "counted_steps", "steps_fell_back",
        "net_calls", "net_fire_share", "steps_stopped_pass0", "C_net", "nof", "dir")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hl", required=True)
    a = ap.parse_args(argv)
    rows, errs = [], []
    for camp, arm, case, N, d in runs_of(a.hl):
        out = os.path.join(a.hl, "post7", camp, arm, case, "N%04d" % N)
        try:
            rows.append(post_one(a.hl, camp, arm, case, N, d, out))
        except Exception as ex:                                     # noqa: BLE001  recorded
            import traceback
            errs.append(dict(run=d, error="%s: %s" % (type(ex).__name__, str(ex)[:300]), tb=traceback.format_exc()[-800:]))
    os.makedirs(os.path.join(a.hl, "post7"), exist_ok=True)
    import hl_tables as T
    with open(os.path.join(a.hl, "post7", "runs_post7.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for r in rows:
            w.writerow([T._f(r.get(c)) for c in COLS])
    bad = [r for r in rows if not (r["nof_accepted"] and r["section10_ok"] and r["solves_attributed"] and
                                   r["step_sum_equals_per_solve_total"])]
    res = dict(tree_commit=J.tree(), n=len(rows), n_errors=len(errs), errors=errs,
               not_ok=[(r["campaign"], r["arm"], r["case"], r["N"], r["nof_accepted"], r["section10_failed"],
                        r["solves_attributed"], r["step_sum_equals_per_solve_total"]) for r in bad],
               ok=not errs and not bad)
    J.wjson(os.path.join(a.hl, "post7", "post7.json"), res)
    J.say("post7 %s: %d runs, %d errors, %d not ok %s" % ("OK" if res["ok"] else "STOP", len(rows), len(errs), len(bad),
                                                          res["not_ok"][:10]))
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
