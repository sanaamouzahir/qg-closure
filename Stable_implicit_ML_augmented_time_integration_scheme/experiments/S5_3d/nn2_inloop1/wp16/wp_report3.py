"""wp_report3.py -- wp_report2.py (unchanged) + the coordinator's STOP of 16 Nov: the ARITHMETIC net price is the in-loop
scorecard's own number, never re-derived here.  il2_report2.py's C_nn = summary['cost']['C_nn_arith'] of each HERMES
run, written by nof.price -> hfa_report.flat_run -> ft3d.cost_of -> cost3d.cost_fields (nn_specs = ft3d.nn_specs: MAC/pt
+ tanh/pt from the net manifest, points = N^3, b_axpy = the slope of the LOCKED L40S table's axpy rows,
G10P_PRICE_ROOT).  This file reads that value from every HERMES run of this job (the same function ran inside the run)
and uses it as the arithmetic net cost:
    C_nn_arith = summary C_nn_arith (scorecard path) + the nzm projection (wp_report2)
    per-call value = summary C_nn_arith / net calls (reported per run and per flow)
The earlier axpy-rate number of wp_table (MACs at this job's own axpy slope) is kept as an information column only,
'C_nn_axpy_rate_estimate (not a convention)', never in the equal-error tables.  The measured price (nzm installed) stays
the other pricing.  Commands as wp_report.py."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wp_report as WR  # noqa: E402
import wp_report2 as W2  # noqa: E402  (installs its new_rows on WR)

_new_rows2 = WR.new_rows
SCORECARD_RULE = ("in-loop scorecard path: summary['cost']['C_nn_arith'] (nof.price -> hfa_report.flat_run -> "
                  "cost3d.cost_fields, ft3d.nn_specs, the locked L40S table)")


def new_rows(out, P, case, T, ag):
    rows = _new_rows2(out, P, case, T, ag)
    for r in rows:
        if r.get("arm") != "HERMES" or not r.get("dir"):
            continue
        sm = WR.rjson(os.path.join(r["dir"], "summary.json"), {}) or {}
        cn = (sm.get("cost") or {}).get("C_nn_arith") if isinstance(sm.get("cost"), dict) else None
        nn = int(r.get("nn_calls") or 0)
        r["C_nn_axpy_rate_estimate (not a convention)"] = r.get("C_nn_arith")
        if not WR.fin(cn):
            r["C_nn_arith"] = None
            r["C_arith_nn"] = None
            r["flags"] = (r.get("flags") or "") + "; no scorecard C_nn_arith in the summary: arithmetic pricing missing"
            continue
        proj = r.get("C_projection") or 0.0
        r["C_nn_arith_scorecard"] = cn
        r["nn_arith_per_call_scorecard"] = (cn / nn) if nn else None
        r["C_nn_arith"] = cn + proj
        r["projection_share_of_net_arith"] = (proj / r["C_nn_arith"]) if r["C_nn_arith"] else None
        r["C_arith_nn"] = (r["C_v2"] + r["C_nn_arith"]) if WR.fin(r.get("C_v2")) else None
        r["nn_arith_rule"] = SCORECARD_RULE
    return rows


WR.new_rows = new_rows

if __name__ == "__main__":
    sys.exit(WR.main())
