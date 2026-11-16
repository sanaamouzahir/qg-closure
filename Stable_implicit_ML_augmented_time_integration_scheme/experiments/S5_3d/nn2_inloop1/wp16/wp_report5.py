"""wp_report5.py -- wp_report4.py (unchanged) + Sanaa's ruling of 16 Nov (option a) on the arithmetic net price.

Finding (16 Nov): the scorecard's arithmetic net price per call = MAC/pt x 64^3 x b_axpy / price f, with b_axpy the
least-squares slope of the 4 axpy rows (n = 163840..1310720) of the locked L40S table.  Those rows all sit on the
~0.10 ms launch floor (intercept 0.103 ms), so the slope is timing noise: KH 1.01e-11 s/entry -> 1.010 f/call, TGV
5.05e-12 s/entry -> 0.509 f/call (leave-one-out 0.3-2.9 f), i.e. 1.2-2.4 TB/s of axpy traffic even in float32, above
the L40S peak (~0.86 TB/s).  Physically impossible -> unreliable.

Ruling:
  * headline cost = MEASURED net price (timed alone on the L40S under the zero-mean projection, projection included);
  * the arithmetic column stays beside it in every table, labelled ARITH_LABEL;
  * every verdict / ratio in the summary uses the measured pricing only;
  * the axpy-rate MAC estimate stays an information column ('C_nn_axpy_rate_estimate (not a convention)').
New outputs in report/ (the wp_report4 outputs are still written, with the arithmetic rows relabelled):
  equal_error_v5.csv / .md      one row per (case, norm, eps, other): measured ratio (headline) + arithmetic beside
  hermes_pricing_effect.csv     each HERMES row: cost measured vs arithmetic, HERMES / HERM at the same N both ways
  summary_v5.md                 the two tables above + the pricing rule
Commands as wp_report.py."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wp_report as WR  # noqa: E402
import wp_report4  # noqa: E402,F401  (installs report2 + report3 + report4 on WR)

ARITH_LABEL = "arithmetic (UNRELIABLE: axpy slope fitted on launch-floor timings)"
MEAS_LABEL = "measured (nzm, projection included) -- HEADLINE"
ROWS, EQ = [], []

_new_rows4 = WR.new_rows
_equal_error0 = WR.equal_error


def new_rows(out, P, case, T, ag):
    rows = _new_rows4(out, P, case, T, ag)
    for r in rows:
        r["C_headline"] = r.get("C_measured_nn")
        r["headline_pricing"] = "measured net price (Sanaa 16 Nov, option a)"
        r["C_arith_nn_label"] = ARITH_LABEL
    ROWS.extend(rows)
    return rows


def equal_error(rows, case):
    eq = _equal_error0(rows, case)
    for e in eq:
        if e["nn_pricing"] == "nn arithmetic":
            e["nn_pricing"] = ARITH_LABEL
            e["headline"] = False
        else:
            e["nn_pricing"] = MEAS_LABEL
            e["headline"] = True
    EQ.extend(eq)
    return eq


WR.new_rows = new_rows
WR.equal_error = equal_error


def g(x, fmt="%.4g"):
    return (fmt % x) if WR.fin(WR.fnum(x)) else "-"


def paired():
    """(case, norm, eps, other) -> measured cell + arithmetic cell side by side"""
    cells = {}
    for e in EQ:
        k = (e["case"], e["norm"], e["eps_target"], e["other"])
        cells.setdefault(k, {})["m" if e["headline"] else "a"] = e
    out = []
    for k in sorted(cells, key=lambda k: (k[0], k[1], -k[2], k[3])):
        m, a = cells[k].get("m") or {}, cells[k].get("a") or {}
        if m.get("C_HERMES") is None and m.get("C_other") is None:     # neither side reaches eps: no information
            continue                                                  # (one side reached -> kept, 'not reached' shown
        out.append(dict(case=k[0], norm=k[1], eps_target=k[2], other=k[3], pair=m.get("pair") or a.get("pair"),
                        C_HERMES_measured=m.get("C_HERMES"), C_HERMES_how=m.get("C_HERMES_how"),
                        C_other=m.get("C_other"), C_other_how=m.get("C_other_how"),
                        HERMES_over_other_measured=m.get("HERMES_over_other"),
                        C_HERMES_arith_UNRELIABLE=a.get("C_HERMES"),
                        HERMES_over_other_arith_UNRELIABLE=a.get("HERMES_over_other"),
                        flag=m.get("flag") or a.get("flag") or "",
                        headline_rule="measured net price; arithmetic column = " + ARITH_LABEL))
    return out


def effect():
    """each HERMES row: cost under both net prices, and HERMES / HERM at the same N under both"""
    herm = {(r["case"], r["N"]): r for r in ROWS if r.get("arm") == "HERM"}
    out = []
    for r in sorted((r for r in ROWS if r.get("arm") == "HERMES"), key=lambda r: (r["case"], r["N"])):
        h = herm.get((r["case"], r["N"])) or {}
        cm, ca, hm = WR.fnum(r.get("C_measured_nn")), WR.fnum(r.get("C_arith_nn")), WR.fnum(h.get("C_measured_nn"))
        nn = int(r.get("nn_calls") or 0)
        rm = cm / hm if WR.fin(cm) and WR.fin(hm) and hm else None
        ra = ca / hm if WR.fin(ca) and WR.fin(hm) and hm else None
        out.append(dict(case=r["case"], N=r["N"], eps_scheme=r.get("eps_scheme"), eps_rel_l2=r.get("eps_rel_l2"),
                        net_calls=nn, C_nn_measured=r.get("C_nn_measured"), C_nn_arith_UNRELIABLE=r.get("C_nn_arith"),
                        nn_per_call_measured=(WR.fnum(r.get("C_nn_measured")) / nn) if nn else None,
                        nn_per_call_arith_UNRELIABLE=(WR.fnum(r.get("C_nn_arith")) / nn) if nn else None,
                        C_HERMES_measured=cm, C_HERMES_arith_UNRELIABLE=ca, C_HERM_same_N=hm,
                        HERMES_over_HERM_measured=rm, HERMES_over_HERM_arith_UNRELIABLE=ra,
                        change_in_ratio_arith_minus_measured=(ra - rm) if (ra is not None and rm is not None) else None,
                        HERM_completed=h.get("completed"), HERMES_completed=r.get("completed")))
    return out


def write_md(path, eqp, eff):
    L = ["# Work-precision: cost at equal error (KH, TGV) -- measured net price headline", "",
         "Headline cost: the MEASURED net price (timed alone on the L40S under the zero-mean projection, projection "
         "included).  Every verdict and ratio below is on that pricing.  The column '%s' is shown beside it for "
         "reference only: its per-entry axpy slope was fitted on launch-floor timings (KH 1.01 f/call, TGV 0.51 f/call, "
         "physically impossible bandwidth).  Rows flagged '%s' keep their stored cost." % (ARITH_LABEL, WR.OLD_LABEL), "",
         "## Equal-error tables", "",
         "| case | norm | eps | other | C HERMES (measured) | C other | HERMES / other (measured) | "
         "HERMES / other (arith, UNRELIABLE) | HERMES how | other how | flag |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in eqp:
        L.append("| %s | %s | %.3g | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            e["case"], e["norm"], e["eps_target"], e["other"], g(e["C_HERMES_measured"]), g(e["C_other"]),
            g(e["HERMES_over_other_measured"], "%.3g"), g(e["HERMES_over_other_arith_UNRELIABLE"], "%.3g"),
            e["C_HERMES_how"] or "", e["C_other_how"] or "", e["flag"]))
    L += ["", "## Effect of the net pricing on each HERMES row (same N as HERM)", "",
          "| case | N | eps scheme | eps rel l2 | net calls | f/call measured | f/call arith (UNRELIABLE) | C HERMES "
          "measured | C HERMES arith | C HERM | HERMES/HERM measured | HERMES/HERM arith | change |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in eff:
        L.append("| %s | %d | %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            e["case"], e["N"], g(e["eps_scheme"], "%.3g"), g(e["eps_rel_l2"], "%.3g"), e["net_calls"],
            g(e["nn_per_call_measured"], "%.3f"), g(e["nn_per_call_arith_UNRELIABLE"], "%.3f"),
            g(e["C_HERMES_measured"]), g(e["C_HERMES_arith_UNRELIABLE"]), g(e["C_HERM_same_N"]),
            g(e["HERMES_over_HERM_measured"], "%.4f"), g(e["HERMES_over_HERM_arith_UNRELIABLE"], "%.4f"),
            g(e["change_in_ratio_arith_minus_measured"], "%+.4f")))
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    rc = WR.main(argv)
    a = [x for x in (argv or sys.argv[1:])]
    if rc or not a or a[0] != "report":
        return rc
    out = a[a.index("--out") + 1]
    R = os.path.join(out, "report")
    eqp, eff = paired(), effect()
    WR.wcsv(os.path.join(R, "equal_error_v5.csv"), eqp)
    WR.wcsv(os.path.join(R, "hermes_pricing_effect.csv"), eff)
    write_md(os.path.join(R, "summary_v5.md"), eqp, eff)
    print("[wp_report5] %d paired equal-error cells (%d with a measured ratio), %d HERMES rows -> %s" % (
        len(eqp), sum(1 for e in eqp if e["HERMES_over_other_measured"] is not None), len(eff), R))
    print("[wp_report4] leftover-solve repairs: %d %s" % (len(wp_report4.REPAIRS), wp_report4.REPAIRS[:20]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
