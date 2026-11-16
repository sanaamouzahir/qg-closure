"""wp_report6.py -- cost at equal error on the PARETO LOWER ENVELOPE (coordinator correction 16 Nov).

wp_report's interp() interpolated log-log along the run ladder sorted by N.  HERM / HERMES cost is NOT monotone in N
(KH HERM: 32,126 f at N 80 / 1.13e-8, 14,955 f at N 320 / 2.45e-10), so the ladder interpolation priced HERM at 1e-8
at ~31,500 f while a run meeting 1e-8 costs 14,955 f.  Here, per arm, per norm, per pricing:
  front   = the completed runs (finite error > 0, finite cost > 0) not dominated in (error, cost): no other run with
            error <= and cost <= (one strictly);  sorted by error, the front's cost strictly decreases with error;
  C(eps)  = the lower envelope: p = the front point with the largest error <= eps (= the cheapest run meeting eps);
            if the next front point q (error > eps, cheaper) exists, log-log interpolation between p and q (consecutive
            front points only; never across dominated runs);
  'not reached': no run with error <= eps (finest above the target), or every completed run already below eps
            (the coarsest run is below the target: the cost would be extrapolated) -- the same two rules as before.
  '*' flag: a point used (p or q) is an old row (priced on the pre-recost straight-line table).
Reads report/runs_all.csv (wp_report5b output; costs C_measured_nn headline, C_arith_nn UNRELIABLE) and the eps grid of
report/equal_error_v5.csv.  Writes report/equal_error_envelope.csv, report/pareto_fronts.csv,
report/summary_envelope.md.  Usage: wp_report6.py --out RUN"""
import argparse
import csv
import math
import os
import sys

NORMS = (("eps_scheme", "scheme norm"), ("eps_rel_l2", "relative l2"))
PRICINGS = (("C_measured_nn", "measured"), ("C_arith_nn", "arith_UNRELIABLE"))
ORDER = ("HERM", "ARK3 warm", "ARK3 cold", "ARK4 warm", "ARK4 cold", "RK3 cold", "RK4 cold")
OLD_LABEL = "priced on the pre-recost straight-line table"


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def front(runs, ek, ck):
    pts = []
    for r in runs:
        e, c = fnum(r.get(ek)), fnum(r.get(ck))
        if str(r.get("completed")) == "True" and e and e > 0 and c and c > 0:
            pts.append(dict(e=e, c=c, N=int(float(r["N"])), old=str(r.get("old")) == "True"))
    pts.sort(key=lambda p: (p["e"], p["c"]))
    fr, best = [], float("inf")
    for p in pts:                      # by increasing error: keep a point only if cheaper than every lower-error point
        if p["c"] < best:
            fr.append(p)
            best = p["c"]
    return pts, fr


def envelope(pts, fr, eps):
    """(cost, how, set_by, old_used)"""
    if not pts:
        return None, "no completed priced run", "", False
    if min(p["e"] for p in pts) > eps:
        return None, "not reached (the finest completed run is above the target)", "", False
    if max(p["e"] for p in pts) <= eps:
        return None, "not reached (every completed run is already below the target)", "", False
    i = max(j for j, p in enumerate(fr) if p["e"] <= eps)
    p = fr[i]
    q = fr[i + 1] if i + 1 < len(fr) else None
    if p["e"] == eps or q is None:
        return p["c"], "envelope run N %d" % p["N"], "N %d" % p["N"], p["old"]
    f = math.log(eps / p["e"]) / math.log(q["e"] / p["e"])
    c = math.exp(math.log(p["c"]) + f * math.log(q["c"] / p["c"]))
    return c, "Pareto interp N %d..N %d" % (p["N"], q["N"]), "N %d..N %d" % (p["N"], q["N"]), p["old"] or q["old"]


def g(x, f="%.4g"):
    return (f % x) if isinstance(x, float) else ("-" if x is None else str(x))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    R = os.path.join(a.out, "report")
    rows = list(csv.DictReader(open(os.path.join(R, "runs_all.csv"), newline="")))
    grid = {}
    for e in csv.DictReader(open(os.path.join(R, "equal_error_v5.csv"), newline="")):
        grid.setdefault(e["case"], set()).add(float(e["eps_target"]))
    out, fronts = [], []
    for case in sorted(grid):
        arms = {}
        for r in rows:
            if r["case"] == case:
                arms.setdefault(r["arm"], []).append(r)
        for ek, enm in NORMS:
            env = {}
            for arm, runs in arms.items():
                for ck, pn in PRICINGS:
                    pts, fr = front(runs, ek, ck)
                    env[(arm, pn)] = (pts, fr)
                    for p in fr:
                        fronts.append(dict(case=case, norm=enm, pricing=pn, arm=arm, N=p["N"], eps=p["e"], cost=p["c"],
                                           old=p["old"]))
            for eps in sorted(grid[case], reverse=True):
                H = {pn: envelope(*env[("HERMES", pn)], eps) for _, pn in PRICINGS}
                for arm in [x for x in ORDER if x in arms] + sorted(x for x in arms if x not in ORDER + ("HERMES",)):
                    X = {pn: envelope(*env[(arm, pn)], eps) for _, pn in PRICINGS}
                    hm, xm = H["measured"], X["measured"]
                    ha, xa = H["arith_UNRELIABLE"], X["arith_UNRELIABLE"]
                    out.append(dict(
                        case=case, norm=enm, eps_target=eps, other=arm,
                        C_HERMES_measured=hm[0], HERMES_set_by=hm[2], C_HERMES_how=hm[1],
                        C_other=xm[0], other_set_by=xm[2], C_other_how=xm[1],
                        HERMES_over_other_measured=(hm[0] / xm[0]) if (hm[0] and xm[0]) else None,
                        HERMES_over_other_arith_UNRELIABLE=(ha[0] / xa[0]) if (ha[0] and xa[0]) else None,
                        flag=(OLD_LABEL if xm[3] else ""), rule="Pareto lower envelope (wp_report6)"))
    cols = list(out[0].keys())
    with open(os.path.join(R, "equal_error_envelope.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(R, "pareto_fronts.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fronts[0].keys()))
        w.writeheader()
        w.writerows(fronts)
    L = ["# Cost at equal error -- Pareto lower envelope (supersedes the ladder interpolation)", "",
         "Per arm: the cheapest run meeting eps, log-log interpolated only between consecutive Pareto-front points "
         "(never across dominated runs). Cell = HERMES / other, measured net price (headline); in brackets the "
         "arithmetic price (UNRELIABLE: axpy slope fitted on launch-floor timings). '*' = the other arm's envelope uses an "
         "old row (%s). 'NR' = not reached; 'H NR' = HERMES not reached. Below each table: the run(s) setting each "
         "envelope (HERMES ; other)." % OLD_LABEL, ""]
    for case in sorted(grid):
        for _, enm in NORMS:
            sel = [o for o in out if o["case"] == case and o["norm"] == enm]
            arms = []
            for o in sel:
                if o["other"] not in arms:
                    arms.append(o["other"])
            L += ["## %s, %s" % (case, enm), "", "| eps | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
            S = ["", "| eps (set by) | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
            for eps in sorted({o["eps_target"] for o in sel}, reverse=True):
                cells, sb = [], []
                keep = False
                for arm in arms:
                    o = [x for x in sel if x["eps_target"] == eps and x["other"] == arm][0]
                    if o["HERMES_over_other_measured"] is not None:
                        keep = True
                        cells.append("%.2f (%.2f)%s" % (o["HERMES_over_other_measured"],
                                                        o["HERMES_over_other_arith_UNRELIABLE"] or float("nan"),
                                                        "*" if o["flag"] else ""))
                    elif o["C_HERMES_measured"] is None:
                        cells.append("H NR")
                    else:
                        keep = True
                        cells.append("NR")
                    sb.append("%s ; %s" % (o["HERMES_set_by"] or "-", o["other_set_by"] or "-"))
                if keep:
                    L.append("| %.0e | " % eps + " | ".join(cells) + " |")
                    S.append("| %.0e | " % eps + " | ".join(sb) + " |")
            L += S + [""]
    with open(os.path.join(R, "summary_envelope.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("[wp_report6] %d envelope cells (%d with a measured ratio), %d front points -> %s" % (
        len(out), sum(1 for o in out if o["HERMES_over_other_measured"] is not None), len(fronts), R))
    return 0


if __name__ == "__main__":
    sys.exit(main())
