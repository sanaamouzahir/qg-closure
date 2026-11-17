"""p2d.envelope -- P10 cost at equal error, Sanaa's ruling of 17 Nov (binding; supersedes spec P10's bracket rule).

Per arm (case x variant x norm), over the arm's COMPLETED runs with finite error > 0 and finite cost > 0:
  front    the runs not dominated in (error, cost) (no other run with error <= and cost <=, one strictly); sorted by
           error the front's cost strictly decreases (= wp_report6.front, the production rule of 16 Nov)
  C(eps*)  = the minimum cost over the runs with eps_T <= eps* = the front point p with the largest error <= eps*;
           if the next front point q (error > eps*) exists, log-log interpolation between p and q (consecutive front
           points only) -> rule 'pareto_interp'; else C = cost(p) -> rule 'pareto_point'
  no run with eps_T <= eps*  -> C = NA, rule 'extrap_none' (never extrapolated)
  all_runs_below_target      recorded (True when even the coarsest run is below eps*: C is then the cheapest run's cost,
                             the ruling's minimum; wp_report6 called this case 'not reached' -- open question in README)
Secondary, labelled superseded: the spec's bracket rule (log-log between the two consecutive-by-N runs whose eps_T
bracket eps*, = wp_report.interp), C_bracket_superseded / rule_bracket_superseded."""
import math


def _fin(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def points(runs, ek, ck):
    pts = []
    for r in runs:
        e, c = _fin(r.get(ek)), _fin(r.get(ck))
        if bool(r.get("completed")) and e is not None and e > 0 and c is not None and c > 0:
            pts.append(dict(e=e, c=c, N=int(r["N"])))
    return pts


def front(pts):
    s = sorted(pts, key=lambda p: (p["e"], p["c"]))
    fr, best = [], float("inf")
    for p in s:
        if p["c"] < best:
            fr.append(p)
            best = p["c"]
    return fr


def envelope(pts, eps):
    """(C or None, rule, p, q, all_below)"""
    if not pts:
        return None, "extrap_none", None, None, False
    all_below = max(p["e"] for p in pts) <= eps
    fr = front(pts)
    ok = [j for j, p in enumerate(fr) if p["e"] <= eps]
    if not ok:
        return None, "extrap_none", None, None, all_below
    i = max(ok)
    p = fr[i]
    q = fr[i + 1] if i + 1 < len(fr) else None
    if q is None or p["e"] == eps:
        return p["c"], "pareto_point", p, None, all_below
    f = math.log(eps / p["e"]) / math.log(q["e"] / p["e"])
    c = math.exp(math.log(p["c"]) + f * math.log(q["c"] / p["c"]))
    return c, "pareto_interp", p, q, all_below


def bracket(runs, eps, ek, ck):
    """the superseded spec rule (= wp_report.interp): ladder sorted by N, log-log between the first consecutive pair
    with eps_i > eps >= eps_(i+1); never extrapolated"""
    pts = sorted([r for r in runs if bool(r.get("completed")) and (_fin(r.get(ek)) or 0) > 0
                  and (_fin(r.get(ck)) or 0) > 0], key=lambda r: int(r["N"]))
    if not pts:
        return None, "superseded:no_run"
    if _fin(pts[0][ek]) <= eps:
        return None, "superseded:extrap_none"
    for x, y in zip(pts, pts[1:]):
        ex, ey = _fin(x[ek]), _fin(y[ek])
        if ex > eps >= ey:
            f = math.log(eps / ex) / math.log(ey / ex)
            return (math.exp(math.log(_fin(x[ck])) + f * math.log(_fin(y[ck]) / _fin(x[ck]))),
                    "superseded:bracket_N%d_N%d" % (int(x["N"]), int(y["N"])))
    return None, "superseded:extrap_none"


def equal_error_rows(runs, targets, norms, campaign, source, cost_key="C_total"):
    """runs: dicts with case, family, variant, net_ckpt, N, completed, eps keys, cost_key.  norms: [(eps column, norm
    label)].  One row per (case, variant, norm, eps*)."""
    arms = {}
    for r in runs:
        arms.setdefault((r["case"], r.get("family", ""), r["variant"]), []).append(r)
    out = []
    for (case, fam, var), lad in sorted(arms.items()):
        nets = sorted(set(str(r.get("net_ckpt") or "") for r in lad))
        for ek, nlab in norms:
            pts = points(lad, ek, cost_key)
            for eps in targets:
                c, rule, p, q, below = envelope(pts, float(eps))
                cb, rb = bracket(lad, float(eps), ek, cost_key)
                out.append(dict(campaign=campaign, case=case, family=fam, variant=var, net_ckpt=";".join(n for n in nets if n),
                                norm=nlab, eps_target=float(eps), C=c, rule=rule,
                                N_point=(p["N"] if p else None), N_next=(q["N"] if q else None),
                                eps_point=(p["e"] if p else None), eps_next=(q["e"] if q else None),
                                all_runs_below_target=bool(below), C_bracket_superseded=cb,
                                rule_bracket_superseded=rb, n_runs=len(pts), source=source))
    return out
