"""eq_common.py -- shared rules of the 22 Nov equal-error investigation (spec HERMES_autonomous_equal_error_spec_20261122.md).

Pure python + pandas/numpy, CPU only.  Nothing here runs a solver.

  front / envelope   the Pareto lower envelope of v2 rulings section 4: per method, per norm, the completed runs not
                     dominated in (error, cost); C(eps) = the front point with the largest error <= eps, log-log
                     interpolated towards the next (cheaper, coarser) front point; ABOVE the largest front error: the
                     cheapest run (v2 section 4); BELOW the smallest error: empty.  front() is wp_report6.front (copied,
                     same rule); envelope() differs from wp_report6.envelope only in the 'above the largest error' case,
                     where v2 section 4 says "take the cheapest run" (wp_report6 left it empty).
  TARGETS            v2 rulings section 4: 1e-9, 3e-9, 1e-8, 3e-8, 1e-7.
  SPLIT              v2 rulings R5 (FIT / SELECT / TEST); TEST cases are SEALED in every table that feeds a decision.
"""
import math

TARGETS = (1e-9, 3e-9, 1e-8, 3e-8, 1e-7)
NORMS = (("err_scheme", "scheme norm"), ("err_rl2", "relative l2"))

# case code -> (flow words, split)
CASES = {
    "TGVL_64": ("Taylor-Green, conduction kappa0 0.05", "FIT"),
    "TGVk0p1_64": ("Taylor-Green, conduction kappa0 0.1", "FIT"),
    "TGVk0p2_64": ("Taylor-Green, conduction kappa0 0.2", "SELECT"),
    "TGVk0p252_64": ("Taylor-Green, conduction kappa0 0.252", "FIT"),
    "TGVk0p317_64": ("Taylor-Green, conduction kappa0 0.317", "TEST"),
    "TGVk0p4_64": ("Taylor-Green, conduction kappa0 0.4", "TEST"),
    "TGVk0p8_64": ("Taylor-Green, conduction kappa0 0.8", "FIT"),
    "KHr_64": ("Kelvin-Helmholtz, conduction kappa0 0.003", "FIT"),
    "KHk0p0336_64": ("Kelvin-Helmholtz, conduction kappa0 0.0336", "FIT"),
    "KHk0p0101_64": ("Kelvin-Helmholtz, conduction kappa0 0.0101", "TEST"),
    "TGC_64": ("Taylor-Green, Part I case (conduction 1.242 T^3)", "none (Part I case)"),
}


def split_of(case):
    return CASES.get(case, (case, "unknown"))[1]


def words(case):
    return CASES.get(case, (case, "unknown"))[0]


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def front(pts):
    """pts: list of dict(e, c, N, ...) of COMPLETED runs.  Returns the Pareto front sorted by error (cost strictly
    decreasing with error).  Same rule as wp_report6.front."""
    pts = sorted([p for p in pts if p["e"] and p["e"] > 0 and p["c"] and p["c"] > 0], key=lambda p: (p["e"], p["c"]))
    fr, best = [], float("inf")
    for p in pts:
        if p["c"] < best:
            fr.append(p)
            best = p["c"]
    return fr


def envelope(fr, eps):
    """(cost, how, (p, q, w)) on front fr at target eps.  w = weight of q in the log-log interpolation (0 when p alone).
    v2 section 4: above the largest front error -> the cheapest run (the last front point); below the smallest -> None"""
    if not fr:
        return None, "no completed run", None
    if fr[0]["e"] > eps:
        return None, "not reached (finest run above the target)", None
    i = max(j for j, p in enumerate(fr) if p["e"] <= eps)
    p = fr[i]
    q = fr[i + 1] if i + 1 < len(fr) else None
    if q is None:
        return p["c"], "cheapest run N %d (target above the largest envelope error)" % p["N"], (p, None, 0.0)
    if p["e"] == eps:
        return p["c"], "envelope run N %d" % p["N"], (p, None, 0.0)
    w = math.log(eps / p["e"]) / math.log(q["e"] / p["e"])
    c = math.exp(math.log(p["c"]) + w * math.log(q["c"] / p["c"]))
    return c, "log-log N %d..N %d" % (p["N"], q["N"]), (p, q, w)


def geomean(xs):
    xs = [x for x in xs if x is not None and x > 0 and math.isfinite(x)]
    if not xs:
        return None
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def required_rho(q, cn_over_cp, s):
    """rho needed for one corrected pass to save s passes net of its price (spec T1b): rho <= q^(s + 1 + c_n/c_p)"""
    return q ** (s + 1.0 + cn_over_cp)


def passes_saved(rho, q, cn_over_cp):
    """passes saved by one corrected pass: ln rho / ln q - 1 - c_n/c_p (spec T1b); needs 0 < q < 1, rho > 0"""
    if not (rho and rho > 0 and q and 0 < q < 1):
        return None
    return math.log(rho) / math.log(q) - 1.0 - cn_over_cp
