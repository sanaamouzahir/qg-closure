"""ol3_report.py -- OUT/md/CAUSES.md for job 3 (PLAN.md section 6: the verdict rules, fixed before the run).
Pure python (no jax).  python ol3_report.py --out OUT"""
import argparse
import glob
import json
import math
import os

ARMS = ("stock", "lflive", "lfsoft", "nolim", "fix")
CASES = ("KHr_64", "TGVL_64", "H1_64", "Q1a_64", "HOT_64")
LIM_CASES = ("H1_64", "Q1a_64", "HOT_64")


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def march_json(out, arm, case):
    fl = "stock" if arm == "stock" else "smooth"
    return load(os.path.join(out, arm, "json", "h3_%s_%s.json" % (case, fl)))


def slope(d, key, norm="scheme"):
    if not d or not d.get("summary"):
        return None
    return (d["summary"].get(key) or {}).get(norm)


def pairs(d, kind):
    if not d:
        return [], []
    rows = sorted([r for r in d.get("marches", []) if r.get("kind") == kind and r.get("err")],
                  key=lambda r: r["dt_over_h"])
    xs = [r["dt_over_h"] for r in rows]
    ys = [r["err"].get("scheme") for r in rows]
    ps = []
    for i in range(len(xs) - 1):
        a, b = ys[i], ys[i + 1]
        ps.append(math.log(b / a) / math.log(xs[i + 1] / xs[i]) if a and b and a > 0 and b > 0 else None)
    return list(zip(xs, ys)), ps


def rk3_pairs(d):
    if not d:
        return []
    rows = sorted([r for r in d.get("rk3", []) if r.get("err")], key=lambda r: r["dt_over_h"])
    return [(r["dt_over_h"], r["err"].get("scheme")) for r in rows]


def fmt(x, f="%.2f"):
    return "–" if x is None else (f % x)


def verdicts(out):
    V, stops = [], []
    M = {(a, c): march_json(out, a, c) for a in ARMS for c in CASES}
    A = {c: load(os.path.join(out, "aux", "json", "aux_%s.json" % c)) for c in CASES}
    # V1 abs/max wave speed (KH decides; TGV supports)
    lv, ls_ = slope(M[("lflive", "KHr_64")], "march_formula"), slope(M[("lfsoft", "KHr_64")], "march_formula")
    if lv is None or ls_ is None:
        v1 = "NO VERDICT (missing slope: lflive %s, lfsoft %s)" % (fmt(lv), fmt(ls_))
    elif ls_ < 3.5:
        v1 = "FIX FAILS: smooth local wave speed gives %.2f < 3.5 (lflive %.2f); reconcile" % (ls_, lv)
    elif lv <= 2.6 and ls_ >= 4.0:
        v1 = ("CONFIRMED: the abs / max in the local wave speed caps the order (live Rusanov %.2f) and the smooth wave "
              "speed restores it (%.2f); fix = smooth wave speed" % (lv, ls_))
    elif lv >= 4.0:
        v1 = ("EXCLUDED: abs / max wave speeds alone keep order (live Rusanov %.2f); the stock cap is HLLC-specific "
              "(star-state branch); smooth flux %.2f" % (lv, ls_))
    else:
        v1 = "INCONCLUSIVE (live %.2f, smooth %.2f)" % (lv, ls_)
    tg = slope(M[("lfsoft", "TGVL_64")], "march_formula")
    V.append(("Riemann / wave-speed switches (abs, max) in the convective flux", v1 +
              "; TGV smooth local wave speed: %s" % fmt(tg)))
    # V2 limiters, V3 fix, per heater / hot bump
    for c in LIM_CASES:
        cen = (A[c] or {}).get("census") or {}
        nl = cen.get("n_states_limited")
        s_rk, n_rk = slope(M[("stock", c)], "rk3"), slope(M[("nolim", c)], "rk3")
        s_fo, n_fo, x_fo = (slope(M[(a, c)], "march_formula") for a in ("stock", "nolim", "fix"))
        nolim_err = [r.get("error") for r in (M[("nolim", c)] or {}).get("marches", []) if r.get("error")]
        if s_rk is not None and c != "HOT_64" and not (0.6 <= s_rk <= 1.4):
            stops.append("%s: stock RK3 order %.2f in the short window does not reproduce the full-T order ~1 "
                         "(rule: 0.6-1.4); the limiter verdict is not read" % (c, s_rk))
        if nl is None:
            v = "NO VERDICT (census missing: %s)" % cen.get("error")
        elif nl == 0:
            v = "EXCLUDED: no limiter fires on %d states over %s h" % (cen.get("n_states"), cen.get("span_h"))
        elif nolim_err and n_rk is None:
            v = ("limiters fire (%d states) and f without them fails (%s): positivity needs them -> a smooth "
                 "positivity treatment is required" % (nl, nolim_err[0][:120]))
        elif n_rk is None or s_rk is None:
            v = "NO VERDICT (limiters fire on %d states; RK3 slopes stock %s, off %s)" % (nl, fmt(s_rk), fmt(n_rk))
        elif n_rk >= 2.5 and s_rk <= 1.5:
            v = ("CONFIRMED: limiters fire on %d states; RK3 order %.2f with them -> %.2f without" % (nl, s_rk, n_rk))
        elif n_rk <= 1.5:
            v = ("NOT THE SOLE CAUSE: limiters fire (%d states) but RK3 stays %.2f without them" % (nl, n_rk))
        else:
            v = "PARTIAL: limiters fire (%d states); RK3 %.2f -> %.2f without them" % (nl, s_rk, n_rk)
        fx = ("fix (limiters off + smooth wave speed): formula %s (stock %s, limiters off %s)%s" % (
            fmt(x_fo), fmt(s_fo), fmt(n_fo), " -> ORDER RESTORED (>= 4)" if (x_fo or 0) >= 4.0 else ""))
        V.append(("Positivity limiters, %s" % c, v + "; " + fx))
    # V4 source
    srows = [(c, r) for c in LIM_CASES for r in (((A[c] or {}).get("source") or {}).get("rows") or [])]
    if not srows:
        v4 = "NO VERDICT (no source rows)"
    else:
        mx = max(r["max_abs_diff"] for _, r in srows)
        v4 = ("EXCLUDED: the heater source at every stage time equals the frozen buffer bit for bit (max diff 0)"
              if mx == 0.0 else "CONFIRMED: the source changes within a step (max diff %.3g)" % mx)
    V.append(("Heater source frozen at t_n within a step", v4))
    # V5 dt
    drows = [(c, r) for c in CASES for r in (((A[c] or {}).get("dt_dependence") or {}).get("rows") or [])]
    clean = [(c, r) for c, r in drows if r["state"] != "most_limited"]
    if not drows:
        v5 = "NO VERDICT"
    else:
        mclean = max(max(r.get("x0.5", 0), r.get("x2", 0)) for _, r in clean) if clean else None
        mlim = [max(r.get("x0.5", 0), r.get("x2", 0)) for _, r in drows if r["state"] == "most_limited"]
        v5 = ("EXCLUDED as a Δt dependence: f does not depend on the closed-over dt on unlimited states (max %s); "
              "on the most-limited states it changes by %s (dt enters only through the flux limiter, frozen at the "
              "state's h_RK3 for every method)" % (fmt(mclean, "%.3g"), [float("%.3g" % x) for x in mlim])
              if mclean == 0.0 else "CONFIRMED: f depends on dt on unlimited states (max %s)" % fmt(mclean, "%.3g"))
    V.append(("dt- / CFL-dependent terms in f", v5))
    # V6 precision
    pr = [(c, (A[c] or {}).get("precision") or {}) for c in CASES]
    bad = [(c, p) for c, p in pr if p.get("f_low_precision_vars") or p.get("jv_low_precision_vars")
           or (p.get("out_dtype") and p["out_dtype"] != "float64")]
    have = [c for c, p in pr if "f_low_precision_vars" in p]
    V.append(("float32 anywhere in f / J v", "NO VERDICT" if not have else (
        "EXCLUDED: no f32 / f16 / bf16 variable in the jaxpr of f or J v, output float64 (%s)" % ", ".join(have)
        if not bad else "CONFIRMED: %s" % bad)))
    # V7 boundary
    br = [(c, ((A[c] or {}).get("boundary") or {}).get("max_rel")) for c in CASES]
    br = [(c, x) for c, x in br if x is not None]
    V.append(("Boundary / ghost-cell handling", "NO VERDICT" if not br else (
        "EXCLUDED: f commutes with periodic shifts to %.1e (max over cases)" % max(x for _, x in br)
        if max(x for _, x in br) <= 1e-12 else "CONFIRMED: shift equivariance broken (%s)" % br)))
    td = [((A[c] or {}).get("t_dependence") or {}).get("max_abs") for c in CASES]
    td = [x for x in td if x is not None]
    V.append(("Explicit t-dependence of f", "NO VERDICT" if not td else (
        "EXCLUDED (0 in every case)" if max(td) == 0.0 else "CONFIRMED (max %.3g)" % max(td))))
    return V, stops, M, A


def write(out):
    V, stops, M, A = verdicts(out)
    L = ["# Order-loss job 3: every remaining candidate cause (verdict rules: PLAN.md section 6)", ""]
    if stops:
        L += ["## STOPS (reconcile before reading the verdicts)", ""] + ["- " + s for s in stops] + [""]
    L += ["## Verdicts", ""] + ["- **%s:** %s" % v for v in V] + ["", "## Order tables (scheme norm; LS over usable points)", "",
          "| case | arm | install | RK3 LS | RK3 errors (Δt/h: e) | formula LS | formula pairs | member LS | fallbacks | errors |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CASES:
        for a in ARMS:
            d = M[(a, c)]
            if d is None:
                continue
            pts, ps = pairs(d, "formula")
            fb = [r.get("n_subfb") for r in d.get("marches", []) if r.get("kind") == "formula"]
            er = [r.get("error")[:80] for r in d.get("marches", []) if r.get("error")]
            inst = d.get("install") or {}
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                c, a, json.dumps({k: v for k, v in inst.items() if k != "arm"}, default=str)[:160],
                fmt(slope(d, "rk3")), ", ".join("%g: %.2e" % (x, y) for x, y in rk3_pairs(d) if y),
                fmt(slope(d, "march_formula")), ", ".join(fmt(p) for p in ps), fmt(slope(d, "march_member")),
                fb, "; ".join(er) or "–"))
    L += ["", "## Checks on the stock f", ""]
    for c in CASES:
        a = A[c]
        if not a:
            L.append("- %s: no aux record" % c)
            continue
        cen = a.get("census") or {}
        L.append("- %s: census %s states limited of %s (max interp %s, max flux-limiter sum %s, first at c %s); "
                 "source %s; dt %s; precision %s; boundary max rel %s; t %s" % (
                     c, cen.get("n_states_limited"), cen.get("n_states"), cen.get("max_interp_limited"),
                     cen.get("max_flux_limiter_sum"), cen.get("first_limited_c"),
                     [(r["at"], r["max_abs_diff"]) for r in (a.get("source") or {}).get("rows", [])] or
                     (a.get("source") or {}).get("note") or (a.get("source") or {}).get("error"),
                     (a.get("dt_dependence") or {}).get("rows") or (a.get("dt_dependence") or {}).get("error"),
                     {k: v for k, v in (a.get("precision") or {}).items() if k != "tb"},
                     (a.get("boundary") or {}).get("max_rel"), (a.get("t_dependence") or {}).get("max_abs")))
    os.makedirs(os.path.join(out, "md"), exist_ok=True)
    p = os.path.join(out, "md", "CAUSES.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    print(write(ap.parse_args().out))
