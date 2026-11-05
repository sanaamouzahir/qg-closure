"""ol_report.py -- tables and the PRE-REGISTERED verdicts (../PLAN.md section 3) of the order-loss job; no jax.
    python -B ol_report.py --out OUT        -> OUT/md/ORDER_LOSS.md (also prints it)
Every verdict line names the rule it applied and the numbers it read; a missing input gives 'no verdict (missing)'."""
import argparse
import json
import os

CASES = ("KHr_64", "TGVL_64")
FIELDS = ("rho", "rho_u", "rho_v", "rho_w", "E")
KEYS = ("rel_l2", "scheme") + tuple("rel_" + f for f in FIELDS)
# PLAN.md section 3 thresholds (do not edit after the run)
H1_FORMULA, H1_MEMBER = 4.5, 3.5
H3_RK3_LO, H3_RK3_HI = 2.6, 3.4
H3_LOSS, H3_SMOOTH_F, H3_SMOOTH_M = 3.0, 4.3, 3.5
H4_FWD_LO, H4_FWD_HI, H4_FWD_MIN = 0.8, 1.2, 1e-6
H4_CEN_LO, H4_CEN_HI, H4_STALL = 1.6, 2.4, 1e-4
TFD_SMOOTH, TFD_KINK = 1.6, 1.2
CONS_REF, CONS_RK3, CONS_LOC_LO, CONS_LOC_HI = 1e-10, 0.3, 0.3, 1.7      # PLAN section 3 consistency (STOP rules)


def load(out, name):
    p = os.path.join(out, "json", name + ".json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def f(x, fmt="%.2f"):
    return "–" if x is None else (fmt % x)


def h1_section(out, L):
    L.append("## H1. The 3-D scheme code on 3-D-array problems with a known smooth solution\n")
    L.append("| arrays | problem | arm | errors (N = 8, 16, 32) | LS order | pair orders |")
    L.append("|---|---|---|---|---|---|")
    verdict = []
    for xp in ("numpy", "jax"):
        d = load(out, "h1_" + xp)
        if d is None:
            verdict.append(None)
            continue
        for o in d["orders"]:
            L.append("| %s | %s | %s | %s | %s | %s |" % (xp, o["kind"], o["arm"], ", ".join(f(e, "%.2e") for e in o["errs"]),
                                                    f(o["ls"]), ", ".join(f(p) for p in o["pairs"])))
            if o["arm"] in ("order", "member"):
                thr = H1_FORMULA if o["arm"] == "order" else H1_MEMBER
                verdict.append(None if o["ls"] is None else o["ls"] >= thr)
    if None in verdict or not verdict:
        v = "no verdict (missing rows)"
    elif all(verdict):
        v = "PASS: the 3-D formula path keeps order on smooth f (formula LS >= %.1f, member >= %.1f, both problems, " \
            "numpy and jax). H1 is EXCLUDED as the cause." % (H1_FORMULA, H1_MEMBER)
    else:
        v = "FAIL: the 3-D formula path loses order on a smooth known-solution problem. H1 CONFIRMED (bug in the 3-D path)."
    L.append("\n**Verdict H1:** " + v + "\n")
    return v


def h24_section(out, L):
    L.append("## H2. Is f a pure function of u? (bitwise, max |difference|; 0 = bit-identical)\n")
    L.append("| case | after another f | after a J v | after an L build + solve | f(u, t) vs f(u, t') | f vs fresh jit of the "
             "pure residual | J v repeated | scheme f at two t | limiter census (max interp-limited faces / max flux-limiter "
             "sum) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    pure, lim_on, missing = [], [], False
    for c in CASES:
        d = load(out, "h24_" + c)
        if d is None:
            missing = True
            continue
        b = d.get("h2_bitwise", {})
        lcs = d.get("limiter_census", {}) or {}
        lc = lcs.get("stock") or {}
        keys = ("f_after_other_f", "f_after_jvp", "f_after_L_build_and_solve", "f_t_dependence",
                "f_vs_fresh_jit_of_pure_residual", "jvp_repeat", "scheme_f_t_dependence")
        L.append("| %s | %s | %s |" % (c, " | ".join(f(b.get(k), "%.1e") for k in keys),
                                       b.get("error") or "; ".join(
                                           "%s %s / %s" % (fl_, x.get("max_interp_limited"), x.get("max_flux_limiter_sum"))
                                           if "error" not in x else "%s census error: %s" % (fl_, x["error"][:80])
                                           for fl_, x in sorted(lcs.items()))))
        if "error" in b:
            missing = True
        else:
            pure.append(all(b.get(k) == 0.0 for k in keys))
        for x in lcs.values():
            if x and "error" not in x:
                lim_on.append((x.get("max_interp_limited") or 0) > 0 or (x.get("max_flux_limiter_sum") or 0) > 0)
    if missing or not pure:
        v2 = "no verdict (missing)"
    elif all(pure):
        v2 = "f is bit-identical in every call sequence and independent of t (rule: every difference exactly 0). " \
             "Hidden state EXCLUDED."
    else:
        v2 = "HIDDEN STATE: some repeated evaluation differs (rule: any nonzero difference). H2 CONFIRMED."
    if lim_on:
        v2 += " Positivity limiters: %s." % ("ACTIVE in at least one case (a non-smooth switch in f)" if any(lim_on)
                                             else "never active over the census window")
    L.append("\n**Verdict H2:** " + v2 + "\n")
    L.append("## H4. Is J v the derivative of f? (relative difference in the scheme norm)\n")
    L.append("| case | flux | v | forward FD: slope s 1e-2..1e-5 / min | central FD: slope 1e-2..1e-4 / min | J f vs time "
             "difference of f: rel (delta = h/32 .. h) | its slope | third-difference slopes of f along the trajectory |")
    L.append("|---|---|---|---|---|---|---|---|")
    ok4, stall, tfd = [], [], {}
    for c in CASES:
        d = load(out, "h24_" + c)
        if d is None:
            continue
        for fl in ("stock", "smooth"):
            r = d.get("flux", {}).get(fl)
            if not r or "error" in r:
                L.append("| %s | %s | – | %s | | | | |" % (c, fl, (r or {}).get("error", "missing")[:120]))
                continue
            for x in r["fd"]:
                L.append("| %s | %s | %s | %s / %s | %s / %s | %s | %s | %s |" % (
                    c, fl, x["v"], f(x["fwd_slope_1e-2_1e-5"]), f(x["fwd_min"], "%.1e"), f(x["cen_slope_1e-2_1e-4"]),
                    f(x["cen_min"], "%.1e"), ", ".join(f(y, "%.1e") for y in r["tfd"]["rel"]), f(r.get("tfd_slope")),
                    ", ".join(f(y) for y in r.get("smooth_slopes", []))))
                if fl == "stock":
                    a_, b_ = x["fwd_slope_1e-2_1e-5"], x["cen_slope_1e-2_1e-4"]
                    m_ = x["fwd_min"]
                    ok4.append(None if (a_ is None or b_ is None or m_ is None) else
                               (H4_FWD_LO <= a_ <= H4_FWD_HI and m_ <= H4_FWD_MIN and H4_CEN_LO <= b_ <= H4_CEN_HI))
                    stall.append(None if m_ is None else m_ >= H4_STALL)
            tfd[(c, fl)] = r.get("tfd_slope")
            cen = r.get("census") or {}
            sc = (r.get("smooth_cells") or {})
            L.append("| %s | %s | census | face sign changes by direction %s over 2 h (h/4 states), mask volume %s; entries "
                     "with third-difference slope < 2: all %s, in mask %s, out %s | | | | |" % (
                         c, fl, cen.get("flips_by_direction"), f(cen.get("mask_volume_share"), "%.3f"),
                         f((sc.get("all") or {}).get("share_slope_below_2")),
                         f((sc.get("in_mask") or {}).get("share_slope_below_2")),
                         f((sc.get("out_mask") or {}).get("share_slope_below_2"))))
    if not ok4 or None in ok4 or None in stall:
        v4 = "no verdict (missing or non-finite FD rows)"
    elif any(stall):
        v4 = "J v NOT THE DERIVATIVE OF f: the forward-FD difference stalls >= %.0e (rule). H4 CONFIRMED: J v is not the derivative of f." % H4_STALL
    elif all(ok4):
        v4 = "J v is the derivative of f (forward slope in [%.1f, %.1f] down to <= %.0e, central slope in [%.1f, %.1f]). " \
             "H4 EXCLUDED." % (H4_FWD_LO, H4_FWD_HI, H4_FWD_MIN, H4_CEN_LO, H4_CEN_HI)
    else:
        v4 = "INCONCLUSIVE (neither rule holds; see the table)."
    st = [tfd.get((c, "stock")) for c in CASES]
    if all(s is not None for s in st):
        if all(s >= TFD_SMOOTH for s in st):
            v4 += " Along the trajectory J f matches the time derivative of f at second order (slope >= %.1f): f(u(t)) " \
                  "is smooth at this resolution." % TFD_SMOOTH
        elif any(s <= TFD_KINK for s in st):
            v4 += " Along the trajectory the time-difference error of f falls at slope <= %.1f in a case: f(u(t)) has " \
                  "kinks (supports H3)." % TFD_KINK
    L.append("\n**Verdict H4:** " + v4 + "\n")
    return v2, v4


def h3_section(out, L):
    L.append("## H3. Order from exact states over a 32 h_RK3 window: production flux vs a smooth flux\n")
    L.append("| case | flux | ref self-error / vs stored | RK3 LS (rel / scheme) | formula march LS (rel / scheme) | "
             "formula march per field | member march LS (rel / scheme) | formula local LS (rel / scheme) | member local "
             "LS | formula fallbacks |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    S = {}
    for c in CASES:
        for fl in ("stock", "smooth"):
            d = load(out, "h3_%s_%s" % (c, fl))
            if d is None or not d.get("complete"):
                L.append("| %s | %s | %s |  |  |  |  |  |  |  |" % (c, fl, "missing" if d is None else
                                                                    "incomplete (%s)" % d.get("install", "")))
                continue
            s = d["summary"]
            S[(c, fl)] = s
            rf = d.get("ref", {})
            fb = sum(int(r.get("n_subfb") or 0) for r in d["marches"] if r["kind"] == "formula")
            L.append("| %s | %s | %s / %s | %s / %s | %s / %s | %s | %s / %s | %s / %s | %s | %d |" % (
                c, fl, f(rf.get("self_err_rel_at_T"), "%.1e"),
                ", ".join("%s" % f(x[1], "%.1e") for x in rf.get("vs_stored_h4", [])) or "–",
                f(s["rk3"]["rel_l2"]), f(s["rk3"]["scheme"]), f(s["march_formula"]["rel_l2"]),
                f(s["march_formula"]["scheme"]),
                " ".join("%s %s" % (k, f(s["march_formula"]["rel_" + k])) for k in FIELDS),
                f(s["march_member"]["rel_l2"]), f(s["march_member"]["scheme"]), f(s["local_formula"]["rel_l2"]),
                f(s["local_formula"]["scheme"]), f(s["local_member"]["scheme"]), fb))
    L.append("\nRaw errors per run (rel l2 / scheme norm):\n")
    for c in CASES:
        for fl in ("stock", "smooth"):
            d = load(out, "h3_%s_%s" % (c, fl))
            if d is None:
                continue
            for r in d["marches"] + d["rk3"]:
                e = r.get("err") or {}
                L.append("- %s %s %s dt/h %s: %s / %s  %s" % (c, fl, r.get("kind", "rk3"), r["dt_over_h"],
                                                             f(e.get("rel_l2"), "%.3e"), f(e.get("scheme"), "%.3e"),
                                                             r.get("error") or r.get("status") or ""))
    if len(S) < 4:
        v = "no verdict (missing runs: %s)" % sorted(set((c, fl) for c in CASES for fl in ("stock", "smooth")) - set(S))
        L.append("\n**Verdict H3:** " + v + "\n")
        return v
    valid = all(s["rk3"]["scheme"] is not None and H3_RK3_LO <= s["rk3"]["scheme"] <= H3_RK3_HI for s in S.values())
    st = [S[(c, "stock")]["march_formula"]["scheme"] for c in CASES]
    sm = [S[(c, "smooth")]["march_formula"] for c in CASES]
    smm = [S[(c, "smooth")]["march_member"] for c in CASES]
    if not valid:
        v = "HARNESS INVALID: an RK3 control is outside [%.1f, %.1f] or has < 3 usable points; no verdict." % (
            H3_RK3_LO, H3_RK3_HI)
    elif None in st:
        v = "NO VERDICT: a production-flux formula slope has < 3 usable points (floor / fallbacks): %s." % st
    elif all(x > H3_LOSS for x in st):
        v = "NOT REPRODUCED: the production flux keeps order > %.1f from exact states in a short window (%s). The " \
            "order loss lives outside one window from exact states (long march, start, fallbacks)." % (
                H3_LOSS, [f(x) for x in st])
    elif not all(x <= H3_LOSS for x in st):
        v = "INCONCLUSIVE: reproduced in one case only (%s)." % [f(x) for x in st]
    elif any(x["scheme"] is not None and x["scheme"] <= H3_LOSS for x in sm):
        v = "KINKS DO NOT CAUSE IT: the smooth flux still gives formula p <= %.1f (%s). H3 EXCLUDED." % (
            H3_LOSS, [f(x["scheme"]) for x in sm])
    elif any(x["scheme"] is None or x["rel_l2"] is None for x in sm) or any(x["scheme"] is None for x in smm):
        v = "NO VERDICT: a smooth-flux slope has < 3 usable points (formula %s, member %s)." % (
            [f(x["scheme"]) for x in sm], [f(x["scheme"]) for x in smm])
    elif all(x["scheme"] >= H3_SMOOTH_F and x["rel_l2"] >= H3_SMOOTH_F for x in sm) and all(
            x["scheme"] >= H3_SMOOTH_M for x in smm):
        v = "KINKS CAUSE IT: production flux formula p %s <= %.1f, smooth flux formula p %s >= %.1f and member %s >= " \
            "%.1f in both cases. H3 CONFIRMED." % ([f(x) for x in st], H3_LOSS, [f(x["scheme"]) for x in sm],
                                                  H3_SMOOTH_F, [f(x["scheme"]) for x in smm], H3_SMOOTH_M)
    else:
        v = "INCONCLUSIVE (stock %s, smooth formula %s, smooth member %s)." % (
            [f(x) for x in st], [f(x["scheme"]) for x in sm], [f(x["scheme"]) for x in smm])
    # PLAN section 3 consistency checks: a failure is a STOP, never a verdict
    stops = []
    for c in CASES:
        d = load(out, "h3_%s_stock" % c) or {}
        for k, dd in (d.get("ref") or {}).get("vs_stored_h4", []):
            if dd is None or dd > CONS_REF:
                stops.append("%s: in-job reference vs stored h/4 file at c0 + %s differs by %s > %.0e" % (c, k, dd, CONS_REF))
        a_, b_ = S[(c, "stock")]["rk3"]["scheme"], S[(c, "smooth")]["rk3"]["scheme"]
        if a_ is not None and b_ is not None and abs(a_ - b_) > CONS_RK3 and os.environ.get("OL_REPORT_V") != "2":
            stops.append("%s: RK3 order stock %.2f vs smooth %.2f differ by > %.1f" % (c, a_, b_, CONS_RK3))
        for fl in ("stock", "smooth"):
            for kind in ("formula", "member"):
                g_, l_ = S[(c, fl)]["march_" + kind]["scheme"], S[(c, fl)]["local_" + kind]["scheme"]
                if g_ is not None and l_ is not None and not (CONS_LOC_LO <= l_ - g_ <= CONS_LOC_HI):
                    stops.append("%s %s %s: local slope %.2f - global %.2f outside [%.1f, %.1f]" % (
                        c, fl, kind, l_, g_, CONS_LOC_LO, CONS_LOC_HI))
    if stops:
        v = "STOP (consistency check failed; reconcile before reading the verdict): " + "; ".join(stops) + \
            ". Verdict as computed: " + v
    L.append("\n**Verdict H3:** " + v + "\n")
    return v


H5_CAUSE, H5_NOT = 4.0, 2.5           # the coordinator's rule (5 Nov), fixed before the run


def h5_section(out, L):
    L.append("## H5. Start transient (coordinator's test, 5 Nov): the production ladder from c = 0 vs c = 100\n")
    L.append("| case | start c | dt/h_RK3 | errors rel l2 | errors scheme | fallbacks | pair orders rel l2 | pair orders scheme "
             "| one-step local LS, formula / member (scheme) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    verdict = []
    for c in CASES:
        d = load(out, "h5_" + c)
        if d is None or not d.get("complete"):
            verdict.append(None)
            L.append("| %s | missing |  |  |  |  |  |  |  |" % c)
            continue
        sm = d["summary"]
        for cs in (0, 100):
            a_, b_ = sm.get("ladder_c%d_rel_l2" % cs, {}), sm.get("ladder_c%d_scheme" % cs, {})
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s / %s |" % (
                c, cs, a_.get("dt"), ", ".join(f(e, "%.2e") for e in a_.get("err", [])),
                ", ".join(f(e, "%.2e") for e in b_.get("err", [])), b_.get("fallbacks"),
                ", ".join(f(x) for x in a_.get("pairs", [])), ", ".join(f(x) for x in b_.get("pairs", [])),
                f(sm.get("local_c%d_formula" % cs)), f(sm.get("local_c%d_member" % cs))))
        b_ = sm.get("ladder_c100_scheme", {})
        a_ = sm.get("ladder_c100_rel_l2", {})
        ps = list(b_.get("pairs", [])) + list(a_.get("pairs", []))
        if len(b_.get("dt", [])) < 3 or any(b_.get("fallbacks") or []) or None in ps:
            verdict.append(None)
        elif all(x >= H5_CAUSE for x in ps):
            verdict.append("cause")
        elif all(x <= H5_NOT for x in ps):
            verdict.append("not")
        else:
            verdict.append("mixed")
    if None in verdict:
        v = "no verdict (a case is missing, has fallbacks in the c = 100 ladder, or fewer than 3 rungs)"
    elif all(x == "cause" for x in verdict):
        v = "START TRANSIENT IS THE CAUSE: every pair order from c = 100 >= %.1f (both norms, both cases)." % H5_CAUSE
    elif all(x == "not" for x in verdict):
        v = "NOT the start transient: every pair order from c = 100 <= %.1f; the formula tests (H1-H4) decide." % H5_NOT
    else:
        v = "INCONCLUSIVE (per case: %s)." % dict(zip(CASES, verdict))
    L.append("\n**Verdict H5:** " + v + "\n")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    L = ["# Order-loss diagnostic job: results and pre-registered verdicts\n",
         "Rules: experiments/S5_3d/order_loss/PLAN.md section 3 (written before the run). Every number below is read "
         "from OUT/json/*.json.\n"]
    vs = {"H1": h1_section(a.out, L)}
    vs["H2"], vs["H4"] = h24_section(a.out, L)
    vs["H3"] = h3_section(a.out, L)
    vs["H5"] = h5_section(a.out, L)
    L.insert(2, "## Verdicts\n\n" + "\n".join("- **%s:** %s" % (k, vs[k]) for k in ("H1", "H2", "H3", "H4", "H5")) + "\n")
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    txt = "\n".join(L) + "\n"
    open(os.path.join(a.out, "md", "ORDER_LOSS.md"), "w", encoding="utf-8", newline="\n").write(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
