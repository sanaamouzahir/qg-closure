"""E8 comparison tables from STORED entries (pure python, no jax: login-node safe).  Read-only.
    python e8_compare.py fair       -> report/E8_fair_control.md   (new / control tau_P 1e-3 / control tau_P 1e-6 / E7B50)
    python e8_compare.py strong90   -> report/E8_strong90.md       (strong heater 10/20/30x S0 + 90x S0/S2/S1)
    python e8_compare.py decide     -> report/E8_decide.md         (5 deciding cells, N vs O, with E4 grid-scale energy)
Error = accumulated global error vs the RK3 march at h_RK3 from the same start state (spec-2.9 norm, scales of u_n);
step 1 = the one-step error from the same state.  Late ratio = mean of err_n/err_{n-1} over the last 10 steps."""
import json
import math
import os
import sys

import e8_paths as P


def load(eid, sub=""):
    d = os.path.join(P.E8, "results", sub, "entries") if sub else os.path.join(P.E8, "results", "entries")
    return P.load_json(P.entry_path(eid, d))


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def f3(x, f="%.3e"):
    return (f % x) if fin(x) else ("-" if x is None else str(x))


def summ(steps, picks=(1, 10, 25, 50)):
    if not steps:
        return None
    e = {s["step"]: s.get("step_err") for s in steps}
    r = [s.get("err_ratio") for s in steps[-10:] if fin(s.get("err_ratio"))]
    n = len(steps)

    def mean(k):
        v = [s.get(k) for s in steps if fin(s.get(k))]
        return sum(v) / len(v) if v else None
    inner = [x for s in steps for x in (s.get("inner_its_per_pass") or []) if fin(x)]
    mins = {}
    for q in ("rho", "p", "T"):
        v = [(s.get("phys_u_next") or {}).get("min_" + q) for s in steps]
        v = [x for x in v if fin(x)]
        mins[q] = min(v) if v else None
    pred_its = [((s.get("pred") or {}).get("fgmres_its")) for s in steps]
    pred_its = [x for x in pred_its if fin(x)]
    cs = [s.get("cost_split_tf") or {} for s in steps]
    return {"n": n, "finite": sum(1 for s in steps if s.get("finite")),
            "conv": sum(1 for s in steps if s.get("converged")),
            "capped": [s["step"] for s in steps if s.get("capped")],
            "stalled": [s["step"] for s in steps if s.get("stalled")],
            "err": {k: e.get(k) for k in picks if k <= n}, "late_ratio": (sum(r) / len(r)) if r else None,
            "passes": mean("passes"), "inner_mean": (sum(inner) / len(inner)) if inner else None,
            "inner_max": max(inner) if inner else None, "mins": mins,
            "cost": mean("cost_tf_counted"), "wall": mean("t_step_over_tf"), "dist_uP": mean("dist_uP"),
            "pred_its": (sum(pred_its) / len(pred_its)) if pred_its else None,
            "pred_tf": (sum(c.get("predictor", 0.0) for c in cs) / n),
            "resid_tf": (sum(c.get("residual", 0.0) for c in cs) / n),
            "inner_tf": (sum(c.get("inner", 0.0) for c in cs) / n),
            "setup_tf": (sum(c.get("setup", 0.0) for c in cs) / n),
            "chord_tf": mean("chord_products_tf"), "cg_tf": mean("precond_cg_tf")}


def e7b50():
    d = P.load_json(P.entry_path(P.E7_B50, P.E7_ENTRIES))
    if not d:
        return None
    st = d["row"]["steps"]
    out = []
    for s in st:
        out.append({"step": s["step"], "step_err": s.get("step_err"), "err_ratio": None, "finite": s.get("step_err") is not None,
                    "converged": s.get("status") == "ok", "passes": s.get("m_outer"),
                    "inner_its_per_pass": s.get("fgmres_its"), "phys_u_next": s.get("phys"),
                    "cost_tf_counted": None, "t_step_over_tf": s.get("t_step_over_tf"), "dist_uP": s.get("dist_uP"),
                    "pred": (s.get("J1") or {}).get("pred_cg")})
    for i in range(1, len(out)):
        a, b = out[i - 1]["step_err"], out[i]["step_err"]
        out[i]["err_ratio"] = (b / a) if fin(a) and fin(b) and a > 0 else None
    return out


def col(s):
    if s is None:
        return ["-"] * 12
    return ["%d/%d/%d/%s/%s" % (s["finite"], s["n"], s["conv"], s["capped"] or "-", s["stalled"] or "-"),
            "%s; %s/%s" % (f3(s["passes"], "%.2f"), f3(s["inner_mean"], "%.1f"), s["inner_max"])] + \
           [f3(s["err"].get(k)) for k in (1, 10, 25, 50)] + \
           [f3(s["late_ratio"], "%.3f"), f3(s["dist_uP"]), f3(s["pred_its"], "%.1f"), f3(s["pred_tf"], "%.2f"),
            f3(s["cost"], "%.1f"), f3(s["wall"], "%.1f")]


ROWS = ["finite/total/conv/capped/stalled", "mean passes; mean/max inner its", "err step 1", "err step 10",
        "err step 25", "err step 50", "late ratio (last 10)", "mean |u^P - u_{n+1}|", "predictor GMRES its (mean)",
        "predictor cost [t_f]", "cost per step [t_f counted]", "wall per step [t_f]"]


def fair():
    L = ["# E8 fair-comparison control (today's scheme with tau_P = 1e-6)", "", __doc__, ""]
    for st, g, M in (("Q1a", 128, 20), ("Q1a", 128, 30), ("TGVr", 64, 1), ("TGVr", 64, 2)):
        sg, mt = P.sg(st, g), P.mtag(M)
        tagn = ("E8H|%s|x%s|new-S0|n50" if st == "Q1a" else "E8T|%s|x%s|new-S0|n50") % (sg, mt)
        cols = [("new scheme S0", summ((load(tagn) or {}).get("row", {}).get("steps"))),
                ("control tau_P 1e-3", summ((load("E8C|%s|x%s|ctl-S0|n50" % (sg, mt)) or {}).get("row", {}).get("steps"))),
                ("control tau_P 1e-6", summ((load("E8F|%s|x%s|ctl-S0|n50" % (sg, mt), "fair_control") or {}).get("row", {}).get("steps")))]
        if (st, M) == ("Q1a", 20):
            cols.append(("E7 50-step (tau_P 1e-6, e_est rule)", summ(e7b50())))
        L += ["## %s, M = %g, RK3 = %g t_f per step" % (sg, M, 3 * M), "",
              "| quantity | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---|" * len(cols)]
        cc = [col(s) for _, s in cols]
        for i, nm in enumerate(ROWS):
            L.append("| %s | %s |" % (nm, " | ".join(c[i] for c in cc)))
        L.append("")
    return L, "E8_fair_control.md"


def strong90():
    L = ["# E8 strong heater 128^3: 10/20/30x (S0) and 90x (S0/S2/S1, tau_in 1e-3)", "", __doc__, ""]
    cols = [("%gx S0" % M, summ((load("E8H|H1_128|x%d|new-S0|n50" % M) or {}).get("row", {}).get("steps")), M)
            for M in (10, 20, 30)]
    for a in ("S0", "S2", "S1"):
        d = load("E8N|H1_128|x90|new-%s|n50" % a, "strong90")
        cols.append(("90x %s" % a, summ((d or {}).get("row", {}).get("steps")), 90))
    L += ["| quantity | " + " | ".join(c for c, _, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    cc = [col(s) for _, s, _ in cols]
    for i, nm in enumerate(ROWS):
        L.append("| %s | %s |" % (nm, " | ".join(c[i] for c in cc)))
    for nm, key in (("min rho", "rho"), ("min p", "p"), ("min T", "T")):
        L.append("| %s (u_{n+1}) | %s |" % (nm, " | ".join(f3((s or {}).get("mins", {}).get(key)) if s else "-"
                                                          for _, s, _ in cols)))
    for nm, key in (("predictor [t_f]", "pred_tf"), ("residuals [t_f]", "resid_tf"), ("chord products A v [t_f]", "chord_tf"),
                    ("preconditioner CG [t_f]", "cg_tf"), ("inner phase total [t_f]", "inner_tf"), ("M build [t_f]", "setup_tf")):
        L.append("| %s | %s |" % (nm, " | ".join(f3((s or {}).get(key), "%.2f") if s else "-" for _, s, _ in cols)))
    L.append("| RK3 for the same time [t_f] | %s |" % " | ".join("%g" % (3 * M) for _, _, M in cols))
    L += ["", "other = inner phase total - chord products - preconditioner CG (FGMRES bookkeeping); chord/CG split "
          "recorded only for the 90x runs (logging fields added 2026-10-06)."]
    return L, "E8_strong90.md"


def _e4(steps, key, q, picks):
    v = {s["step"]: ((s.get(key) or {}).get(q)) for s in steps}
    seq = [v.get(s["step"]) for s in steps]
    g = [seq[i + 1] / seq[i] for i in range(len(seq) - 1) if fin(seq[i]) and fin(seq[i + 1]) and seq[i] > 0]
    late = g[-20:]
    gm = math.exp(sum(math.log(x) for x in late) / len(late)) if late else None
    return [f3(v.get(k)) for k in picks], gm


def decide(sub="decide", tag="E", title=None):
    L = [title or "# E8 deciding runs: N = new scheme (E8 production, S0) vs O = earlier scheme (constant 7/1440, exact-L "
         "predictor tau_P 1e-6, S0)", "", __doc__,
         "E4(q) = sum |q_hat_k|^2 over the INDEX-defined band max(|kx|,|ky|,|kz|) = N/4 (4-cell modes) / sum over k != 0; "
         "growth = geometric mean of E4_n/E4_{n-1} over the last 20 steps (or all steps if fewer).", ""]
    for st, g, M, n in (("TGVr", 128, 20, 200), ("TGVr", 128, 30, 200), ("TGVr", 64, 10, 200), ("B2", 64, 5, 50),
                        ("B2", 128, 10, 50)):
        sg, mt = P.sg(st, g), P.mtag(M)
        picks = (1, 10, 20, 50, 200) if n == 200 else (1, 10, 20, 50)
        cols = []
        for nm, sch in (("N", "new-S0"), ("O", "ctl-S0")):
            d = load("E8%s|%s|x%s|%s|n%d" % (tag, sg, mt, sch, n), sub)
            st_ = (d or {}).get("row", {}).get("steps") or []
            cols.append((nm, st_, (d or {}).get("row", {}).get("status")))
        L += ["## %s, M = %g, %d steps (RK3 = %g t_f per step)" % (sg, M, n, 3 * M), "",
              "| quantity | N | O |", "|---|---|---|"]
        ss = [summ(c[1], picks) if c[1] else None for c in cols]
        L.append("| run status | %s | %s |" % (cols[0][2], cols[1][2]))
        cc = [col(x) for x in ss]
        for i, nm in enumerate(ROWS):
            if nm.startswith("err step"):
                continue
            L.append("| %s | %s | %s |" % (nm, cc[0][i], cc[1][i]))
        for k in picks:
            L.append("| err step %d | %s | %s |" % (k, f3((ss[0] or {}).get("err", {}).get(k)),
                                                    f3((ss[1] or {}).get("err", {}).get(k))))
        for nm2, key in (("min rho", "rho"), ("min p", "p"), ("min T", "T")):
            L.append("| %s (u_{n+1}) | %s | %s |" % (nm2, f3((ss[0] or {}).get("mins", {}).get(key)),
                                                     f3((ss[1] or {}).get("mins", {}).get(key))))
        for c, x in zip(("N", "O"), cols):
            nf = next((s for s in x[1] if not s.get("finite")), None)
            L.append("| first non-finite (%s) | %s |  |" % (c, ("step %d: %s" % (nf["step"], nf.get("first_nonfinite")))
                                                           if nf else "none"))
        # S0 clause split (coordinator 2026-10-06): an inner cap does not by itself make a step unconverged
        for c, x in zip(("N", "O"), cols):
            stp = x[1]
            if not stp:
                continue
            kinds = {}
            for s_ in stp:
                kinds[s_.get("stop_fired")] = kinds.get(s_.get("stop_fired"), 0) + 1
            icap = sum(1 for s_ in stp for v in (s_.get("inner_its_per_pass") or []) if fin(v) and v >= 100)
            fl = [s_ for s_ in stp if s_.get("stop_fired") == "S0_10x_floor"]
            flr = [s_.get("G_final_over_G0") for s_ in fl if fin(s_.get("G_final_over_G0"))]
            frac = kinds.get("S0_rel1e-6", 0) / float(len(stp))
            L.append("| verdict rule (%s): steps meeting 1e-6 = %d / %d = %.0f%%  -> %s |  |  |" % (
                c, kinds.get("S0_rel1e-6", 0), len(stp), 100 * frac,
                "counts for the stability verdict" if frac >= 0.9 else "SOLVER-LIMITED (below 90%)"))
            L.append("| S0 clause counts (%s): 1e-6 / 10*floor / pass cap / other | %s / %s / %s / %s ; passes with inner "
                     "= 100: %d of %d ; 10*floor steps: max final G/G0 %s |  |" % (
                         c, kinds.get("S0_rel1e-6", 0), kinds.get("S0_10x_floor", 0), kinds.get("cap_hit", 0),
                         sum(v for k, v in kinds.items() if k not in ("S0_rel1e-6", "S0_10x_floor", "cap_hit")), icap,
                         sum(len(s_.get("inner_its_per_pass") or []) for s_ in stp), f3(max(flr) if flr else None)))
            for k in (1, 50, 100, 171, 200):
                s_ = next((q_ for q_ in stp if q_["step"] == k), None)
                if s_ is None:
                    continue
                pd = s_.get("passes_detail") or []
                thr = pd[-1].get("thr_S0", pd[-1].get("threshold")) if pd else None
                g0 = s_.get("G0_abs")
                L.append("| step %d (%s): stop / final G/G0 / S0 threshold over G0 / inner its per pass | %s / %s / %s / %s |  |" % (
                    k, c, s_.get("stop_fired"), f3(s_.get("G_final_over_G0")),
                    f3(thr / g0 if fin(thr) and fin(g0) and g0 > 0 else None), s_.get("inner_its_per_pass")))
        for q in ("p", "rho"):
            for key, lab in (("E4", "scheme"), ("E4_ref", "RK3 ref")):
                a0, g0 = _e4(cols[0][1], key, q, picks)
                a1, g1 = _e4(cols[1][1], key, q, picks)
                L.append("| E4(%s) %s at steps %s | %s | %s |" % (q, lab, list(picks), " / ".join(a0), " / ".join(a1)))
                L.append("| E4(%s) %s growth per step (late) | %s | %s |" % (q, lab, f3(g0, "%.4f"), f3(g1, "%.4f")))
        for nm2, key in (("predictor [t_f]", "pred_tf"), ("residuals [t_f]", "resid_tf"),
                         ("chord products A v [t_f]", "chord_tf"), ("preconditioner CG [t_f]", "cg_tf"),
                         ("inner phase total [t_f]", "inner_tf"), ("M build [t_f]", "setup_tf")):
            L.append("| %s | %s | %s |" % (nm2, f3((ss[0] or {}).get(key), "%.2f"), f3((ss[1] or {}).get(key), "%.2f")))
        L.append("")
    return L, ("E8_decide.md" if sub == "decide" else "E8_%s.md" % sub)


def decide2():
    return decide("decide2", "V", "# E8 deciding runs v2: Taylor-Green with the 6c heat preconditioner, blast with chord "
                  "refresh at every pass; N = new scheme, O = earlier scheme (tau_P 1e-6); S0 unchanged")


if __name__ == "__main__":
    L, fn = {"fair": fair, "strong90": strong90, "decide": decide, "decide2": decide2}[sys.argv[1]]()
    os.makedirs(P.REPORT_DIR, exist_ok=True)
    out = os.path.join(P.REPORT_DIR, fn)
    tmp = out + ".tmp.%d" % os.getpid()
    open(tmp, "w").write("\n".join(L) + "\n")
    os.replace(tmp, out)
    print("\n".join(L))
