"""c3d_report.py -- price, analyse and write every output of c3d.py (no jax; CPU).  1-D originals: breakeven_job.py
price_item / analyse (470-515) and breakeven_plots.py (figures, BREAKEVEN.md).  Spec experiments/S5_3d/spec/
COST_3D_like_1D_spec.md v1.

Units (always all three): 'f' = Cmeas in f-equivalents (integrators/tools/cost3d.cost_fields, convention
nofeat_nobk_arith_v1: feature builds and bookkeeping excluded, net forward at its arithmetic price); 'n_f' = the raw
f-evaluation count; 'wall' = the plain measured wall (s).  Newton's raw f count is small by construction (its Krylov
vectors cost jv / hv / dL / solves, not f): the f-equivalent unit is the one that compares the methods.
Outputs (folder rule <what>/<campaign>/<sub>, one folder per arm):
  md/<campaign>/BREAKEVEN_3D.md, COST_AT_EQUAL_ERROR_3D.md, SELECTION_3D.md;  csv/<campaign>/per_pass_costs.csv;
  json/<campaign>/breakeven_3d.json;  png/<campaign>/<arm>/<kind>/<cell>.png + png/<campaign>/CAPTIONS.md
Every number goes in the tables / captions; the canvases hold titles, subplot names, axis labels, legends and ticks only."""
import csv
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CODE))))
for _d in (SI, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import breakeven_core as BC  # noqa: E402
import c3d as C  # noqa: E402

METHODS = ("picard", "picard_nn2", "newton")
UNITS = ("f", "n_f", "wall")
UNIT = {"f": "f-equivalents", "n_f": "f evaluations (raw count)", "wall": "measured wall (s)"}
LAB = {"picard": "plain Picard", "picard_nn2": "Picard + NN2 (net in the loop)",
       "newton": "Newton (full Jacobian, Newton" + chr(0x2013) + "Krylov)"}
STY = {"picard": dict(color="#444444", ls="-", marker="o"), "picard_nn2": dict(color="#1f6fd1", ls="-", marker="o"),
       "newton": dict(color="#2a9d8f", ls="-", marker="s"), "rk3": dict(color="#c05a00", ls="--", marker="^"),
       "ark3": dict(color="#8a2be2", ls="--", marker="v")}
REQUIRED = ("map_check", "root_unique", "newton_counts_repeatable", "newton_instrumented_equals_root0",
            "net_correction_equals_recorded", "picard_first_pass_equals_recorded_map",
            "picard_pass_counts_equal_but_solve_iterations")
KINDS = ("cost_at_equal_error", "cost_vs_iteration_number", "cost_per_pass", "cost_at_equal_error_vs_reference")


def _fin(x):
    return C._fin(x)


def g(x, n=3):
    return ("%." + str(n) + "g") % x if _fin(x) else "n/a"


# ------------------------------------------------------------------------------------------------ pricing
def nn_specs(it):
    ni = it.get("net") or {}
    if not ni.get("name"):
        return {}
    return {"nn[%s]" % ni["name"]: dict(macs_per_point=int(ni["macs_per_point"]), tanh_per_point=int(ni["tanh_per_point"]),
                                        points=int(it["points"]))}


def load_prices(out, it):
    """the price table of the item's case, N and GPU model (cost3d.find_table), as {key: s}"""
    from integrators.tools import cost3d as CO
    root = os.path.join(out, "prices", C.CAMPAIGN)
    p = CO.find_table(root, it["case"], int(it["N"]), it.get("device"))
    return CO.load_prices(p), p


def price_set(counts, prices, specs, wall=None):
    """one count set -> {f, n_f, wall, feat_excluded, bk_excluded, nn_arith, nn_timed, coverage}"""
    from integrators.tools import cost3d as CO
    r = CO.cost_fields(C.unck(counts), prices, wall=wall, nn_specs=specs)
    return dict(f=float(r["Cmeas"]), n_f=int(r["f_count"]), wall=float(wall) if wall is not None else float("nan"),
                T_model=float(r["T_model"]), feat_excluded=float(r["C_feat_excluded"]),
                bk_excluded=float(r["C_bookkeeping_excluded"]), nn_arith=float(r["C_nn_arith"]),
                nn_timed=float(r["C_nn_timed"]), coverage=float(r["coverage"]))


def price_item(it, prices):
    """per-pass costs of one measured item (1-D breakeven_job.price_item)"""
    sp = nn_specs(it)
    cnt, w = it["counts"], it["wall"]
    P = [price_set(c, prices, sp, x) for c, x in zip(cnt["c_P"], w["c_P"])]
    PN = [price_set(c, prices, sp, x) for c, x in zip(cnt["c_PN"], w["c_PN"])]
    for j, x in enumerate(PN):
        x["feat_wall"] = float(w["feat"][j]) if j < len(w["feat"]) else float("nan")
    N0 = price_set(cnt["c_N0"], prices, sp, w["c_N0"])
    NJ = [price_set(c, prices, sp, x) for c, x in zip(cnt["c_N"], w["c_N"])]
    comp = []
    for r in it.get("competitors", []):
        pc = price_set(r["counts"], prices, sp, r.get("wall"))
        comp.append(dict(r, priced=pc))
    tot = price_set(cnt["step_total_production"], prices, sp) if cnt.get("step_total_production") else None
    trail = price_set(cnt["picard_nn2_rejected_last_pass"], prices, sp) if cnt.get("picard_nn2_rejected_last_pass") else None
    return dict(P=P, PN=PN, N0=N0, NJ=NJ, competitors=comp, step_total=tot, pn_rejected_last_pass=trail)


# ------------------------------------------------------------------------------------------------ analysis
def analyse(it, pc):
    """curves, k_conv, cost to converge, break-even per unit (1-D breakeven_job.analyse); e = |u_k - u*| (scheme norm)"""
    s = it["series"]
    e_t = s["picard_nn2"]["e"][-1] if s["picard_nn2"]["accepted_state_appended"] else float("nan")
    res = dict(e_target=e_t, e_floor=it.get("e_floor"), units={})
    calls = s["picard_nn2"]["net_called"]
    for u in UNITS:
        curves = dict(picard=(0.0, [x[u] for x in pc["P"]]), picard_nn2=(0.0, [x[u] for x in pc["PN"]]),
                      newton=(pc["N0"][u], [x[u] for x in pc["NJ"]]))
        out = {}
        for m, (c0, c) in curves.items():
            Cm = BC.cumulative(c0, c)
            e = s[m]["e"][:len(Cm)]
            k = BC.k_conv(e, e_t)
            out[m] = dict(C=Cm, c0=c0, c=c, k_conv=k, cost=BC.cost_to_converge(Cm, k),
                          lowest_e=min([x for x in e if _fin(x)], default=float("nan")),
                          cost_at_target=BC.cost_at_error(e, Cm, e_t))
            out[m]["identity_ok"] = BC.identity_ok(Cm, c0, c, k, out[m]["cost"])
        be = BC.breakeven(out["newton"]["C"], out["picard_nn2"]["cost"])
        pn_called = [x[u] for x, cl in zip(pc["PN"], calls) if cl]
        cpn_mean = BC.mean_min_max(pn_called if pn_called else [x[u] for x in pc["PN"]])[0]
        out["breakeven"] = be
        out["k_pn_star"] = BC.k_pn_star(out["newton"]["cost"], cpn_mean)
        out["c_PN_mean"] = cpn_mean
        out["c_P_mean_min_max"] = BC.mean_min_max([x[u] for x in pc["P"]])
        out["c_N_mean_min_max"] = BC.mean_min_max([x[u] for x in pc["NJ"]])
        pn, nw, pl = out["picard_nn2"]["cost"], out["newton"]["cost"], out["picard"]["cost"]
        out["ratio_newton_over_pn"] = nw / pn if (_fin(nw) and _fin(pn) and pn > 0) else float("nan")
        out["ratio_newton_over_picard"] = nw / pl if (_fin(nw) and _fin(pl) and pl > 0) else float("nan")
        out["newton_cheaper"] = bool(_fin(out["ratio_newton_over_pn"]) and out["ratio_newton_over_pn"] < 1.0)
        res["units"][u] = out
    ok, rf, rw = BC.same_ranking({m: res["units"]["f"][m]["cost"] for m in METHODS},
                                 {m: res["units"]["wall"][m]["cost"] for m in METHODS})
    res.update(same_ranking=ok, ranking_f=rf, ranking_wall=rw)
    res["equal_error_ref"] = equal_error_ref(it, pc, res)
    return res


def equal_error_ref(it, pc, an):
    """cost at equal error against the REFERENCE u_ref (RK3 h_RK3 / 4 from u_n), competitors included: levels = the
    Picard + NN2 accepted state's e_ref and the lowest e_ref Newton reaches; per method the least cumulative cost at
    which e_ref <= level (BC.cost_at_error), pass work only AND with the step's fixed overhead (predictor, estimate,
    history: the production step total minus its attempt-0 passes, when attempt 0 was accepted), competitors by the
    1-D cost_at rule on their ladder (C.cost_at_ladder)"""
    s = it["series"]
    lv = []
    if s["picard_nn2"]["accepted_state_appended"] and _fin(s["picard_nn2"]["e_ref"][-1]):
        lv.append(("Picard + NN2 accepted state", s["picard_nn2"]["e_ref"][-1]))
    en = [x for x in s["newton"]["e_ref"] if _fin(x)]
    if en:
        lv.append(("lowest Newton e_ref", min(en)))
    out = []
    for name, L in lv:
        row = dict(level=name, e=L, ref_own_error=it["reference"]["e_ref_own"], units={})
        for u in UNITS:
            ov = overhead(it, pc, an, u)
            d = {}
            for m in METHODS:
                Cm = an["units"][u][m]["C"]
                c = BC.cost_at_error(s[m]["e_ref"][:len(Cm)], Cm, L)
                d[m] = dict(pass_only=c, with_overhead=(c + ov) if (_fin(c) and _fin(ov)) else float("nan"))
            for meth in ("rk3", "ark3"):
                rr = [dict(err=r["err"], cost=r["priced"][u] if u != "wall" else r.get("wall"), stable=r["stable"],
                           dt=r["dt"]) for r in pc["competitors"] if r["method"] == meth]
                if rr:
                    v, how = C.cost_at_ladder(rr, L)
                    d[meth] = dict(cost=v, how=how)
            d["overhead"] = ov
            row["units"][u] = d
        out.append(row)
    return out


def overhead(it, pc, an, u):
    """the step's work outside the attempt-0 passes (predictor, first L, estimate, the new state's f and J f): the
    production step total minus the sum of the attempt-0 pass costs, only when attempt 0 was accepted with no retry
    (else nan: the total then holds other attempts); wall: nan (the recorded step wall ran with the recorder on)"""
    if u == "wall" or pc.get("step_total") is None or not it["attempt0"]["accepted"] or len(it.get("attempts", [])) != 1:
        return float("nan")
    return pc["step_total"][u] - sum(x[u] for x in pc["PN"])


def failed_checks(it, an=None):
    if "skip" in it:
        return [it["skip"]]
    if an is None:
        return [k for k in REQUIRED if not it["checks"].get(k, False)]
    bad = [k for k in REQUIRED if not it["checks"].get(k, False)]
    if an is not None:
        for u in UNITS:
            for m in METHODS:
                if not an["units"][u][m]["identity_ok"]:
                    bad.append("cumulative-cost identity %s (%s)" % (m, u))
    return bad


# ------------------------------------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def title(it):
    return ("Step 2: plain Picard vs Picard + NN2 vs Newton " + chr(0x2013) + " cost per step\n%s, $\\Delta t=%.4g$" %
            (it["words"], it["dt"]))


def _grid(rows, plt, h=3.6):
    fig, ax = plt.subplots(len(rows), 2, figsize=(12, h * len(rows) + 0.8), squeeze=False)
    return fig, ax


def fig_kind(kind, group, path):
    plt = _plt()
    rows = [r for r in group if not r["failed"]]
    if not rows:
        return False
    fig, ax = _grid(rows, plt)
    for i, r in enumerate(rows):
        it, an, pc = r["item"], r["analysis"], r["priced"]
        for j, u in enumerate(("f", "wall")):
            a = ax[i][j]
            if kind == "cost_at_equal_error":
                for m in METHODS:
                    pts = [(x, c) for x, c in zip(it["series"][m]["e"][1:], an["units"][u][m]["C"][1:])
                           if _fin(x) and x > 0 and _fin(c) and c > 0]
                    if pts:
                        a.loglog(*zip(*pts), ms=4, label=LAB[m], **STY[m])
                a.set_xlabel(r"true error $e_k=\|u_k-u^\ast\|$")
                a.set_ylabel(r"cumulative cost $C_k$, " + UNIT[u])
                a.set_title(r"$C_k$ [%s] against $e_k$, $t_n=%.4g$" % (UNIT[u], it["t"]), fontsize=9)
            elif kind == "cost_vs_iteration_number":
                for m in METHODS:
                    ks = [(k, c) for k, c in enumerate(an["units"][u][m]["C"]) if k >= 1 and _fin(c) and c > 0]
                    if ks:
                        a.semilogy(*zip(*ks), ms=4, label=LAB[m], **STY[m])
                a.set_xlabel(r"iteration number $k$")
                a.set_ylabel(r"cumulative cost $C(k)$, " + UNIT[u])
                a.set_title(r"$C(k)$ [%s], $t_n=%.4g$" % (UNIT[u], it["t"]), fontsize=9)
            elif kind == "cost_per_pass":
                cP = an["units"][u]["c_P_mean_min_max"][0]
                cpn = an["units"][u]["c_PN_mean"]
                feat = BC.mean_min_max([x["feat_excluded"] if u == "f" else x["feat_wall"] for x, cl in
                                        zip(pc["PN"], it["series"]["picard_nn2"]["net_called"]) if cl])[0] if u != "n_f" \
                    else float("nan")
                cn, lo, hi = an["units"][u]["c_N_mean_min_max"]
                c0 = pc["N0"][u]
                z = lambda x: x if _fin(x) else 0.0      # noqa: E731
                a.bar(0, z(cP), color=STY["picard"]["color"], label=r"Picard pass $c_P$ (mean)")
                a.bar(1, z(cpn), color=STY["picard_nn2"]["color"], label=r"Picard + NN2 pass $c_{PN}$ (mean, net called)")
                a.bar(1, z(feat), bottom=z(cpn), color="white", edgecolor=STY["picard_nn2"]["color"], hatch="//",
                      label="feature build (excluded from every cost)")
                eb = [[cn - lo], [hi - cn]] if (_fin(cn) and _fin(lo) and _fin(hi)) else None
                a.bar(2, z(cn), color=STY["newton"]["color"], yerr=eb, capsize=4,
                      label=r"Newton iteration $c_N$ (mean, min" + chr(0x2013) + "max)")
                a.bar(3, z(c0), color="white", edgecolor=STY["newton"]["color"], label=r"Newton set-up $c_{N0}$")
                rk = [x for x in pc["competitors"] if x["method"] == "rk3" and x["stable"]]
                if rk:
                    per = BC.mean_min_max([x["priced"][u] / x["n_sub"] if u != "wall" else x["wall_per_step"] for x in rk])
                    a.bar(4, z(per[0]), color=STY["rk3"]["color"], label="RK3 step (mean over the ladder)")
                a.set_xticks([0, 1, 2, 3, 4])
                a.set_xticklabels([r"$c_P$", r"$c_{PN}$", r"$c_N$", r"$c_{N0}$", "RK3"])
                a.set_ylabel("cost per pass, " + UNIT[u])
                a.set_title(r"per-pass cost [%s], $t_n=%.4g$" % (UNIT[u], it["t"]), fontsize=9)
            else:
                for m in METHODS:
                    pts = [(x, c) for x, c in zip(it["series"][m]["e_ref"][1:], an["units"][u][m]["C"][1:])
                           if _fin(x) and x > 0 and _fin(c) and c > 0]
                    if pts:
                        a.loglog(*zip(*pts), ms=4, label=LAB[m], **STY[m])
                for meth in ("rk3", "ark3"):
                    raw = [(x["err"], x["priced"][u] if u != "wall" else x["wall"]) for x in pc["competitors"]
                           if x["method"] == meth and x["stable"]]
                    pts = sorted(p for p in raw if _fin(p[0]) and p[0] > 0 and _fin(p[1]) and p[1] > 0)   # finite only (L016)
                    if pts:
                        a.loglog(*zip(*pts), ms=5, label=meth.upper() + " (sub-step ladder)", **STY[meth])
                a.set_xlabel(r"error against the reference $\|u-u_{\mathrm{ref}}\|$")
                a.set_ylabel(r"cost, " + UNIT[u])
                a.set_title(r"cost [%s] against the reference error, $t_n=%.4g$" % (UNIT[u], it["t"]), fontsize=9)
            if i == 0 and j == 0:
                a.legend(fontsize=7)
    fig.suptitle(title(rows[0]["item"]), fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------------ text
def kc(x):
    return "-" if x is None else str(x)


def be_txt(b):
    if b["exists"] is None:
        return "undefined (%s)" % b["reason"]
    if not b["exists"]:
        return "no"
    if b["n_star"] == float("inf"):
        return "yes (n* beyond the cap)"
    return "yes, n* = %.3g%s%s" % (b["n_star"], " (tie)" if b["tie"] else "", " (extrapolated)" if b["extrapolated"] else "")


def collect(out, prices_for=None):
    """every item json -> [dict(arm, item, priced, analysis, failed)]; prices_for(it) overrides the table lookup (tests)"""
    rows = []
    base = os.path.join(out, "json", C.CAMPAIGN)
    for arm in C.ARMS:
        d = os.path.join(base, arm, "items")
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json") or f.endswith(".failed.json"):
                continue
            it = C.load(os.path.join(d, f))
            r = dict(arm=arm, item=it, priced=None, analysis=None, file=f)
            perr = None
            if "skip" not in it:
                try:
                    prices = prices_for(it) if prices_for else load_prices(out, it)[0]
                    r["priced"] = price_item(it, prices)
                    r["analysis"] = analyse(it, r["priced"])
                except (ValueError, FileNotFoundError, KeyError) as e:     # PricingError / PriceCoverageError are ValueErrors
                    perr = "pricing failed: %s: %s" % (type(e).__name__, e)
                    r["priced"] = r["analysis"] = None
            r["failed"] = failed_checks(it, r["analysis"]) + ([perr] if perr else [])
            rows.append(r)
    return rows


def selection_md(out):
    d = os.path.join(out, "json", C.CAMPAIGN, "select")
    L = ["# Selection: which (case, dt) cells are high-q", "",
         "Rule (pre-registered, the 1-D rule): HIGH-q iff plain Picard (rules g7, no net) had an attempt rejected by a pass "
         "rate > 1, or by the 60-pass cap, or q_map >= %s. q_map = median over formula attempts of the median over passes "
         "k >= 1 of the secant |d_k| / |d_(k-1)| (a secant, not the true contraction; the true q_exact = e_(k+1) / e_k of "
         "the measured steps is in BREAKEVEN_3D.md)." % C.Q_SELECT, "",
         "| cell | case | dt | h_RK3 | Nt | status | q_map | largest secant | high-q | why | rate > 1 rejects | cap rejects | "
         "sub-step fallbacks |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                rows.append(C.load(os.path.join(d, f)))
    for s in rows:
        c = s["counters"]
        L.append("| %s | %s | %.4g | %.4g | %d | %s | %s | %s | %s | %s | %d | %d | %d |" % (
            s["cell"], s["words"], s["dt"], s["h_rk3"], s["Nt"], s["status"], g(s["q_map"]), g(s["rho_max"]),
            "yes" if s["high_q"] else "no", "; ".join(s["why"]) or "-", c["n_reject_rate_gt1"], c["n_reject_cap"],
            c["n_subfb"]))
    return L, rows


def q_exact(it, m="picard"):
    """median of the true contraction q_exact_k = e_(k+1) / e_k over the finite passes of a series (L016)"""
    e = it["series"][m]["e"]
    q = [e[k + 1] / e[k] for k in range(len(e) - 1) if _fin(e[k]) and _fin(e[k + 1]) and e[k] > 0]
    q = [x for x in q if _fin(x)]
    return float(np.median(q)) if q else float("nan")


def report(out, prices_for=None, plots=True):
    rows = collect(out, prices_for)
    md = os.path.join(out, "md", C.CAMPAIGN)
    os.makedirs(md, exist_ok=True)
    sel_md, sel = selection_md(out)
    with open(os.path.join(md, "SELECTION_3D.md"), "w", newline="\n") as fh:
        fh.write("\n".join(sel_md) + "\n")
    L = ["# BREAKEVEN_3D: Newton vs Picard + NN2 per (case, dt, arm, step)", "",
         "Spec experiments/S5_3d/spec/COST_3D_like_1D_spec.md v1. Every row is one measured step; nothing is pooled across "
         "cells (rule 18). The three methods solve the same step map from the same start u_0 (the step's predictor) on "
         "the Picard + NN2 arm's own history. e_k = |u_k - u*| in the scheme norm; e_target = the error of Picard + NN2's "
         "accepted state of attempt 0 (undefined when attempt 0 was rejected); k_conv = the first k with e_k <= e_target. "
         "Costs: 'f' = f-equivalents (feature builds and bookkeeping excluded, net forward at its arithmetic price), "
         "'n_f' = raw f evaluations, 'wall' = measured wall (s). Break-even: n* = the Newton iteration count at which "
         "Newton's cumulative cost equals Picard + NN2's cost to converge; it EXISTS iff n* >= 1; k*_PN = Newton's cost "
         "to converge / mean c_PN. 'Whole step as paid' = the production step ledger of the recorded run (every attempt, "
         "retries, rejected passes, sub-step fallbacks; kappa as feature build, norms as bookkeeping): rejected and fallback "
         "work is paid, so it is shown even when attempt 0 was rejected. f_count counts the f of the kept charges.", "",
         "Wall protocol: %s." % (rows[0]["item"]["wall"]["protocol"] if rows and "wall" in rows[0]["item"] else
                                  "device-synchronised, 1 warm-up + median of 5 per pass, Newton median of 3"), "",
         "Competitors (integrators/baseline/): " + "; ".join("%s = %s, one step %s%s" % (
             k, v["words"], v["step"], "" if v["run"] else " (%s)" % v.get("note", "not run")) for k, v in
             C.COMPETITORS.items()) + ".", "",
         "| case | dt | arm | t_n | attempt 0 | q_exact Picard (median) | k_conv P / PN / N | cost to converge f: P / PN / N "
         "| n_f: P / PN / N | wall (s): P / PN / N | N / PN (f, wall) | break-even (f) | break-even (wall) | k*_PN (f) | "
         "whole step as paid (f, n_f) | rejected last pass (f) | compile (s, apart) | f vs wall rank | checks |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csvrows = []
    for r in rows:
        it, an = r["item"], r["analysis"]
        if an is None:
            L.append("| %s | %.4g | %s | %s | - | - | - | - | - | - | - | - | - | - | - | - | - | - | %s |" % (
                it["words"], it["dt"], r["arm"], g(it.get("t")), "; ".join(r["failed"])))
            continue
        U = an["units"]
        tot, trl = r["priced"]["step_total"], r["priced"]["pn_rejected_last_pass"]
        paid = ("%s, %s" % (g(tot["f"]), tot["n_f"])) if tot else "n/a"
        L.append("| %s | %.4g | %s | %.4g | %s | %s | %s / %s / %s | %s / %s / %s | %s / %s / %s | %s / %s / %s | %s, %s | "
                 "%s | %s | %s | %s | %s | %s | %s | %s |" % (
                     it["words"], it["dt"], r["arm"], it["t"], "accepted" if it["attempt0"]["accepted"] else
                     "rejected (%s)" % it["attempt0"].get("reason"), g(q_exact(it)),
                     kc(U["f"]["picard"]["k_conv"]), kc(U["f"]["picard_nn2"]["k_conv"]), kc(U["f"]["newton"]["k_conv"]),
                     g(U["f"]["picard"]["cost"]), g(U["f"]["picard_nn2"]["cost"]), g(U["f"]["newton"]["cost"]),
                     g(U["n_f"]["picard"]["cost"]), g(U["n_f"]["picard_nn2"]["cost"]), g(U["n_f"]["newton"]["cost"]),
                     g(U["wall"]["picard"]["cost"]), g(U["wall"]["picard_nn2"]["cost"]), g(U["wall"]["newton"]["cost"]),
                     g(U["f"]["ratio_newton_over_pn"]), g(U["wall"]["ratio_newton_over_pn"]),
                     be_txt(U["f"]["breakeven"]), be_txt(U["wall"]["breakeven"]), g(U["f"]["k_pn_star"]),
                     paid, g(trl["f"]) if trl else "-", g(it["wall"].get("compile_s_first_pass")),
                     "same" if an["same_ranking"] else "DIFFER (f %s; wall %s)" % (an["ranking_f"], an["ranking_wall"]),
                     "; ".join(r["failed"]) or "ok"))
        for m, key in (("picard", "P"), ("picard_nn2", "PN"), ("newton", "NJ")):
            for j, x in enumerate(r["priced"][key]):
                csvrows.append(dict(cell=it.get("cell"), case=it["case"], dt=it["dt"], arm=r["arm"], step=it["step"],
                                    method=m, k=j, f=x["f"], n_f=x["n_f"], wall=x["wall"], feat_excluded_f=x["feat_excluded"],
                                    feat_wall=x.get("feat_wall", ""), bk_excluded_f=x["bk_excluded"],
                                    nn_arith_f=x["nn_arith"], nn_timed_f=x["nn_timed"], coverage=x["coverage"]))
        for tag, x in (("picard_nn2_rejected_last_pass", r["priced"]["pn_rejected_last_pass"]),
                       ("whole_step_as_paid", r["priced"]["step_total"])):
            if x:
                csvrows.append(dict(cell=it.get("cell"), case=it["case"], dt=it["dt"], arm=r["arm"], step=it["step"],
                                    method=tag, k=-1, f=x["f"], n_f=x["n_f"], wall=x["wall"],
                                    feat_excluded_f=x["feat_excluded"], feat_wall="", bk_excluded_f=x["bk_excluded"],
                                    nn_arith_f=x["nn_arith"], nn_timed_f=x["nn_timed"], coverage=x["coverage"]))
        x = r["priced"]["N0"]
        csvrows.append(dict(cell=it.get("cell"), case=it["case"], dt=it["dt"], arm=r["arm"], step=it["step"],
                            method="newton_setup_c_N0", k=-1, f=x["f"], n_f=x["n_f"], wall=x["wall"],
                            feat_excluded_f=x["feat_excluded"], feat_wall="", bk_excluded_f=x["bk_excluded"],
                            nn_arith_f=x["nn_arith"], nn_timed_f=x["nn_timed"], coverage=x["coverage"]))
    # consistency (L003): the curve value at k_conv equals the table value (identity_ok, counted in 'checks'); f and wall
    # rank the methods the same way or the row says DIFFER; coverage T_model / wall per pass as the independent diagnostic
    cov = [x["coverage"] for r in rows if r["priced"] for k in ("P", "PN", "NJ") for x in r["priced"][k] if _fin(x["coverage"])]
    L += ["", "## Consistency checks (before any verdict, L003)", "",
          "- Cumulative-cost identity C(k_conv) = c0 + sum of the per-pass costs = the table value: %d of %d measured steps pass "
          "in every unit and method." % (sum(1 for r in rows if r["analysis"] and not any("identity" in b for b in r["failed"])),
                                         sum(1 for r in rows if r["analysis"])),
          "- f-equivalents and wall rank the three methods the same way on %d of %d steps (the others say DIFFER above)." % (
              sum(1 for r in rows if r["analysis"] and r["analysis"]["same_ranking"]), sum(1 for r in rows if r["analysis"])),
          "- Independent diagnostic: coverage = priced model time / measured wall per pass, median %s, range %s to %s over "
          "%d passes (the f-equivalent prices are component timings; a coverage far from 1 means the prices do not "
          "describe the measured passes)." % (g(np.median(cov)) if cov else "n/a", g(min(cov)) if cov else "n/a",
                                               g(max(cov)) if cov else "n/a", len(cov))]
    with open(os.path.join(md, "BREAKEVEN_3D.md"), "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    E = ["# Cost at equal error against the reference, competitors included", "",
         "Per measured step: u_ref = RK3 from u_n at h_RK3 / 4 (the case reference rule; its own error |u_ref(h/4) - "
         "u_ref(h/8)| in the column 'reference error'). Levels: the Picard + NN2 accepted state's error and the lowest error "
         "Newton reaches. Three-step methods: pass work only, and with the step's fixed overhead (predictor, estimate, "
         "history; from the production step ledger, attempt 0 accepted with no retry). RK3 / ARK3: the 1-D cost_at rule on "
         "their sub-step ladder over [t_n, t_n + dt] from u_n (cheapest stable run meeting the level, capped by log-log "
         "interpolation; never extrapolated).", "",
         "| case | dt | arm | t_n | level | e | reference error | unit | Picard | Picard + NN2 | Newton | Picard + NN2 with "
         "overhead | RK3 | ARK3 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["analysis"]:
            continue
        it = r["item"]
        for lv in r["analysis"]["equal_error_ref"]:
            for u in UNITS:
                d = lv["units"][u]
                E.append("| %s | %.4g | %s | %.4g | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    it["words"], it["dt"], r["arm"], it["t"], lv["level"], g(lv["e"]), g(lv["ref_own_error"]), UNIT[u],
                    g(d["picard"]["pass_only"]), g(d["picard_nn2"]["pass_only"]), g(d["newton"]["pass_only"]),
                    g(d["picard_nn2"]["with_overhead"]),
                    ("%s (%s)" % (g(d["rk3"]["cost"]), d["rk3"]["how"])) if "rk3" in d else "not run",
                    ("%s (%s)" % (g(d["ark3"]["cost"]), d["ark3"]["how"])) if "ark3" in d else "not run (no ARK3 on ORCD)"))
    with open(os.path.join(md, "COST_AT_EQUAL_ERROR_3D.md"), "w", newline="\n") as fh:
        fh.write("\n".join(E) + "\n")
    cdir = os.path.join(out, "csv", C.CAMPAIGN)
    os.makedirs(cdir, exist_ok=True)
    cols = ["cell", "case", "dt", "arm", "step", "method", "k", "f", "n_f", "wall", "feat_excluded_f", "feat_wall",
            "bk_excluded_f", "nn_arith_f", "nn_timed_f", "coverage"]
    with open(os.path.join(cdir, "per_pass_costs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for x in csvrows:
            w.writerow(x)
    C.dump(os.path.join(out, "json", C.CAMPAIGN, "breakeven_3d.json"),
           [dict(arm=r["arm"], file=r["file"], failed=r["failed"], priced=r["priced"],
                 analysis=None if r["analysis"] is None else {k: v for k, v in r["analysis"].items()}) for r in rows])
    nfig = 0
    if plots:
        caps = ["# Captions", ""]
        groups = {}
        for r in rows:
            groups.setdefault((r["arm"], r["item"].get("cell") or r["item"]["case"]), []).append(r)
        for (arm, cell), grp in sorted(groups.items()):
            for kind in KINDS:
                p = os.path.join(out, "png", C.CAMPAIGN, arm, kind, C.cell_tag(cell) + ".png")
                if fig_kind(kind, grp, p):
                    nfig += 1
                    caps.append("## %s/%s/%s" % (arm, kind, os.path.basename(p)))
                    caps.append(caption(kind, grp))
                    caps.append("")
        os.makedirs(os.path.join(out, "png", C.CAMPAIGN), exist_ok=True)
        with open(os.path.join(out, "png", C.CAMPAIGN, "CAPTIONS.md"), "w", newline="\n") as fh:
            fh.write("\n".join(caps) + "\n")
    nbad = sum(1 for r in rows if r["failed"])
    print("== report: %d measured items (%d with a failed check), %d figures, %d selection rows" % (len(rows), nbad, nfig,
                                                                                               len(sel)))
    return 1 if nbad else 0


def caption(kind, grp):
    it0 = grp[0]["item"]
    head = "%s, dt = %.4g, %s. Rows = measured steps (t_n = %s). Left: f-equivalents; right: measured wall (s). " % (
        it0["words"], it0["dt"], C.ARM_WORDS[grp[0]["arm"]], ", ".join(g(r["item"].get("t")) for r in grp
                                                                       if not r["failed"]))
    parts = []
    for r in grp:
        if r["failed"]:
            parts.append("step at t_n = %s not drawn (%s)" % (g(r["item"].get("t")), "; ".join(r["failed"])))
            continue
        U = r["analysis"]["units"]
        parts.append("t_n = %s: k_conv P / PN / N = %s / %s / %s; cost to converge (f) %s / %s / %s, (wall) %s / %s / %s; "
                     "break-even (f) %s" % (
                         g(r["item"]["t"]), kc(U["f"]["picard"]["k_conv"]), kc(U["f"]["picard_nn2"]["k_conv"]),
                         kc(U["f"]["newton"]["k_conv"]), g(U["f"]["picard"]["cost"]), g(U["f"]["picard_nn2"]["cost"]),
                         g(U["f"]["newton"]["cost"]), g(U["wall"]["picard"]["cost"]), g(U["wall"]["picard_nn2"]["cost"]),
                         g(U["wall"]["newton"]["cost"]), be_txt(U["f"]["breakeven"])))
    what = {"cost_at_equal_error": "Cumulative cost C_k against the true error e_k = |u_k - u*| in the scheme norm (the "
                                   "3-D field-weighted norm of the stop tests, raw conservative variables, every cell and "
                                   "field; the raw l2 is in each item json, series e_raw), log-log.",
            "cost_vs_iteration_number": "Cumulative cost C(k) = c_N0 + sum of Newton iteration costs, sum of Picard / "
                                        "Picard + NN2 pass costs, against k (log y).",
            "cost_per_pass": "Per-pass costs: c_P (mean), c_PN (mean over passes with the net called; the feature build "
                             "stacked hatched is EXCLUDED from every cost), c_N (mean, bars = min-max), c_N0, and one RK3 "
                             "step (mean over the ladder).",
            "cost_at_equal_error_vs_reference": "Cost against the error vs the reference u_ref (RK3 h_RK3/4 from u_n); RK3 "
                                                "(and ARK3 when run) as their sub-step ladders over the same interval."}[kind]
    proto = grp[0]["item"].get("wall", {}).get("protocol", "")
    return what + " " + head + " " + "; ".join(parts) + ". Wall: " + proto + "."
