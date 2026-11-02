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
            "picard_pass_counts_equal_but_solve_iterations", "replay_equals_recorded")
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


NAN3 = {"f": float("nan"), "n_f": float("nan"), "wall": float("nan")}
CMETHODS = ("picard", "picard_nn2", "newton")
CLAB = {"picard": "plain Picard (production step, no net)", "picard_nn2": "Picard + NN2 (production step, net in "
        "the loop)", "newton": "Newton (full Jacobian, to its tolerance)"}
NEWTON_OVERHEAD_COMPS = ("pred", "est")                  # the step's predictor and error estimate (rhem3 ledger components)


def price_completed(it, prices):
    """every method's COMPLETED step as paid (spec COST_3D_highq_measure_spec.md section 3), priced: {method: dict(kind,
    cost {f, n_f, wall}, e, e_ref, ..., priced)}.  Picard / Picard + NN2: the replayed production step's whole ledger
    (rejected attempt, retries, sub-steps: all paid) and its measured replay wall; Newton: c_N0 + every iteration
    (converged), wall = the median clock-only repeats.  A step that never completes: cost nan, kind never_completed."""
    sp = nn_specs(it)
    out = {}
    for m, d in (it.get("completed") or {}).items():
        r = {k: v for k, v in d.items() if k not in ("counts", "recorded_counts")}
        r["cost"], r["priced"] = dict(NAN3), None
        if d.get("kind") == "never_completed":
            out[m] = r
            continue
        if m == "newton":
            cnt = it.get("counts_newton_only") or it.get("counts") or {}
            w = it.get("wall_newton_only") or it.get("wall") or {}
            if "c_N0" in cnt and "c_N0" in w:
                N0 = price_set(cnt["c_N0"], prices, sp, w["c_N0"])
                NJ = [price_set(c, prices, sp, x) for c, x in zip(cnt["c_N"], w["c_N"])]
                r["cost"] = {u: N0[u] + sum(x[u] for x in NJ) for u in UNITS}
                r["cost_iterations_only"] = dict(r["cost"])
                ov = newton_overhead(it, prices, sp)
                r["overhead"] = ov
                r["cost"] = {u: r["cost"][u] + ov[u] for u in UNITS}
        else:
            pz = price_set(d["counts"], prices, sp, d.get("wall"))
            r["priced"] = pz
            r["cost"] = {"f": pz["f"], "n_f": pz["n_f"], "wall": pz["wall"]}
            if d.get("recorded_counts"):
                r["recorded_cost"] = {k: v for k, v in price_set(d["recorded_counts"], prices, sp).items()
                                      if k in ("f", "n_f")}
        out[m] = r
    return out


def newton_overhead(it, prices, sp):
    """the work a Newton step pays besides its iterations, so that its as-paid cost has the scope of the production
    step's: the predictor and the error estimate (ledger components 'pred', 'est' of the Picard + NN2 production step
    replayed from the same state) + the new state's f and J f (1 f + 1 jv, as rhem3 forms them).  Wall: its priced model
    time (no separate wall of these pieces exists); f / n_f exact."""
    cnt = (((it.get("completed") or {}).get("picard_nn2") or {}).get("counts")) or {}
    keep = {k: v for k, v in cnt.items() if k.split("|", 1)[0] in NEWTON_OVERHEAD_COMPS}
    keep["main|f"] = keep.get("main|f", 0) + 1
    keep["main|jv"] = keep.get("main|jv", 0) + 1
    pz = price_set(keep, prices, sp)
    return {"f": pz["f"], "n_f": pz["n_f"], "wall": pz["T_model"]}


def price_item(it, prices):
    """per-pass costs of one measured item (1-D breakeven_job.price_item); light / no-series items: the completed steps
    only"""
    if "series" not in it:
        return dict(P=[], PN=[], N0=None, NJ=[], competitors=[], step_total=None, pn_rejected_last_pass=None,
                    completed=price_completed(it, prices))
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
    return dict(P=P, PN=PN, N0=N0, NJ=NJ, competitors=comp, step_total=tot, pn_rejected_last_pass=trail,
                completed=price_completed(it, prices))


# ------------------------------------------------------------------------------------------------ analysis
def analyse(it, pc):
    """curves, k_conv, cost to converge, break-even per unit (1-D breakeven_job.analyse); e = |u_k - u*| (scheme norm)"""
    if "series" not in it:
        return None
    s = it["series"]
    cpn = (pc.get("completed") or {}).get("picard_nn2") or {}
    acc = bool(s["picard_nn2"]["accepted_state_appended"])
    # attempt 0 accepted: the 1-D target (the accepted state's error).  Otherwise (spec section 3) the COMPLETED step as
    # paid: the target is the error of the state the step completed with (retry or sub-step fallback), Picard + NN2's
    # cost to converge is the whole paid step; 'n/a' only for a step that never completes
    # A sub-step-fallback state is not a point of the three-step map, so |u - u*| would be a scheme difference, not a
    # convergence error: on those steps EVERY method is measured against the reference u_ref instead (e_ref)
    ek = "e" if acc else "e_ref"
    e_t = s["picard_nn2"]["e"][-1] if acc else float(cpn.get("e_ref", float("nan")))
    res = dict(e_target=e_t, error_kind=("|u - u*| (scheme norm)" if acc else "|u - u_ref| (scheme norm, RK3 h_RK3/4)"),
               e_floor=it.get("e_floor"), units={}, target_from="attempt 0 accepted state" if acc else
               "completed step (%s) as paid, error vs u_ref" % cpn.get("kind", "missing"), pn_completed_kind=cpn.get("kind"))
    cpl = (pc.get("completed") or {}).get("picard") or {}
    cnw = (pc.get("completed") or {}).get("newton") or {}
    calls = s["picard_nn2"]["net_called"]
    for u in UNITS:
        curves = dict(picard=(0.0, [x[u] for x in pc["P"]]), picard_nn2=(0.0, [x[u] for x in pc["PN"]]),
                      newton=(pc["N0"][u], [x[u] for x in pc["NJ"]]))
        out = {}
        for m, (c0, c) in curves.items():
            if m == "newton" and not acc:                # Newton as paid: its step overhead too (newton_overhead)
                c0 = c0 + float((cnw.get("overhead") or {"f": 0.0, "n_f": 0.0, "wall": 0.0})[u])
            Cm = BC.cumulative(c0, c)
            e = s[m][ek][:len(Cm)]
            k = BC.k_conv(e, e_t)
            out[m] = dict(C=Cm, c0=c0, c=c, k_conv=k, cost=BC.cost_to_converge(Cm, k),
                          lowest_e=min([x for x in e if _fin(x)], default=float("nan")),
                          cost_at_target=BC.cost_at_error(e, Cm, e_t))
            out[m]["identity_ok"] = BC.identity_ok(Cm, c0, c, k, out[m]["cost"])
        if not acc:                                      # the completed step as paid replaces the (rejected) pass curve
            paid = float((cpn.get("cost") or NAN3)[u])
            out["picard_nn2"] = dict(C=[0.0, paid], c0=paid, c=[], k_conv=None, cost=paid, completed=cpn.get("kind"),
                                     lowest_e=float(cpn.get("e", float("nan"))), cost_at_target=paid, identity_ok=True,
                                     attempt0_pass_cost=(BC.cumulative(0.0, curves["picard_nn2"][1])[-1]
                                                         if curves["picard_nn2"][1] else 0.0))
            # plain Picard charged for its stop cost: its own production step as paid, if it reaches the target
            pe, pcost = cpl.get("e_ref"), float((cpl.get("cost") or NAN3)[u])
            hit = _fin(pe) and _fin(e_t) and float(pe) <= e_t
            out["picard"] = dict(out["picard"], series_cost=out["picard"]["cost"], series_k_conv=out["picard"]["k_conv"],
                                 k_conv=None, cost=pcost if hit else float("nan"), completed=cpl.get("kind"),
                                 how=("completed step as paid (%s)" % cpl.get("kind")) if hit else
                                 "its completed step does not reach e_target (%s)" % g(pe), identity_ok=True)
        out["as_paid"] = {m: float((((pc.get("completed") or {}).get(m) or {}).get("cost") or NAN3)[u]) for m in CMETHODS}
        be = BC.breakeven(out["newton"]["C"], out["picard_nn2"]["cost"])
        if out["newton"]["k_conv"] is None:              # Newton never gets to the target error at this dt
            be = dict(exists=None, n_star=float("nan"), tie=False, extrapolated=False,
                      reason="Newton does not reach e_target at this dt (its lowest %s)" % g(out["newton"]["lowest_e"]))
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
    comp = pc.get("completed") or {}
    acc = bool(s["picard_nn2"]["accepted_state_appended"])
    lv = []
    for m, name in (("picard_nn2", "Picard + NN2 completed step"), ("picard", "plain Picard completed step")):
        e_ = (comp.get(m) or {}).get("e_ref")
        if _fin(e_):
            lv.append((name, float(e_)))
    if not lv and acc and _fin(s["picard_nn2"]["e_ref"][-1]):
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
                if m == "picard_nn2" and not acc:          # no usable pass curve: attempt 0 was rejected
                    d[m] = dict(pass_only=float("nan"), with_overhead=float("nan"))
                    continue
                Cm = an["units"][u][m]["C"]
                c = BC.cost_at_error(s[m]["e_ref"][:len(Cm)], Cm, L)
                d[m] = dict(pass_only=c, with_overhead=(c + ov) if (_fin(c) and _fin(ov)) else float("nan"))
            for m in ("picard", "picard_nn2"):            # the completed step as paid: one point (e_ref, paid cost)
                x = comp.get(m) or {}
                e_, c_ = x.get("e_ref"), (x.get("cost") or NAN3)[u]
                hit = _fin(e_) and float(e_) <= L
                d[m + "_paid"] = dict(cost=float(c_) if (hit and _fin(c_)) else float("nan"), kind=x.get("kind"),
                                      how="reached" if hit else ("never completed" if x.get("kind") == "never_completed"
                                                                 else "not reached (its error %s)" % g(e_)))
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


def paid_identity(pc):
    """L003: the replayed step priced (f) == the recorded step priced (f): the ledgers differ only by the recorder's
    kappa, which is a feature build (excluded from f), so the two must be equal"""
    x = ((pc or {}).get("completed") or {}).get("picard_nn2") or {}
    a, b = (x.get("cost") or {}).get("f"), (x.get("recorded_cost") or {}).get("f")
    if not (_fin(a) and _fin(b)):
        return []
    return [] if abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b))) else [
        "paid identity: replay %s f != recorded %s f" % (g(a, 12), g(b, 12))]


def failed_checks(it, an=None):
    if "skip" in it:
        return [it["skip"]]
    if it.get("light"):                                  # second net arm: the completed step only
        x = (it.get("completed") or {}).get("picard_nn2") or {}
        return [] if x.get("replay_equals_recorded") else ["replay_equals_recorded"]
    # items written before the replay check existed (run_reuse) carry no such key: not required of them
    req = [k for k in REQUIRED if k != "replay_equals_recorded" or k in it["checks"]]
    if an is None:
        return [k for k in req if not it["checks"].get(k, False)]
    bad = [k for k in req if not it["checks"].get(k, False)]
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
    rows = [r for r in group if not r["failed"] and r["analysis"]]
    if not rows:
        return False
    fig, ax = _grid(rows, plt)
    for i, r in enumerate(rows):
        it, an, pc = r["item"], r["analysis"], r["priced"]
        for j, u in enumerate(("f", "wall")):
            a = ax[i][j]
            if kind == "cost_at_equal_error":
                for m in METHODS:
                    if m == "picard_nn2" and not it["attempt0"]["accepted"]:
                        continue                         # attempt 0 rejected: its completed step is drawn below
                    pts = [(x, c) for x, c in zip(it["series"][m]["e"][1:], an["units"][u][m]["C"][1:])
                           if _fin(x) and x > 0 and _fin(c) and c > 0]
                    if pts:
                        a.loglog(*zip(*pts), ms=4, label=LAB[m], **STY[m])
                _completed_points(a, pc, u, "e", i == 0 and j == 0)
                a.set_xlabel(r"true error $e_k=\|u_k-u^\ast\|$")
                a.set_ylabel(r"cumulative cost $C_k$, " + UNIT[u])
                a.set_title(r"$C_k$ [%s] against $e_k$, $t_n=%.4g$" % (UNIT[u], it["t"]), fontsize=9)
            elif kind == "cost_vs_iteration_number":
                for m in METHODS:
                    if m == "picard_nn2" and not it["attempt0"]["accepted"]:
                        continue                         # no pass curve: the completed step is in COMPLETED_STEPS_3D.md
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
                    if m == "picard_nn2" and not it["attempt0"]["accepted"]:
                        continue
                    pts = [(x, c) for x, c in zip(it["series"][m]["e_ref"][1:], an["units"][u][m]["C"][1:])
                           if _fin(x) and x > 0 and _fin(c) and c > 0]
                    if pts:
                        a.loglog(*zip(*pts), ms=4, label=LAB[m], **STY[m])
                _completed_points(a, pc, u, "e_ref", i == 0 and j == 0)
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


CSTY = {"picard": dict(color="#444444", marker="*", ms=11, ls="none"),
        "picard_nn2": dict(color="#1f6fd1", marker="*", ms=11, ls="none"),
        "newton": dict(color="#2a9d8f", marker="P", ms=9, ls="none")}


def _completed_points(a, pc, u, ekey, legend):
    """the completed steps as paid: one point per method (cost, error); finite positive only (L016)"""
    for m in CMETHODS:
        x = (pc.get("completed") or {}).get(m) or {}
        e_, c_ = x.get(ekey), (x.get("cost") or NAN3)[u]
        if _fin(e_) and float(e_) > 0 and _fin(c_) and float(c_) > 0:
            a.loglog([float(e_)], [float(c_)], label=(CLAB[m] + ", completed step as paid") if legend else None,
                     **CSTY[m])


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
            if "skip" not in it or it.get("completed"):
                try:
                    prices = prices_for(it) if prices_for else load_prices(out, it)[0]
                    r["priced"] = price_item(it, prices)
                    r["analysis"] = analyse(it, r["priced"]) if "skip" not in it else None
                except (ValueError, FileNotFoundError, KeyError) as e:     # PricingError / PriceCoverageError are ValueErrors
                    perr = "pricing failed: %s: %s" % (type(e).__name__, e)
                    r["priced"] = r["analysis"] = None
            r["failed"] = failed_checks(it, r["analysis"]) + ([perr] if perr else []) + paid_identity(r["priced"])
            rows.append(r)
    return rows


def selection_md(out):
    d = os.path.join(out, "json", C.CAMPAIGN, "select")
    L = ["# Selection: which (case, dt) cells are high-q", "",
         "Rule (pre-registered, the 1-D rule): HIGH-q iff plain Picard (rules g7, no net) had an attempt rejected by a pass "
         "rate > 1, or by the 60-pass cap, or q_map >= %s. q_map = median over formula attempts of the median over passes "
         "k >= 1 of the secant |d_k| / |d_(k-1)| (a secant, not the true contraction; the true q_exact = e_(k+1) / e_k of "
         "the measured steps is in BREAKEVEN_3D.md)." % C.Q_SELECT, "",
         "High-q study cells (kind hq, spec COST_3D_highq_measure_spec.md): the 3-D NN1 rule (Sanaa 30 Oct) decides: q > 1 "
         "= rate > 1 rejections in >= %g %% of the formula steps; CFL > 1 = the acoustic CFL at u_0 > %s (a test case has "
         "no design rung value). Columns 'NN1 rule' give that verdict and its numbers; 'pre-registered' = in the list "
         "fixed before the job (c3d.HQ_CELLS, from %s)." % (100 * C.HQ_Q_FRAC, C.HQ_CFL_TOL, C.HQ_SOURCE), "",
         "| cell | case | dt | h_RK3 | Nt | status | q_map | largest secant | high-q | why | rate > 1 rejects | cap rejects | "
         "sub-step fallbacks | NN1 rule: steps with a rate > 1 rejection | acoustic CFL at u_0 | NN1 rule high-q | "
         "pre-registered (confirmed) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                rows.append(C.load(os.path.join(d, f)))
    for s in rows:
        c = s["counters"]
        n1 = s.get("nn1_rule") or {}
        pre = s.get("pre_registered")
        L.append("| %s | %s | %.4g | %.4g | %d | %s | %s | %s | %s | %s | %d | %d | %d | %s | %s | %s | %s |" % (
            s["cell"], s["words"], s["dt"], s["h_rk3"], s["Nt"], s["status"], g(s["q_map"]), g(s["rho_max"]),
            "yes" if s["high_q"] else "no", "; ".join(s["why"]) or "-", c["n_reject_rate_gt1"], c["n_reject_cap"],
            c["n_subfb"], ("%d of %d (%s %%)" % (n1["n_rate_reject"], n1["n_steps"], g(100 * n1["q_frac"])))
            if n1 else "-", g(s.get("acoustic_cfl_u0")), ("yes" if n1.get("high_q") else "no") if n1 else "-",
            ("yes (%s)" % ("confirmed" if s.get("pre_registered_confirmed") else "NOT confirmed")) if pre else "no"))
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
         "accepted state of attempt 0; when attempt 0 was rejected (spec COST_3D_highq_measure_spec.md section 3) the step is "
         "taken AS PAID and COMPLETED: e_target = the error of the state the production step completed with (a later "
         "attempt, or the sub-step fallback), and Picard + NN2's cost to converge = that whole paid step (the rejected "
         "attempt, retries and every sub-step; its wall = the median of %d replays of the production step from the "
         "recorded state, 1 warm-up, no recorder); 'n/a' only for a step that never completes (counted in "
         "FALLBACK_3D.md). k_conv = the first k with e_k <= e_target. Plain Picard's k_conv / cost use its 60-pass "
         "series; its OWN production step as paid is the last column. " % C.REPLAY_REPS +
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
         "whole step as paid (f, n_f) | rejected last pass (f) | compile (s, apart) | f vs wall rank | checks | "
         "step right after a fallback | e_target from | plain Picard as paid (f, wall s; how it completed) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csvrows = []
    for r in rows:
        it, an = r["item"], r["analysis"]
        if it.get("light"):
            continue                                     # the second net arm: completed steps only (COMPLETED_STEPS_3D.md)
        if an is None:
            L.append("| %s | %.4g | %s | %s | - | - | - | - | - | - | - | - | - | - | - | - | - | - | %s | %s | - | - |" % (
                it["words"], it["dt"], r["arm"], g(it.get("t")), "; ".join(r["failed"]),
                "yes" if it.get("after_fallback") else "no"))
            continue
        U = an["units"]
        tot, trl = r["priced"]["step_total"], r["priced"]["pn_rejected_last_pass"]
        paid = ("%s, %s" % (g(tot["f"]), tot["n_f"])) if tot else "n/a"
        L.append("| %s | %.4g | %s | %.4g | %s | %s | %s / %s / %s | %s / %s / %s | %s / %s / %s | %s / %s / %s | %s, %s | "
                 "%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                     it["words"], it["dt"], r["arm"], it["t"], "accepted" if it["attempt0"]["accepted"] else
                     "rejected (%s)" % it["attempt0"].get("reason"), g(q_exact(it)),
                     kc(U["f"]["picard"]["k_conv"]), kc(U["f"]["picard_nn2"]["k_conv"]) if it["attempt0"]["accepted"]
                     else "completed (%s)" % an.get("pn_completed_kind"), kc(U["f"]["newton"]["k_conv"]),
                     g(U["f"]["picard"]["cost"]), g(U["f"]["picard_nn2"]["cost"]), g(U["f"]["newton"]["cost"]),
                     g(U["n_f"]["picard"]["cost"]), g(U["n_f"]["picard_nn2"]["cost"]), g(U["n_f"]["newton"]["cost"]),
                     g(U["wall"]["picard"]["cost"]), g(U["wall"]["picard_nn2"]["cost"]), g(U["wall"]["newton"]["cost"]),
                     g(U["f"]["ratio_newton_over_pn"]), g(U["wall"]["ratio_newton_over_pn"]),
                     be_txt(U["f"]["breakeven"]), be_txt(U["wall"]["breakeven"]), g(U["f"]["k_pn_star"]),
                     paid, g(trl["f"]) if trl else "-", g(it["wall"].get("compile_s_first_pass")),
                     "same" if an["same_ranking"] else "DIFFER (f %s; wall %s)" % (an["ranking_f"], an["ranking_wall"]),
                     "; ".join(r["failed"]) or "ok", "yes" if it.get("after_fallback") else "no", an.get("target_from"),
                     _paid_txt(r["priced"], "picard")))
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
         "Completed steps as paid (spec section 3): 'Picard as paid' and 'Picard + NN2 as paid' are the production steps "
         "(rejected attempts, retries, sub-step fallbacks: all paid) with the error of the state they completed with; "
         "one point each, so 'reached' iff that error <= the level. Levels: the error of each completed step and the "
         "lowest error Newton reaches. 'Picard + NN2' (pass curve) is n/a on steps whose attempt 0 was rejected.", "",
         "| case | dt | arm | t_n | step right after a fallback | level | e | reference error | unit | Picard | Picard as "
         "paid | Picard + NN2 | Picard + NN2 as paid | Newton | Picard + NN2 with overhead | RK3 | ARK3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["analysis"]:
            continue
        it = r["item"]
        for lv in r["analysis"]["equal_error_ref"]:
            for u in UNITS:
                d = lv["units"][u]
                pd = lambda m: "%s (%s)" % (g(d[m]["cost"]), d[m]["how"]) if m in d else "-"   # noqa: E731
                E.append("| %s | %.4g | %s | %.4g | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    it["words"], it["dt"], r["arm"], it["t"], "yes" if it.get("after_fallback") else "no", lv["level"],
                    g(lv["e"]), g(lv["ref_own_error"]), UNIT[u],
                    g(d["picard"]["pass_only"]), pd("picard_paid"), g(d["picard_nn2"]["pass_only"]), pd("picard_nn2_paid"),
                    g(d["newton"]["pass_only"]),
                    g(d["picard_nn2"]["with_overhead"]),
                    ("%s (%s)" % (g(d["rk3"]["cost"]), d["rk3"]["how"])) if "rk3" in d else "not run",
                    ("%s (%s)" % (g(d["ark3"]["cost"]), d["ark3"]["how"])) if "ark3" in d else "not run (no ARK3 on ORCD)"))
    with open(os.path.join(md, "COST_AT_EQUAL_ERROR_3D.md"), "w", newline="\n") as fh:
        fh.write("\n".join(E) + "\n")
    with open(os.path.join(md, "COMPLETED_STEPS_3D.md"), "w", newline="\n") as fh:
        fh.write("\n".join(completed_md(rows)) + "\n")
    with open(os.path.join(md, "FALLBACK_3D.md"), "w", newline="\n") as fh:
        fh.write("\n".join(fallback_md(out, rows)) + "\n")
    for r in rows:                                       # the completed steps as paid, every method, in the csv too
        it = r["item"]
        for m, x in ((r["priced"] or {}).get("completed") or {}).items():
            pz = x.get("priced") or {}
            csvrows.append(dict(cell=it.get("cell"), case=it["case"], dt=it["dt"], arm=r["arm"], step=it["step"],
                                method="completed_step_as_paid:%s:%s" % (m, x.get("kind")), k=-1, f=x["cost"]["f"],
                                n_f=x["cost"]["n_f"], wall=x["cost"]["wall"], feat_excluded_f=pz.get("feat_excluded", ""),
                                feat_wall="", bk_excluded_f=pz.get("bk_excluded", ""), nn_arith_f=pz.get("nn_arith", ""),
                                nn_timed_f=pz.get("nn_timed", ""), coverage=pz.get("coverage", "")))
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


def _paid_txt(pc, m):
    x = ((pc or {}).get("completed") or {}).get(m)
    if not x:
        return "-"
    if x.get("kind") == "never_completed":
        return "never completed"
    return "%s, %s; %s" % (g(x["cost"]["f"]), g(x["cost"]["wall"]), x.get("kind"))


def completed_md(rows):
    """COMPLETED_STEPS_3D.md: every measured step, every method's completed step as paid (spec section 3)"""
    L = ["# COMPLETED_STEPS_3D: every measured step, each method's step COMPLETED and AS PAID", "",
         "Spec experiments/S5_3d/spec/COST_3D_highq_measure_spec.md v1 section 3. One row per (case, dt, arm, step); never "
         "pooled. 'how' = accepted (attempt 0 accepted), retry (a later attempt of the formula accepted), fallback (the "
         "macro step redone by sub-steps), never completed (the sub-steps failed too: the run fails; counted in "
         "FALLBACK_3D.md). Cost as paid = the production step's whole ledger (every attempt, retry, rejected pass, "
         "sub-step), replayed from the recorded state: f-equivalents (feature builds and bookkeeping excluded, net forward "
         "at its arithmetic price, excluded amount in its own column), raw f count, and the measured wall (1 warm-up + "
         "median of %d device-synchronised replays, no recorder; compile apart). Newton = c_N0 + every iteration to its "
         "tolerance (wall = median of %d clock-only repeats). e = |u - u*| (scheme norm; u* = the full-Jacobian Newton "
         "root of the step map), e_ref = |u - u_ref| (u_ref = RK3 from u_n at h_RK3 / 4; its own error |u_ref(h/4) - "
         "u_ref(h/8)| in 'reference error'). 'replay = record' = the counted replay's end state and ledger equal the "
         "recorded run's (kappa keys apart: the recorder evaluates kappa per pass row). Plain Picard's and Newton's "
         "steps start from the Picard + NN2 arm's own history (as in 1-D); the second net arm (light) has its own "
         "history and only its Picard + NN2 step." % (C.REPLAY_REPS, C.NEWTON_REPS), "",
         "Newton's e is 0 by construction (u* is its own root). Newton's as-paid cost includes the step's own overhead "
         "(predictor and error estimate of the production step from the same state, + the new state's f and J f; its "
         "wall part is the priced model time); 'iterations only' is shown apart.", "",
         "| case | dt | arm | step | t_n | right after a fallback | method | how | cost f | f evaluations | excluded "
         "feature build (f) | wall (s): median (mean, min, max) | excluded feature build wall (s) | compile (s, apart) | "
         "Newton iterations only (f) | e | e_ref | reference error | replay = record |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        it, pc = r["item"], r["priced"]
        comp = (pc or {}).get("completed") or {}
        if not comp:
            L.append("| %s | %.4g | %s | %s | %s | %s | - | %s | - | - | - | - | - | - | - | - | - | - | - |" % (
                it["words"], it["dt"], r["arm"], it.get("step"), g(it.get("t")),
                "yes" if it.get("after_fallback") else "no", "; ".join(r["failed"]) or "no completed-step record"))
            continue
        for m in CMETHODS:
            if m not in comp:
                continue
            x = comp[m]
            pz = x.get("priced") or {}
            mm = x.get("wall_mean_min_max") or []
            wtxt = g(x["cost"]["wall"]) + ((" (%s, %s, %s)" % tuple(g(v) for v in mm)) if len(mm) == 3 else "")
            L.append("| %s | %.4g | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                it["words"], it["dt"], r["arm"], it.get("step"), g(it.get("t")),
                "yes" if it.get("after_fallback") else "no", CLAB[m],
                x.get("kind") if x.get("kind") != "never_completed" else "never completed (%s)" % x.get("why"),
                g(x["cost"]["f"]), g(x["cost"]["n_f"], 6), g(pz.get("feat_excluded")), wtxt,
                g(x.get("wall_feat_excluded")), g(x.get("compile_s")),
                g((x.get("cost_iterations_only") or {}).get("f")) if m == "newton" else "-",
                ("0 (by construction)" if (m == "newton" and _fin(x.get("e"))) else g(x.get("e"))), g(x.get("e_ref")),
                g((it.get("reference") or {}).get("e_ref_own")),
                "-" if m != "picard_nn2" else ("yes" if x.get("replay_equals_recorded") else "NO (%s)" % g(
                    x.get("replay_state_relerr")))))
    return L


def fallback_md(out, rows):
    """FALLBACK_3D.md: per (case, dt, arm) -- the fraction of steps that fell back and their share of the paid cost
    (spec section 3), from every formula step of the recorded run (the done record's per-step ledgers, priced) and from
    the measured completed steps (f and wall)"""
    L = ["# FALLBACK_3D: per (case, dt, arm), sub-step fallbacks and their cost share", "",
         "Spec experiments/S5_3d/spec/COST_3D_highq_measure_spec.md v1 section 3. Per (case, dt) and arm, never pooled. "
         "'recorded run' = every formula step of the arm's own march (its step ledgers priced in f-equivalents; kappa "
         "booked as a feature build, norms as bookkeeping); 'measured' = the steps measured here (cost as paid in f and "
         "measured wall, COMPLETED_STEPS_3D.md). Cost share = the fallback steps' paid cost / every step's paid cost. "
         "'never completed' = formula steps planned minus completed (the run failed). Steps right after a fallback are "
         "kept and counted apart.", "",
         "| case | dt | arm | method | formula steps planned | completed | never completed | fallback steps | fallback "
         "fraction | retry steps | steps right after a fallback | fallback cost share (f) | fallback cost share (wall) | "
         "source |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    base = os.path.join(out, "json", C.CAMPAIGN)
    groups = {}
    for r in rows:
        groups.setdefault((r["arm"], r["item"].get("cell")), []).append(r)
    for arm in C.ARMS:
        dd = os.path.join(base, arm, "done")
        if not os.path.isdir(dd):
            continue
        for f in sorted(os.listdir(dd)):
            if not f.endswith(".json"):
                continue
            dn = C.load(os.path.join(dd, f))
            ps = dn.get("per_step") or []
            grp = groups.get((arm, dn.get("cell")), [])
            prices = None
            if grp:
                try:
                    prices = load_prices(out, grp[0]["item"])[0]
                except (ValueError, FileNotFoundError, KeyError):
                    prices = None
            words, dt = dn.get("words", dn.get("cell")), dn.get("dt", float("nan"))
            if ps:
                fsum = {"all": 0.0, "fb": 0.0}
                ok = prices is not None
                for x in ps:
                    if ok:
                        try:
                            v = price_set(x["counts"], prices, nn_specs(grp[0]["item"]))["f"]
                        except (ValueError, KeyError):
                            ok = False
                            continue
                        fsum["all"] += v
                        if x["completed"] == "fallback":
                            fsum["fb"] += v
                nfb = sum(1 for x in ps if x["completed"] == "fallback")
                L.append("| %s | %.4g | %s | %s | %s | %d | %s | %d | %s | %d | %d | %s | - | recorded run (arm's own march) |" % (
                    words, dt, arm, "Picard + NN2" if arm != "plain" else "plain Picard", dn.get("n_formula_planned", "-"),
                    len(ps), dn.get("n_never_completed", "-"), nfb, g(nfb / len(ps)),
                    sum(1 for x in ps if x["completed"] == "retry"), sum(1 for x in ps if x["after_fallback"]),
                    g(fsum["fb"] / fsum["all"]) if (ok and fsum["all"] > 0) else "n/a (unpriced)"))
            for m in CMETHODS:
                pts = [((rr["priced"] or {}).get("completed") or {}).get(m) for rr in grp]
                pts = [x for x in pts if x]
                if not pts:
                    continue
                done_ = [x for x in pts if x.get("kind") != "never_completed"]
                fb = [x for x in done_ if x.get("kind") == "fallback"]
                sh = {}
                for u in ("f", "wall"):
                    tot = [x["cost"][u] for x in done_]
                    sh[u] = (math.fsum(x["cost"][u] for x in fb) / math.fsum(tot)) if (
                        tot and all(_fin(v) for v in tot) and math.fsum(tot) > 0) else float("nan")
                L.append("| %s | %.4g | %s | %s | %d measured | %d | %d | %d | %s | %d | %d | %s | %s | measured steps |" % (
                    words, dt, arm, CLAB[m], len(pts), len(done_), len(pts) - len(done_), len(fb),
                    g(len(fb) / len(done_)) if done_ else "n/a", sum(1 for x in done_ if x.get("kind") == "retry"),
                    sum(1 for rr in grp if rr["item"].get("after_fallback")), g(sh["f"]), g(sh["wall"])))
    return L


def caption(kind, grp):
    grp = [r for r in grp if r["analysis"]]
    if not grp:
        return ""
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
    if kind in ("cost_at_equal_error", "cost_at_equal_error_vs_reference"):
        what += (" Stars / cross: each method's step COMPLETED and AS PAID (the production step with its rejected attempt, "
                 "retries and sub-step fallback; Newton to its tolerance), at the error of the state it completed with. On "
                 "steps whose attempt 0 was rejected Picard + NN2 has no pass curve, only its completed step.")
    proto = grp[0]["item"].get("wall", {}).get("protocol", "")
    return what + " " + head + " " + "; ".join(parts) + ". Wall: " + proto + "."
