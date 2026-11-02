"""cond3d_report.py -- tables, checks and figures of the 3-D conduction sweep (spec
experiments/S5_3d/spec/CONDUCTION_SWEEP_3D_spec.md v1, sections 1-3).  No jax.

Reads OUT/json/conduction_sweep_3d/<cell>/{prep, prices, ref, rk3}.json and <arm>/r<i>.json; writes
  OUT/md/conduction_sweep_3d/{CELLS_3D, RESULTS_3D, RK3_STABILITY_3D, VERDICT_3D, CHECKS_3D}.md
  OUT/csv/conduction_sweep_3d/results.csv, OUT/json/conduction_sweep_3d/report.json
  OUT/png/conduction_sweep_3d/<kind>/<case>.png (+ fields/<cell>.png) and OUT/png/conduction_sweep_3d/CAPTIONS.md
Every number per (case, F, dt): nothing is pooled.  Costs in both units (f-equivalents and plain wall) and the raw f count.
Equal error: RK3's cost at the arm's own end-of-window error (c3d.cost_at_ladder, the 1-D cost_at rule, on the RK3 rungs
marched over the whole window).  Win (pre-registered, spec section 3): wall ratio < 1 at equal error on >= 2 dt of one F.
RKL2: an ANALYTIC estimate, never run (spec section 2)."""
import csv
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import cond3d as K  # noqa: E402

UNITS = ("f", "wall")
ARMS = K.ARMS
COV_LO, COV_HI = 0.3, 3.0            # priced model time / measured wall outside this band: flagged (unit consistency)
REF_MARGIN = 0.1                     # the reference's own error must be <= 0.1 x the arm's error, else 'reference-limited'


def _fin(x):
    return K._fin(x)


def g(x, n=3):
    return ("%." + str(n) + "g") % x if _fin(x) else "n/a"


def _C():
    return K._C()


def nn_specs(it):
    ni = it.get("net") or {}
    if not ni.get("name"):
        return {}
    return {"nn[%s]" % ni["name"]: dict(macs_per_point=int(ni["macs_per_point"]), tanh_per_point=int(ni["tanh_per_point"]),
                                        points=int(it["points"]))}


def price(counts, prices, specs=None, wall=None):
    """one count set ('comp|key' dict) -> {f, f_no_start, start, n_f, wall, T_model, coverage, feat_excl, bk_excl}"""
    from integrators.tools import cost3d as CO
    r = CO.cost_fields(_C().unck(counts), prices, wall=wall, nn_specs=specs or {})
    st = float(r.get("C_start", 0.0))
    return dict(f=float(r["Cmeas"]), f_no_start=float(r["Cmeas"]) - st, start=st, n_f=int(r["f_count"]),
                wall=float(wall) if wall is not None else float("nan"), T_model=float(r["T_model"]),
                coverage=float(r["coverage"]), feat_excl=float(r["C_feat_excluded"]),
                bk_excl=float(r["C_bookkeeping_excluded"]), nn_arith=float(r["C_nn_arith"]))


def rkl2_stages(dt, dt_fe):
    """RKL2 (Meyer, Balsara & Aslam 2014): s stages cover a super-step dt <= dt_FE (s^2 + s - 2) / 4, dt_FE = 2 / rho(L)
    (forward Euler on the conduction operator); the smallest such s (>= 2)"""
    if not (_fin(dt) and _fin(dt_fe) and dt_fe > 0):
        return float("nan")
    s = 2
    while dt_fe * (s * s + s - 2) / 4.0 < dt:
        s += 1
    return s


def rkl2_estimate(Nt, dt, dt_fe, prices):
    """the analytic RKL2 cost of the window in f-equivalents (ESTIMATE, not run): per step one RK3 step of the flow part at
    the same dt (3 f; valid while the acoustic CFL <= the RK3 limit, true on this ladder <= 0.8) + s RKL2 stages, each one
    conduction-operator evaluation priced as one heat-Jacobian application (L_apply / f of this cell's table)"""
    s = rkl2_stages(dt, dt_fe)
    pl = prices.get("L_apply")
    pf = prices.get("f")
    if not (_fin(s) and _fin(pl) and _fin(pf) and pf > 0):
        return dict(s=s, f=float("nan"), stage_f=float("nan"))
    st = float(pl) / float(pf)
    return dict(s=s, stage_f=st, f=float(Nt) * (3.0 + s * st))


# ------------------------------------------------------------------------------------------------ collect
def collect(out):
    """{cell: dict(prep, prices_table, prices, ref, rk3, items {arm: {i: item}}, failed [..])}"""
    from integrators.tools import cost3d as CO
    res = {}
    for cell in K.cells():
        d = os.path.join(out, "json", K.CAMPAIGN, K.tag(cell))
        c = dict(cell=cell, case=cell.split(":")[0], F=int(cell.split(":")[1]), prep=None, prices=None, ref=None, rk3=None,
                 items={}, failed=[])
        if not os.path.isdir(d):
            res[cell] = c
            continue
        for name in ("prep", "prices", "ref", "rk3"):
            p = os.path.join(d, name + ".json")
            if K.done(p):
                c[name] = K.load(p)
            elif os.path.exists(p.replace(".json", ".failed.json")):   # a failure a later complete record superseded is
                c["failed"].append(K.load(p.replace(".json", ".failed.json")))   # not reported
        if c["prices"]:
            try:
                c["price_dict"] = CO.load_prices(c["prices"]["table"])
            except Exception as ex:                      # noqa: BLE001
                c["failed"].append(dict(stage="prices", error="%s: %s" % (type(ex).__name__, ex)))
        for arm in ARMS:
            ad = os.path.join(d, arm)
            if not os.path.isdir(ad):
                continue
            for fn in sorted(os.listdir(ad)):
                p = os.path.join(ad, fn)
                if fn.endswith(".failed.json"):
                    if not K.done(p.replace(".failed.json", ".json")):
                        c["failed"].append(K.load(p))
                elif fn.endswith(".json") and K.done(p):
                    it = K.load(p)
                    c["items"].setdefault(arm, {})[int(it["rung"])] = it
        res[cell] = c
    return res


def rk3_rows(c, unit):
    """the RK3 rungs as cost_at_ladder rows {dt, err, stable, cost} in one unit"""
    out = []
    pz = c.get("price_dict")
    for r in (c.get("rk3") or {}).get("rows", []):
        cost = float("nan")
        if unit == "wall":
            cost = r["wall"]
        elif pz is not None:
            try:
                cost = price(r["counts"], pz)["f"]
            except Exception:                            # noqa: BLE001
                cost = float("nan")
        out.append(dict(dt=r["dt"], err=r["err"], stable=bool(r["stable"]), cost=cost, mult=r["mult"]))
    return out


def top_stable(c):
    """True when RK3 is stable over the window at the ladder's largest multiple (cost_at_ladder's 'stability-limited'
    then means 'capped by the ladder', not by stability)"""
    rows = (c.get("rk3") or {}).get("rows", [])
    top = max((r["mult"] for r in rows), default=None)
    return any(r["mult"] == top and r["stable"] for r in rows) if top is not None else False


def analyse_cell(c):
    """per rung, per arm: priced costs, RK3 at equal error (both units), ratios, RKL2 estimate, rule R; returns rows"""
    C = _C()
    rows = []
    prep, pz = c.get("prep"), c.get("price_dict")
    if not prep:
        return rows
    rk = {u: rk3_rows(c, u) for u in UNITS}
    rk2 = next((r for r in (c.get("rk3") or {}).get("rows", []) if abs(r["mult"] - 2.0) < 1e-12), None)
    for rg in prep["rungs"]:
        i = rg["i"]
        base = dict(case=c["case"], F=c["F"], cell=c["cell"], rung=i, dt=rg["dt"], M=rg["M"], acfl=rg["acfl"], Nt=rg["Nt"],
                    dt_spec=rg["dt_spec"], M_spec=rg["M_spec"], nn2=prep["nn2"]["mark"], h_rk3=prep["h_rk3"])
        est = rkl2_estimate(rg["Nt"], rg["dt"], prep.get("dt_FE"), pz or {})
        base.update(rkl2_s=est["s"], rkl2_f=est["f"], rkl2_stage_f=est["stage_f"])
        for arm in ARMS:
            it = (c["items"].get(arm) or {}).get(i)
            if it is None:
                continue
            r = dict(base, arm=arm, status=it["status"], completed=bool(it.get("completed")), err=it.get("err"),
                     err_raw=it.get("err_raw"), fb_frac=it.get("fb_frac"), n_steps=it.get("n_steps"),
                     passes_mean=(sum(it["passes"]) / len(it["passes"])) if it.get("passes") else float("nan"),
                     newton_its_mean=(sum(it["newton_its"]) / len(it["newton_its"])) if it.get("newton_its") else
                     float("nan"), counts_equal=it.get("counts_equal"), end_state_dev=it.get("end_state_dev"),
                     e_ref_own=it.get("e_ref_own"), flag=it.get("flag"), compile_s=it.get("compile_s"),
                     retraces_timed=it.get("retraces_timed"))
            r["priced"], r["price_error"] = None, None
            if pz is not None:
                try:
                    r["priced"] = price(it["counts"], pz, nn_specs(it), wall=it["wall"])
                except Exception as ex:                  # noqa: BLE001  (an unpriced key: reported, never a number)
                    r["price_error"] = "%s: %s" % (type(ex).__name__, ex)
            pr = r["priced"] or {}
            pf = float(pz["f"]) if pz is not None else float("nan")
            feat_s = pr.get("feat_excl", float("nan")) * pf     # the feature build's priced seconds (excluded, spec 3)
            r.update(f=pr.get("f", float("nan")), f_no_start=pr.get("f_no_start", float("nan")), n_f=pr.get("n_f"),
                     wall_plain=it.get("wall", float("nan")), feat_s=feat_s, coverage=pr.get("coverage", float("nan")))
            r["wall"] = (r["wall_plain"] - feat_s) if (_fin(r["wall_plain"]) and _fin(feat_s)) else float("nan")
            ok = r["completed"] and _fin(r["err"]) and r["err"] > 0
            for u in UNITS:
                if ok:
                    v, how = C.cost_at_ladder(rk[u], float(r["err"]))
                    if how == "stability-limited" and top_stable(c):
                        how = "ladder-capped"            # RK3 stable at the ladder's largest step: its true cost may be lower
                else:
                    v, how = float("nan"), "arm not completed"
                r["rk3_%s" % u], r["rk3_how_%s" % u] = v, how
                mine = r["f"] if u == "f" else r["wall"]
                r["ratio_%s" % u] = (mine / v) if (ok and _fin(mine) and _fin(v) and v > 0) else float("nan")
            r["ratio_wall_plain"] = (r["wall_plain"] / r["rk3_wall"]) if (ok and _fin(r["wall_plain"]) and
                                                                          _fin(r["rk3_wall"]) and r["rk3_wall"] > 0)                 else float("nan")
            Nt = int(rg["Nt"])
            nform = max(1, Nt - 3)
            P = r["f_no_start"] / nform if (ok and _fin(r["f_no_start"])) else float("nan")
            r["P_per_step"] = P
            # per formula step against RK3 per dt (the same window share): (f_no_start / (Nt - 3)) / (RK3 / Nt)
            r["ratio_f_no_start"] = (P / (r["rk3_f"] / Nt)) if (_fin(P) and _fin(r["rk3_f"]) and r["rk3_f"] > 0)                 else float("nan")
            r["R_rule"] = P / (1.5 * rg["M"]) if _fin(P) else float("nan")
            r2 = float("nan")
            if rk2 is not None and rk2.get("stable") and pz is not None and _fin(P):
                try:
                    r2 = P / (price(rk2["counts"], pz)["f"] / Nt)
                except Exception:                        # noqa: BLE001
                    r2 = float("nan")
            r["R_measured_vs_rk3_2h"] = r2
            r["ratio_vs_rkl2_f"] = (r["f"] / est["f"]) if (_fin(r["f"]) and _fin(est["f"]) and est["f"] > 0) else \
                float("nan")
            r["reference_limited"] = bool(_fin(r.get("e_ref_own")) and _fin(r["err"]) and r["e_ref_own"] >
                                          REF_MARGIN * r["err"])
            r["win_wall"] = bool(_fin(r["ratio_wall"]) and r["ratio_wall"] < 1.0 and not r["reference_limited"]
                                 and r["rk3_how_wall"] != "ladder-capped")
            rows.append(r)
    return rows


def verdict(rows):
    """per (case, F, arm): the dt at which wall ratio < 1 at equal error; WIN iff >= 2 (spec section 3)"""
    out = {}
    for r in rows:
        k = (r["case"], r["F"], r["arm"])
        v = out.setdefault(k, dict(case=r["case"], F=r["F"], arm=r["arm"], n_rungs=0, wins=[], nan=0))
        v["n_rungs"] += 1
        if r["win_wall"]:
            v["wins"].append(r["dt"])
        if not _fin(r["ratio_wall"]):
            v["nan"] += 1
    for v in out.values():
        v["win"] = len(v["wins"]) >= 2
    return out


def checks(res, rows):
    """the consistency checks before any verdict (L003): returns [(severity, text)]"""
    out = []
    trimmed = set((os.environ.get("COND3D_SKIP_CELLS") or "").split())
    for cell, c in res.items():
        p = c.get("prep")
        if not p:
            if cell in trimmed:
                out.append(("INFO", "%s: trimmed by the launcher (COND3D_SKIP_CELLS)" % cell))
            else:
                out.append(("STOP", "%s: no prep record (base stage not done or failed)" % cell))
            continue
        if _fin(p.get("h_rebuilt_rel_diff")) and p["h_rebuilt_rel_diff"] > 0.05:
            out.append(("FLAG", "%s: h_RK3(t0) from the spin-up context and from the rebuilt context differ by %.1f %%" % (
                cell, 100 * p["h_rebuilt_rel_diff"])))
        if p.get("p3_check"):
            q = p["p3_check"]
            out.append(("INFO" if 0.5 <= q["ratio"] <= 2.0 else "FLAG",
                        "%s: h_RK3(t0) %.4g vs the stored P3 state of the same run at t %.4f (%s) %.4g: ratio %.3g "
                        "(independent check; the original run used its own reconstruction)" % (
                            cell, p["h_rk3"], q["t0"], q["ctx"], q["h"], q["ratio"])))
        rk = c.get("rk3")
        if rk:
            r1 = next((r for r in rk["rows"] if abs(r["mult"] - 1.0) < 1e-12), None)
            if r1 is not None and not r1["stable"]:
                out.append(("FLAG", "%s: RK3 at 1 x h_RK3 is NOT stable over the window (the h_RK3 rule is not a stable "
                            "step here)" % cell))
        for f in c.get("failed", []):
            out.append(("FAILED", "%s: %s %s" % (cell, f.get("stage") or f.get("arm"), f.get("error"))))
    for r in rows:
        tagr = "%s F%d %s dt %s" % (r["case"], r["F"], r["arm"], g(r["dt"], 4))
        if r.get("price_error"):
            out.append(("FLAG", "%s: not priced (%s)" % (tagr, r["price_error"])))
        if r["arm"] in ("picard", "nn2") and r.get("counts_equal") is False:
            out.append(("FLAG", "%s: the timed run's counts differ from the counted run's" % tagr))
        if _fin(r.get("coverage")) and not (COV_LO <= r["coverage"] <= COV_HI):
            out.append(("FLAG", "%s: priced model time / wall = %.3g (outside %g-%g)" % (tagr, r["coverage"], COV_LO,
                                                                                       COV_HI)))
        if r["reference_limited"]:
            out.append(("FLAG", "%s: reference-limited (own error %s > %g x the arm's error %s)" % (
                tagr, g(r["e_ref_own"]), REF_MARGIN, g(r["err"]))))
        if r["retraces_timed"]:
            out.append(("INFO", "%s: %d retrace(s) inside the timed run (compile in the wall)" % (
                tagr, sum(r["retraces_timed"].values()))))
        if _fin(r["ratio_f"]) and _fin(r["ratio_wall"]) and (r["ratio_f"] - 1.0) * (r["ratio_wall"] - 1.0) < 0:
            out.append(("INFO", "%s: f-equivalents and wall disagree on the side of 1 (f %s, wall %s)" % (
                tagr, g(r["ratio_f"]), g(r["ratio_wall"]))))
    # Newton and Picard solve the SAME step map: where Picard never fell back, their errors must agree closely
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["F"], r["rung"]), {})[r["arm"]] = r
    for k, d in sorted(by.items()):
        a, b = d.get("picard"), d.get("newton")
        if a and b and a["completed"] and b["completed"] and a.get("fb_frac") == 0 and _fin(a["err"]) and _fin(b["err"]):
            rel = abs(a["err"] - b["err"]) / max(a["err"], b["err"])
            out.append(("INFO" if rel < 0.1 else "FLAG", "%s F%d dt %s: plain Picard (no fallback) error %s vs Newton %s "
                        "(same step map; relative difference %.2g)" % (k[0], k[1], g(a["dt"], 4), g(a["err"]),
                                                                       g(b["err"]), rel)))
    return out


# ------------------------------------------------------------------------------------------------ tables
ARMW = {"picard": "plain Picard", "nn2": "Picard + in-loop NN2", "newton": "Newton (full Jacobian)"}
CASEW = {"KH": "Kelvin-Helmholtz", "TGV": "Taylor-Green"}


def dist_txt(case, F, mark):
    return "OUTSIDE the NN2 training range" if mark.startswith("OUT") else (
        "inside the NN2 training range" if mark == "in" else mark)


def cells_md(res):
    L = ["# Cells: κ₀ × F, h_RK3 at t0, Δt / h_RK3 per rung", "",
         "h_RK3 = 0.9 × 2.51 / |λ_max(J(u))| (40 power iterations; the 3-D context builder's rule) at the spun-up state "
         "u(t0); the absolute Δt ladder (the spec's absolute Δt, its CFL and Δt / h_RK3 beside it); window [t0, t0 + T]. "
         "Reference: RK3 at h_RK3(t0)/4; its own error = ‖u(h/4) − u(h/2)‖ at the window end (scheme norm / raw ℓ2 over "
         "all cells and 5 fields; an upper estimate). Péclet: the g7 family definition; NN2 range KH 0.01–0.3, TGV "
         "0.05–1.", "",
         "| case | F | κ₀ | Péclet | NN2 | T min–max at t0 | h_RK3(0) | h_RK3(t0) | ρ(L) at t0 | Δt_FE = 2/ρ(L) | "
         "max(|v|+c) | window T | reference own error (scheme / raw) | rung | Δt | Δt / h_RK3 | acoustic CFL | Nt | "
         "spec Δt | spec CFL | spec Δt / h_RK3 |",
         "|" + "---|" * 21]
    for cell, c in res.items():
        p = c.get("prep")
        if not p:
            L.append("| %s | %d | – | – | – | – | – | – | – | – | – | – | – | – | not run | | | | | | |" % (c["case"], c["F"]))
            continue
        for rg in p["rungs"]:
            first = rg["i"] == 0
            ref = c.get("ref") or {}
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %d | %s | %s | %s | %d | %s | %s "
                     "| %s |" % (
                CASEW[c["case"]] if first else "", c["F"], g(p["params"]["kappa0"]) if first else "",
                g(p["nn2"]["pe"], 3) if first else "", dist_txt(c["case"], c["F"], p["nn2"]["mark"]) if first else "",
                ("%s–%s" % (g(p["T_t0"]["min"]), g(p["T_t0"]["max"]))) if first else "", g(p["h_rk3_0"], 4) if first else
                "", g(p["h_rk3"], 4) if first else "", g(p["rhoL_t0"], 4) if first else "", g(p["dt_FE"], 4) if first else
                "", g(p["smax_t0"], 4) if first else "", g(p.get("twin")) if first else "",
                ("%s / %s" % (g(ref.get("e_ref_own")), g(ref.get("e_ref_own_raw")))) if first else "", rg["i"], g(rg["dt"], 4), g(rg["M"], 4), g(rg["acfl"], 3),
                rg["Nt"], g(rg["dt_spec"], 3), g(rg["acfl_spec"], 3), g(rg["M_spec"], 4)))
    return "\n".join(L) + "\n"


def results_md(rows, res):
    L = ["# Results per (case, F, Δt, method) — whole window [t0, t0 + T], t0 = %g, T = %s" % (
        K.T0, ", ".join("%s %g" % (CASEW[k], v) for k, v in K.TWIN.items())), "",
         "Error = ‖u − u_ref‖ at t0 + T in the scheme norm (weights of u(t0)); population: every cell, all 5 fields. "
         "u_ref = RK3 at h_RK3/4; its own error = ‖u(h/4) − u(h/2)‖ (an upper estimate). f-eq = f-equivalents of the "
         "WHOLE run as paid (start ramp, every attempt, retry, rejected pass, sub-step fallback; feature builds excluded, "
         "net forward counted at the arithmetic price, bookkeeping norms excluded); \"no start\" = the same without the "
         "start ramp. Wall = device-synchronised seconds minus the priced feature-build time (spec: feature build "
         "excluded, net forward counted; 0 for the arms without a net); plain wall = as measured (Picard / NN2: the "
         "second of two identical runs; Newton: one run after a one-step warm-up). The win rule uses the first. RK3 at equal error = the cheapest RK3 rung (1–2.5 × h_RK3, marched over the "
         "whole window, stable over it) meeting the method's error (the 1-D cost_at rule). RKL2 = ANALYTIC ESTIMATE, not "
         "run: one RK3 flow step + s RKL2 stages per Δt, a stage priced as one heat-Jacobian application. R rule = P / "
         "(1.5 M), P = f-eq per formula step (no start); 'no start' ratios compare per formula step with RK3 per Δt. "
         "'ladder-capped': RK3 is stable at the ladder's largest step (2.5 h_RK3), so its true cost may be lower; such "
         "a Δt never counts as a win. fb = sub-step fallback fraction.", ""]
    hdr = ("| case | F | NN2 | Δt | Δt/h_RK3 | CFL | method | status | error | f-eq | f-eq no start | raw f | wall s (feature build excluded) | plain wall s | fb | "
           "passes/step | RK3 f-eq at equal error | RK3 wall at equal error | ratio f-eq | ratio wall | ratio plain wall | ratio f-eq no "
           "start | RKL2 s | RKL2 f-eq (estimate) | ratio vs RKL2 | R rule | R measured vs RK3 at 2 h | win |")
    L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for r in rows:
        L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s (%s) | %s (%s) | %s "
                 "| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                     CASEW[r["case"]], r["F"], "OUT" if r["nn2"].startswith("OUT") else "in", g(r["dt"], 4), g(r["M"], 4),
                     g(r["acfl"], 3), ARMW[r["arm"]], r["status"] + ("" if r["completed"] else " (not completed)"),
                     g(r["err"]), g(r["f"], 4), g(r["f_no_start"], 4), r["n_f"] if r["n_f"] is not None else "n/a",
                     g(r["wall"], 4), g(r["wall_plain"], 4), g(r["fb_frac"], 2),
                     g(r["passes_mean"], 3) if r["arm"] != "newton" else "%s it" % g(r["newton_its_mean"], 3),
                     g(r["rk3_f"], 4), r["rk3_how_f"], g(r["rk3_wall"], 4), r["rk3_how_wall"], g(r["ratio_f"], 3),
                     g(r["ratio_wall"], 3), g(r["ratio_wall_plain"], 3), g(r["ratio_f_no_start"], 3), r["rkl2_s"], g(r["rkl2_f"], 4),
                     g(r["ratio_vs_rkl2_f"], 3), g(r["R_rule"], 3), g(r["R_measured_vs_rk3_2h"], 3),
                     "yes" if r["win_wall"] else "no"))
    return "\n".join(L) + "\n"


def rk3_md(res):
    L = ["# RK3 marched over the whole window at m × h_RK3(t0)", "",
         "Stable = finite with positive density and pressure at every guard (every %d steps) and at the window end. "
         "Error vs u_ref at t0 + T (scheme norm)." % (K.GUARD_EVERY,), "",
         "| case | F | NN2 | m | m (effective) | Δt | steps | stable | unstable at step | error | f-eq | raw f | wall s |",
         "|" + "---|" * 13]
    for cell, c in res.items():
        pz = c.get("price_dict")
        for r in (c.get("rk3") or {}).get("rows", []):
            pf = price(r["counts"], pz) if pz is not None else {}
            L.append("| %s | %d | %s | %g | %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
                CASEW[c["case"]], c["F"], "OUT" if (c["case"], c["F"]) in K.SPEC_OUT else "in", r["mult"], g(r["mult_eff"], 4), g(r["dt"], 4), r["n"],
                "yes" if r["stable"] else "NO", r["unstable_at_step"] if r["unstable_at_step"] is not None else "–",
                g(r["err"]), g(pf.get("f"), 4), pf.get("n_f", "n/a"), g(r["wall"], 4)))
    return "\n".join(L) + "\n"


def verdict_md(vd, res):
    L = ["# Verdict (pre-registered rule, spec section 3)", "",
         "Win = wall ratio < 1 at equal error on ≥ 2 Δt of one F (per method; wall = measured wall minus the priced "
         "feature-build time, net forward counted; a reference-limited or ladder-capped Δt never counts). "
         "If F = 16 fails with plain Picard, the conduction lever is closed for this solver.", "",
         "| case | F | NN2 | method | Δt measured | Δt with wall ratio < 1 | win |", "|---|---|---|---|---|---|---|"]
    for k in sorted(vd):
        v = vd[k]
        p = (res.get("%s:%d" % (v["case"], v["F"])) or {}).get("prep") or {}
        L.append("| %s | %d | %s | %s | %d%s | %s | %s |" % (
            CASEW[v["case"]], v["F"], "OUT" if (p.get("nn2") or {}).get("mark", "").startswith("OUT") else "in",
            ARMW[v["arm"]], v["n_rungs"], (" (%d without a ratio)" % v["nan"]) if v["nan"] else "",
            ", ".join(g(x, 4) for x in v["wins"]) or "none", "WIN" if v["win"] else "no"))
    L.append("")
    for case in K.CASES:
        v = vd.get((case, 16, "picard"))
        if v is None:
            L.append("- %s F = 16, plain Picard: not measured." % CASEW[case])
        elif v["win"]:
            L.append("- %s F = 16, plain Picard: WIN on %d Δt — the conduction lever is open for this solver." % (
                CASEW[case], len(v["wins"])))
        else:
            L.append("- %s F = 16, plain Picard: no win — by the pre-registered rule the conduction lever is closed for "
                     "this solver on this case." % CASEW[case])
    L += ["", "Physical regime (spec section 1): a larger κ₀ only lowers the thermal Péclet number (the Prandtl number is "
          "already ≤ 1e-3); Kelvin-Helmholtz becomes a shear roll-up with a weaker density contrast.",
          "Comparator caveat: once conduction is stiff, super-time-stepping (RKL2, Meyer, Balsara & Aslam 2014: ~s² × the "
          "explicit diffusion step from s stages) is the fair explicit comparator, not plain RK3. RKL2 was NOT run; its "
          "column is an analytic estimate."]
    return "\n".join(L) + "\n"


def checks_md(ck):
    L = ["# Consistency checks (before any verdict)", ""]
    for sev, txt in ck:
        L.append("- %s: %s" % (sev, txt))
    if not ck:
        L.append("- none")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


MK = {"picard": "o", "nn2": "s", "newton": "^"}


def fig_case(rows, case, kind, path, res=None):
    """one panel per F: x = Δt (absolute), y = the window's cost (f-eq or wall) or error; methods + RK3 at equal error
    (+ the RKL2 estimate on the f-eq figure)"""
    plt = _plt()
    fig, axs = plt.subplots(1, len(K.FACTORS), figsize=(4.2 * len(K.FACTORS), 3.8), squeeze=False)
    for ax, F in zip(axs[0], K.FACTORS):
        rs = [r for r in rows if r["case"] == case and r["F"] == F]
        for arm in ARMS:
            ra = sorted([r for r in rs if r["arm"] == arm], key=lambda r: r["dt"])
            if not ra:
                continue
            y = [r["f"] if kind == "f" else r["wall"] if kind == "wall" else r["err"] for r in ra]
            ax.plot([r["dt"] for r in ra], [v if _fin(v) else float("nan") for v in y], marker=MK[arm], label=ARMW[arm])
            if kind in UNITS:
                yr = [r["rk3_%s" % kind] for r in ra]
                ax.plot([r["dt"] for r in ra], [v if _fin(v) else float("nan") for v in yr], marker=MK[arm],
                        linestyle=":", label="RK3 at the error of %s" % ARMW[arm])
        if kind == "err" and res is not None:
            e_own = ((res.get("%s:%d" % (case, F)) or {}).get("ref") or {}).get("e_ref_own")
            if _fin(e_own) and e_own > 0:
                ax.axhline(e_own, color="0.5", linestyle="--", label="reference's own error")
        if kind == "f":
            rp = sorted([r for r in rs if r["arm"] == "picard"], key=lambda r: r["dt"])
            if rp:
                ax.plot([r["dt"] for r in rp], [r["rkl2_f"] if _fin(r["rkl2_f"]) else float("nan") for r in rp],
                        linestyle="--", color="0.4", label="RKL2 (analytic estimate)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Δt")
        ax.set_ylabel({"f": "cost over the window (f-equivalents)", "wall": "wall over the window (s)",
                       "err": "error at the window end"}[kind])
        mark = "outside" if (case, F) in K.SPEC_OUT else "inside"
        ax.set_title("%s 64³, κ₀ × %d (%s the NN2 training range)" % (CASEW[case], F, mark), fontsize=8)
        ax.legend(fontsize=6)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_fields(out, cell, rows, path):
    """temperature on the mid-z plane: u(t0), the reference at the window end, and plain Picard minus the reference at
    the largest completed Δt (raw units)"""
    import numpy as np
    plt = _plt()
    wd = os.path.join(out, "work", K.CAMPAIGN, K.tag(cell))
    pr = os.path.join(wd, "Tmid_ref.npz")
    if not os.path.exists(pr):
        return False
    z = np.load(pr)
    rp = sorted([r for r in rows if r["cell"] == cell and r["arm"] == "picard" and r["completed"]], key=lambda r: r["dt"])
    dT = None
    if rp:
        q = os.path.join(wd, "Tmid_picard_r%d.npz" % rp[-1]["rung"])
        if os.path.exists(q):
            dT = np.load(q)["dT"]
    n = 3 if dT is not None else 2
    fig, axs = plt.subplots(1, n, figsize=(4.0 * n, 3.8), squeeze=False)
    case, F = cell.split(":")
    pans = [(z["T_t0"], "temperature at t = %g" % float(z["t0"])), (z["T_ref"], "reference temperature at t = %g" %
                                                                    float(z["t_end"]))]
    if dT is not None:
        pans.append((dT, "plain Picard − reference, Δt %s" % g(rp[-1]["dt"], 3)))
    mark = "outside" if (case, int(F)) in K.SPEC_OUT else "inside"
    for ax, (A, tt) in zip(axs[0], pans):
        A = np.asarray(A)
        if np.all(np.isfinite(A)):
            vmax = float(np.max(np.abs(A - (0.0 if "−" in tt else np.mean(A))))) or 1.0
            c0 = 0.0 if "−" in tt else float(np.mean(A))
            im = ax.imshow(A.T, origin="lower", cmap="seismic", interpolation="gaussian", vmin=c0 - vmax, vmax=c0 + vmax,
                           extent=(0, 1, 0, 1), aspect="equal")
            fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("%s, κ₀ × %s (%s the NN2 range): %s" % (CASEW[case], F, mark, tt), fontsize=7)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


CAPTION = {
    "f": "Cost of the whole window [t0, t0 + T] in f-equivalents against the absolute step Δt, one panel per κ₀ factor "
         "F. Markers with solid lines: the implicit methods as paid (start ramp, every attempt, fallback; feature builds "
         "excluded, net forward counted). Dotted lines: RK3 at the same end-of-window error (cheapest RK3 rung marched "
         "over the whole window). Dashed grey: RKL2 super-time-stepping, an ANALYTIC ESTIMATE that was not run. Panels "
         "marked 'outside' are κ₀ values outside the NN2 training range.",
    "wall": "Plain measured wall seconds of the whole window against Δt, one panel per κ₀ factor F; dotted: RK3 at the "
            "same end-of-window error. Same population and conventions as the f-equivalent figure. Panels marked "
            "'outside' are outside the NN2 training range.",
    "err": "Error at the window end (scheme norm, all cells and all 5 fields) against Δt, one panel per κ₀ factor F, vs "
           "RK3 at h_RK3/4; dashed grey = that reference's own error ‖u(h/4) − u(h/2)‖ (also in CELLS_3D.md).",
    "fields": "Temperature on the mid-z plane in raw units: the spun-up state at t0, the reference at the window end, and "
              "plain Picard minus the reference at the largest completed Δt (diverging colour map centred on the mean "
              "for the temperatures and on zero for the difference).",
}


def write_csv(rows, path):
    keys = ["case", "F", "nn2", "rung", "dt", "M", "acfl", "Nt", "arm", "status", "completed", "err", "err_raw", "f",
            "f_no_start", "n_f", "wall", "fb_frac", "passes_mean", "newton_its_mean", "rk3_f", "rk3_how_f", "rk3_wall",
            "rk3_how_wall", "ratio_f", "ratio_wall", "ratio_f_no_start", "rkl2_s", "rkl2_f", "ratio_vs_rkl2_f", "R_rule",
            "R_measured_vs_rk3_2h", "reference_limited", "win_wall", "coverage", "h_rk3", "dt_spec", "M_spec"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k) for k in keys])


def report(out, plots=True):
    res = collect(out)
    rows = []
    for cell, c in res.items():
        rows += analyse_cell(c)
    vd = verdict(rows)
    ck = checks(res, rows)
    md = os.path.join(out, "md", K.CAMPAIGN)
    os.makedirs(md, exist_ok=True)
    for name, txt in (("CELLS_3D.md", cells_md(res)), ("RESULTS_3D.md", results_md(rows, res)),
                      ("RK3_STABILITY_3D.md", rk3_md(res)), ("VERDICT_3D.md", verdict_md(vd, res)),
                      ("CHECKS_3D.md", checks_md(ck))):
        with open(os.path.join(md, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
    write_csv(rows, os.path.join(out, "csv", K.CAMPAIGN, "results.csv"))
    K.dump(os.path.join(out, "json", K.CAMPAIGN, "report.json"),
           dict(rows=rows, verdict=[dict(v, key=list(k)) for k, v in vd.items()], checks=ck, complete=True))
    if plots:
        png = os.path.join(out, "png", K.CAMPAIGN)
        caps = ["# Captions", ""]
        for case in K.CASES:
            if not any(r["case"] == case for r in rows):
                continue
            outs = ", ".join("κ₀ × %d" % F for F in K.FACTORS if (case, F) in K.SPEC_OUT) or "none"
            for kind in ("f", "wall", "err"):
                p = os.path.join(png, kind, "%s.png" % case)
                fig_case(rows, case, kind, p, res)
                caps.append("- %s/%s.png — %s %s 64³, window T = %g. Outside the NN2 training range: %s." % (
                    kind, case, CAPTION[kind], CASEW[case], K.twin(case), outs))
        for cell in res:
            p = os.path.join(png, "fields", "%s.png" % K.tag(cell))
            if fig_fields(out, cell, rows, p):
                caps.append("- fields/%s.png — %s %s, κ₀ × %d (%s the NN2 training range)." % (
                    K.tag(cell), CAPTION["fields"], CASEW[res[cell]["case"]], res[cell]["F"],
                    "outside" if (res[cell]["case"], res[cell]["F"]) in K.SPEC_OUT else "inside"))
        with open(os.path.join(png, "CAPTIONS.md"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(caps) + "\n")
    bad = [x for x in ck if x[0] in ("STOP", "FAILED")]
    K.say("report: %d rows, %d checks (%d STOP / FAILED); md in %s" % (len(rows), len(ck), len(bad), md))
    return 1 if bad else 0
