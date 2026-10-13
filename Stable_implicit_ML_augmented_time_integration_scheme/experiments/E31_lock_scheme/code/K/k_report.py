"""E31 lane K: Stage-0 ladders and Tables A-C for the K family per (case, reconstruction), from result entries only.
Comparators/references: lane K's k_comp.py entries (k_tables.py checks reused).  Ours: the shared runner's entries
(results/K/entries/OURS|ONE ... ; arm from the stored recon_arm/live_stencil, asserted).  No jax; laptop.
    python k_report.py > <markdown>
Conventions (spec 3, 4.4; E27 o1_cost_equal): errors at T = 400 h_RK3 (cells ending elsewhere are listed, not used in
curves or pair orders); e_ref per arm printed beside every error, RL = below 10 e_ref; log-log interpolation between
ADJACENT cells of a curve sorted by error, never extrapolation; cells with < 5 steps at dt excluded from curves.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k_tables as KT  # noqa: E402

ENT = KT.ENT
T = 400
CASE = {"BLOBcm_64": ("shocked cloud, largest Mach, 64^3", 1.473334741341253e-4, [1, 2, 5, 10, 20, 50, 75, 100]),
        "B2_64": ("blast 64^3", 4.333687743690049e-3, [1, 2, 5, 10, 20])}
ARMS = [("WENO5Z", "WENO5-Z", "", "+weno5z"), ("UPWIND5", "linear upwind-5", "_lin", "")]
KT._arms()


def load(eid):
    p = os.path.join(ENT, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def ours(eid, arm):
    r = load(eid)
    if r is None:
        return None
    if str(r.get("status", "")).startswith("not_run"):
        return r
    assert r.get("recon_arm") == arm and (r.get("live_stencil") or {}).get("class") == arm, (eid, r.get("recon_arm"))
    return r


def g(x, f="%.3g"):
    return f % x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else "—"


def ge(e, eref):
    if e is None:
        return "—"
    s = "%.3g" % e
    if eref:
        s += " (e_ref %.2g%s)" % (eref, ", RL" if e < 10 * eref else "")
    return s


def interp(curve, e, key):
    """log-log between adjacent cells (sorted by error) bracketing e; None outside."""
    c = sorted(curve, key=lambda x: x["err"])
    for a, b in zip(c, c[1:]):
        if a["err"] <= e <= b["err"] and a["err"] > 0 and b["err"] > a["err"]:
            t = math.log(e / a["err"]) / math.log(b["err"] / a["err"])
            return math.exp(math.log(a[key]) + t * (math.log(b[key]) - math.log(a[key])))
    return None


def interp_e(curve, x, key):
    c = sorted(curve, key=lambda y: y[key])
    for a, b in zip(c, c[1:]):
        if a[key] <= x <= b[key] and b[key] > a[key]:
            t = math.log(x / a[key]) / math.log(b[key] / a[key])
            return math.exp(math.log(a["err"]) + t * (math.log(b["err"]) - math.log(a["err"])))
    return None


def section(case, arm, aname, suf, opt, L):
    name, h, lad = CASE[case]
    ck = case + suf
    rc = KT.refcheck(ck).get(T) or {}
    eref, p = rc.get("e_ref"), rc.get("p")
    robust = p is None or p <= 0.5
    h8 = KT.h8check(ck).get(T) if case == "B2_64" else None
    L.append("\n## %s — %s (Δt_RK3 = %.4e, Δx = 1/64, window %d Δt_RK3 = %.4g)\n" % (name, aname, h, T, T * h))
    L.append("**Reference check (RK3 h/4, h and h/2 to T):** e(h) = %s, e(h/2) = %s, R = %s, p = log2(R−1) = %s, "
             "e_ref = %s%s." % (g(rc.get("e_h")), g(rc.get("e_h2")), g(rc.get("R"), "%.4f"), g(p, "%.3f"), g(eref),
                                " — **p ≤ 0.5: reference not converged, robustness-only**" if robust else ""))
    if h8:
        L.append(" Against RK3 h/8 at T: e8(h) %s, e8(h/2) %s, e8(h/4) %s, R8 %s, p8 %s, e(h/4) estimate %s." % (
            g(h8.get("e8_h")), g(h8.get("e8_h2")), g(h8.get("e8_h4")), g(h8.get("R8"), "%.3f"), g(h8.get("p8"), "%.3f"),
            g(h8.get("e_h4_true_est"))))
    eref_use = None if robust else eref
    # ---------------- ours ladder
    L.append("\n### Ours (Table 1, K settings, interim ramp, pe_pfloor), production ladder\n")
    L.append("| M | Δt | status | steps at Δt (ramp) | clause ending the ladder / cell | err at T | f start | f total | "
             "wall s | n_p | n_K | deferred | heat-CG/M⁻¹ | acoustic CFL | f-law |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    cells, done = [], []
    import glob as _g
    extra = sorted({int(os.path.basename(p).split("__")[2][1:]) for p in _g.glob(os.path.join(ENT, "OURS__%s__x*__base%s.json" % (case, opt)))
                    if os.path.basename(p).split("__")[2][1:].isdigit()} - set(lad))
    ladx = sorted(set(lad) | set(extra))
    for M in ladx:
        r = ours("OURS|%s|x%d|base%s" % (case, M, opt), arm)
        if r is None:
            L.append("| %d | %.3e | (pending) |  |  |  |  |  |  |  |  |  |  |  |  |" % (M, M * h))
            continue
        Tt = r.get("totals") or {}
        acc = sum(1 for s in r.get("steps", []) if not s.get("failed"))
        st = r.get("status")
        lv = r.get("last_valid") if isinstance(r.get("last_valid"), dict) else {}
        clause = "-" if st == "ok" else "%s at step %s%s" % (r.get("fail_clause"), r.get("failed_at_step"),
                                                           ("; last valid t = %s (err %s)" % (lv.get("c") or lv.get("t_units"), g(lv.get("err")))) if lv else "")
        fl = Tt.get("f_law") or {}
        e = r.get("err_end") if r.get("end_units") == T and st == "ok" else None
        if st == "ok":
            done.append({"M": M, "steps": acc})
        if st == "ok" and r.get("end_units") != T:
            clause = "completed; non-divisor end t = %s Δt_RK3 (err there %s, not at T)" % (r.get("end_units"), g(r.get("err_end")))
        L.append("| %d | %.3e | %s | %d/%s (%s) | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s/%s |" % (
            M, M * h, st, acc, Tt.get("steps_planned"), Tt.get("ramp_steps"), clause, ge(e, eref_use), Tt.get("f_start"),
            Tt.get("f_total") if st == "ok" else "—", g(Tt.get("wall_total_s")) if st == "ok" else "—", Tt.get("passes"),
            Tt.get("inner_its"), Tt.get("deferred_passes"), g(Tt.get("heat_cg_per_Minv")), g(r.get("acoustic_cfl_u0")),
            fl.get("held"), fl.get("checked")))
        if st == "ok" and e is not None:
            cells.append({"M": M, "err": e, "f": Tt["f_total"], "wall": Tt["wall_total_s"], "steps": acc})
    # converged-solve cells
    L.append("\n**Converged solve (§4.4, ruling 8: ‖δ_k‖ ≤ 1e-12, or stall at ≤ 1e-9 with ‖δ_k‖ ≥ 0.5‖δ_{k−1}‖; cap 50):**\n")
    L.append("| M | status | steps at Δt | clause | err at T |\n|---|---|---|---|---|")
    conv = {}
    for M in (2, 5, 10):
        r = ours("OURS|%s|x%d|base+conv%s" % (case, M, opt), arm)
        if r is None:
            L.append("| %d | (pending) | | | |" % M)
            continue
        acc = sum(1 for s in r.get("steps", []) if not s.get("failed"))
        e = r.get("err_end") if r.get("status") == "ok" and r.get("end_units") == T else None
        conv[M] = e
        L.append("| %d | %s | %d/%s | %s | %s |" % (M, r.get("status"), acc, (r.get("totals") or {}).get("steps_planned"),
                                                 r.get("fail_clause") or "-", ge(e, eref_use)))
    # ---------------- comparators
    rk = []
    L.append("\n### RK3 ladder (instability = non-finite or err > 10 |u_ref|)\n")
    L.append("| M | Δt | status | steps | end | err at end | clause | acoustic CFL at t0 | f | wall s |\n|---|---|---|---|---|---|---|---|---|---|")
    for M in (1, 1.25, 1.5, 1.75, 2, 2.5, 3):
        r = KT.row("RK3|%s|x%s" % (ck, KT.mt(M)))
        if not r:
            continue
        rows = [x for x in r.get("rows", []) if x.get("err") is not None]
        last = rows[-1] if rows else {}
        L.append("| %g | %.3e | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            M, M * h, r["status"], r.get("n_steps"), last.get("c"), ge(last.get("err"), eref_use),
            (r.get("fail") or {}).get("clause", "-"), g((r.get("acoustic_cfl_at_t0") or {}).get("cfl_speed")),
            r.get("f_calls_total"), g(r.get("wall_total_s"))))
        if r["status"] == "ok" and last.get("c") == T:
            rk.append({"M": M, "err": last["err"], "f": last["f_calls_cum"], "wall": last["wall_cum_s"], "steps": r["n_steps"]})
    sp = []
    L.append("\n### Corrected split ladder (Strang; acoustic CFL 0.9 substeps; f_heat beside f)\n")
    L.append("| M | status | intervals | err at T_M | T_M | f | f_heat | f + r·f_heat | f-equiv incl. CG (E26) | wall s | acoustic CFL at t0 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    tfr = None
    for M in lad:
        r = KT.row("SPL|%s|x%s" % (ck, KT.mt(M)))
        if not r:
            continue
        Tt = r.get("totals") or {}
        TM = r.get("T_M_over_h")
        e = KT.g(r, TM)
        tfr = r.get("t_fheat_over_t_f_measured") or tfr
        rr = r.get("t_fheat_over_t_f_measured") or 0.0
        fr = Tt["f_calls"] + rr * Tt["fheat_calls"] if Tt.get("f_calls") is not None else None
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            M, r["status"], r.get("n_intervals"), ge(e, eref_use), TM, Tt.get("f_calls"), Tt.get("fheat_calls"),
            g(fr, "%.5g"), g(Tt.get("fcount_equiv"), "%.4g"), g(Tt.get("wall_total_s")),
            g((r.get("acoustic_cfl_at_t0") or {}).get("cfl_speed"))))
        if r["status"] == "ok" and TM == T and e is not None:
            sp.append({"M": M, "err": e, "f": Tt["f_calls"], "wall": Tt["wall_total_s"], "steps": r["n_intervals"],
                       "fh": Tt["fheat_calls"], "feq": fr})
    r = KT.row("SPLF|%s" % ck)
    if r:
        Tt = r.get("totals") or {}
        mx = max((x.get("dt_max_over_h") or 0) for x in r.get("rows", [])) if r.get("rows") else None
        L.append("\nSplit at its own largest stable step (acoustic CFL 0.9, recomputed every step): %s, %s steps, mean Δt = %s "
                 "Δt_RK3 (max %s), err at T %s, f %s, f_heat %s, f + r·f_heat %s, wall %s s. Measured r = t(f_heat)/t(f) = %s." % (
                     r["status"], r.get("n_steps"), g(r.get("mean_dt_over_h")), g(mx), ge(r.get("err_T_end"), eref_use),
                     Tt.get("f_calls"), Tt.get("fheat_calls"),
                     g(Tt.get("f_calls", 0) + (r.get("t_fheat_over_t_f_measured") or 0) * Tt.get("fheat_calls", 0), "%.5g"), g(Tt.get("wall_total_s")),
                     g(r.get("t_fheat_over_t_f_measured"), "%.4f")))
        if r["status"] == "ok" and r.get("err_T_end") is not None:
            sp.append({"M": "own", "err": r["err_T_end"], "f": Tt["f_calls"], "wall": Tt["wall_total_s"],
                       "steps": r.get("n_steps"), "fh": Tt["fheat_calls"],
                       "feq": Tt["f_calls"] + (r.get("t_fheat_over_t_f_measured") or 0) * Tt["fheat_calls"]})
    # ---------------- Table A
    L.append("\n### Table A — largest admissible Δt\n")
    L.append("| scheme | largest completed rung (M, Δt, steps at Δt) | smallest failed rung (M, clause) | acoustic CFL at the ceiling |\n|---|---|---|---|")

    def tA(cellsok, fails, cfl):
        okc = [c for c in cellsok if c["steps"] >= 5]
        best = max(okc, key=lambda c: c["M"]) if okc else None
        sf = min(fails, key=lambda x: x[0]) if fails else None
        if best and sf and sf[0] < best["M"]:
            sf2 = min([x for x in fails if x[0] > best["M"]], key=lambda x: x[0], default=None)
        else:
            sf2 = sf
        return best, sf2, sf
    of = []
    for M in ladx:
        r = ours("OURS|%s|x%d|base%s" % (case, M, opt), arm)
        if r is not None and r.get("status") != "ok":
            of.append((M, "%s at step %s" % (r.get("fail_clause"), r.get("failed_at_step") or "ramp")))
    b, s, s0 = tA(done, of, None)
    rcfl = {M: (ours("OURS|%s|x%d|base%s" % (case, M, opt), arm) or {}).get("acoustic_cfl_u0") for M in ladx}
    L.append("| ours | %s | %s | %s |" % ("%d×, %.3e, %d" % (b["M"], b["M"] * h, b["steps"]) if b else "none (lowest rung fails)",
                                        "%s×, %s" % s if s else "— (lower bound)", g(rcfl.get(b["M"])) if b else "—"))
    rf = [(M, (KT.row("RK3|%s|x%s" % (ck, KT.mt(M))) or {}).get("status")) for M in (1, 1.25, 1.5, 1.75, 2, 2.5, 3)]
    rkok = [{"M": M, "steps": int(T // M)} for M, st in rf if st == "ok"]
    rkf = [(M, st) for M, st in rf if st not in (None, "ok")]
    b, s, _ = tA(rkok, rkf, None)
    cfl_rk = (KT.row("RK3|%s|x%s" % (ck, KT.mt(b["M"]))) or {}).get("acoustic_cfl_at_t0", {}).get("cfl_speed") if b else None
    L.append("| RK3 | %s | %s | %s |" % ("%g×, %.3e, %d" % (b["M"], b["M"] * h, b["steps"]) if b else "none",
                                       "%g×, %s" % s if s else "— (lower bound: ladder ends at 3)", g(cfl_rk)))
    spl = [c for c in sp if c["M"] != "own"]
    spf = [(M, (KT.row("SPL|%s|x%s" % (ck, KT.mt(M))) or {}).get("status")) for M in lad]
    spf = [(M, st) for M, st in spf if st not in (None, "ok")]
    b, s, _ = tA(spl, spf, None)
    own = next((c for c in sp if c["M"] == "own"), None)
    L.append("| split | %s | %s | %s |" % ("%d×, %.3e, %d" % (b["M"], b["M"] * h, b["steps"]) if b else "none",
                                         ("%d×, %s" % s if s else "—") + ("; own largest step completes (mean %s Δt_RK3, CFL 0.9)" % g(
                                             (KT.row("SPLF|%s" % ck) or {}).get("mean_dt_over_h")) if own else ""),
                                         g((KT.row("SPL|%s|x%d" % (ck, b["M"])) or {}).get("acoustic_cfl_at_t0", {}).get("cfl_speed")) if b else "—"))
    # ---------------- Table B
    L.append("\n### Table B — order at T (p = ln(e2/e1)/ln(M2/M1))\n")
    L.append("| scheme | pair | e(M1) | e(M2) | order |\n|---|---|---|---|---|")
    E = {c["M"]: c["err"] for c in cells}
    for a, b2 in ((1, 2), (2, 5), (5, 10)):
        if a in E and b2 in E:
            L.append("| ours (production) | %d→%d | %s | %s | %.2f |" % (a, b2, ge(E[a], eref_use), ge(E[b2], eref_use),
                                                                       math.log(E[b2] / E[a]) / math.log(b2 / a)))
        else:
            L.append("| ours (production) | %d→%d | %s | %s | — (a cell did not complete) |" % (a, b2, ge(E.get(a), eref_use), ge(E.get(b2), eref_use)))
    for a, b2 in ((2, 5), (5, 10)):
        if conv.get(a) and conv.get(b2):
            L.append("| ours (converged) | %d→%d | %s | %s | %.2f |" % (a, b2, ge(conv[a], eref_use), ge(conv[b2], eref_use),
                                                                      math.log(conv[b2] / conv[a]) / math.log(b2 / a)))
        else:
            L.append("| ours (converged) | %d→%d | — | — | — (a converged cell did not complete) |" % (a, b2))
    S = {c["M"]: c["err"] for c in spl}
    for a, b2 in ((1, 2), (2, 5), (5, 10)):
        if a in S and b2 in S:
            L.append("| split | %d→%d | %s | %s | %.2f |" % (a, b2, ge(S[a], eref_use), ge(S[b2], eref_use),
                                                           math.log(S[b2] / S[a]) / math.log(b2 / a)))
    R1 = {c["M"]: c["err"] for c in rk}
    if rc.get("e_h") and rc.get("e_h2"):
        L.append("| RK3 | h/2→h | %s | %s | %.2f |" % (ge(rc["e_h2"], eref_use), ge(rc["e_h"], eref_use), math.log2(rc["e_h"] / rc["e_h2"])))
    if 1 in R1 and 2 in R1:
        L.append("| RK3 | h→2h | %s | %s | %.2f |" % (ge(R1[1], eref_use), ge(R1[2], eref_use), math.log2(R1[2] / R1[1])))
    # ---------------- Table C
    L.append("\n### Table C — cost and error (whole simulation t0 → T, start included)\n")
    cur = [c for c in cells if c["steps"] >= 5]
    if robust:
        L.append("Reference not converged (p ≤ 0.5): errors below are robustness-only; the cost-at-error columns are given for "
                 "completeness, not as an accuracy verdict.\n")
    L.append("**C1/C2 — our curve at each comparator cell** (our f and wall at its error; our error at its f and wall):\n")
    L.append("| comparator cell | its err | its f / wall (f_heat, f + r·f_heat) | ours f at its err | ours wall at its err | our err at its f | our err at its wall |\n|---|---|---|---|---|---|---|")
    for lab, cc in (("RK3", rk), ("split", sp)):
        for c in cc:
            def o(v, fmt="%.4g"):
                return fmt % v if v is not None else "outside the curve: comparator error %.3g, cost %s" % (c["err"], c["f"])
            extra = " (%s, %s)" % (c.get("fh"), g(c.get("feq"), "%.4g")) if "fh" in c else ""
            L.append("| %s %s× | %s | %s / %s%s | %s | %s | %s | %s |" % (
                lab, c["M"], ge(c["err"], eref_use), c["f"], g(c["wall"]), extra, o(interp(cur, c["err"], "f")),
                o(interp(cur, c["err"], "wall")), o(interp_e(cur, c["f"], "f"), "%.3g"), o(interp_e(cur, c["wall"], "wall"), "%.3g")))
    if not cur:
        L.append("\n(Our curve is empty: no production cell of this arm completed the window with ≥ 5 steps.)")
    L.append("\n**C1/C2 — comparator curves at each of our cells:**\n")
    L.append("| our cell | our err | our f / wall | RK3 f at it | split f at it | RK3 err at our f | split err at our f |\n|---|---|---|---|---|---|---|")
    rkc = [c for c in rk if c["steps"] >= 5]
    spc = [c for c in sp if (c["steps"] or 0) >= 5]
    for c in cur:
        def o(v, fmt="%.4g"):
            return fmt % v if v is not None else "outside"
        L.append("| %d× | %s | %s / %s | %s | %s | %s | %s |" % (
            c["M"], ge(c["err"], eref_use), c["f"], g(c["wall"]), o(interp(rkc, c["err"], "f")), o(interp(spc, c["err"], "f")),
            o(interp_e(rkc, c["f"], "f"), "%.3g"), o(interp_e(spc, c["f"], "f"), "%.3g")))
    L.append("\n**C3 — same Δt.** End error at T (RK3 at M = 1 only) and the one-step error from t_s = t0 + 100 Δt_RK3 (oracle "
             "history from the reference states; measured against RK3 h/4 at t_s + Δt):\n")
    L.append("| M | ours at T | split at T | RK3 at T | ours one-step | split one-step (1 Strang step) | RK3 one-step (M substeps) |\n|---|---|---|---|---|---|---|")
    for M in lad:
        o1 = ours("ONE|%s|x%d|ts100%s" % (case, M, opt), arm)
        so = KT.row("ONE|%s|x%d|spl" % (ck, M)) or {}
        ro = KT.row("ONE|%s|x%d|rk3" % (ck, M)) or {}
        oe = (o1 or {}).get("err_one_step")
        ost = (o1 or {}).get("status")
        L.append("| %d | %s | %s | %s | %s | %s | %s |" % (
            M, ge(E.get(M), eref_use), ge(S.get(M), eref_use), ge(R1.get(1), eref_use) if M == 1 else "",
            ge(oe, eref_use) if oe is not None else ("(pending)" if o1 is None else ost),
            ge(so.get("err"), eref_use) if so.get("err") is not None else (so.get("status") or "—"),
            ge(ro.get("err"), eref_use) if ro.get("err") is not None else (ro.get("status") or "—")))
    return {"cells": cells, "rk": rk, "sp": sp, "eref": eref, "p": p}


def main():
    L = []
    out = {}
    for arm, aname, suf, opt in ARMS:
        for case in CASE:
            out[(case, arm)] = section(case, arm, aname, suf, opt, L)
    print("\n".join(L))


if __name__ == "__main__":
    main()
