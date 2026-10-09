"""E5d worker entries (called from E5's e5_worker with its Ctx `cx`).  Imports jax -> Slurm only.

Checks (spec 4 + E4/E5): C1 L = 0 reduction; C2 Hermite rungs (scalar); C3 restricted-denominator approximation
(scalar); C4 Horner vs term-by-term (r, S, A v); C5 dt -> 0; C7 linear amplification (scalar, numpy); C8 observed
order for R = 0 / R exact / R exact + Ndot at u_{n+1}; C6 observed order (refined RK3 reference, E3), plus the
reference's own error estimate.  Production: DSOLVE (one step, full split), DMARCH (40 steps).
"""
import json
import os
import time

import numpy as np

import e5d_paths as DP
import e5d_scheme as D
import e5_core as C
import jax
import jax.numpy as jnp

E = C.E
EPS = float(np.finfo(np.float64).eps)


def _n(x):
    return C._f(C._norm(x))


# ---------------------------------------------------------------------------------------------- scalar checks
def run_C2(cx, e):
    from fractions import Fraction as Fr
    worst_exact = Fr(0)
    for deg in range(4):
        for dt in (Fr(1, 10), Fr(1, 100)):
            cf = [Fr(k + 1, 7) for k in range(deg + 1)]
            N = lambda t: sum(c * t ** k for k, c in enumerate(cf))
            Nd = lambda t: sum(k * c * t ** (k - 1) for k, c in enumerate(cf) if k >= 1)
            NP, Nn, Nn1, Ndot = N(Fr(0)), N(-dt), N(-2 * dt), Nd(Fr(0))
            N2 = 2 * cf[2] if deg >= 2 else 0
            N3 = 6 * cf[3] if deg >= 3 else 0
            N2H = (Fr(-7, 2) * NP + 4 * Nn - Fr(1, 2) * Nn1) / dt ** 2 + 3 * Ndot / dt
            N3H = (Fr(-9, 2) * NP + 6 * Nn - Fr(3, 2) * Nn1) / dt ** 3 + 3 * Ndot / dt ** 2
            worst_exact = max(worst_exact, abs(N2H - N2), abs(N3H - N3))
    c2, c3 = [], []
    for dt in (Fr(1, 10), Fr(1, 20), Fr(1, 40)):
        N = lambda t: t ** 4
        NP, Nn, Nn1 = N(Fr(0)), N(-dt), N(-2 * dt)
        N2H = (Fr(-7, 2) * NP + 4 * Nn - Fr(1, 2) * Nn1) / dt ** 2
        N3H = (Fr(-9, 2) * NP + 6 * Nn - Fr(3, 2) * Nn1) / dt ** 3
        c2.append(float(N2H / (dt ** 2 * 24)))
        c3.append(float(N3H / (dt * 24)))
    ok = bool(worst_exact == 0 and all(abs(x + 1 / 6) < 1e-12 for x in c2) and all(abs(x + 3 / 4) < 1e-12 for x in c3))
    return {"status": "pass" if ok else "fail", "max_abs_error_degree_le_3": float(worst_exact),
            "err_const_N2H_over_dt2_N4": c2, "err_const_N3H_over_dt_N4": c3}, {
        "criterion": "exact (rational arithmetic) for degree <= 3; error constants -1/6 and -3/4 on t^4"}


def Rfun(x):
    return np.polyval(np.array(D.PCO[::-1]), x) / (1 - D.GAM * x) ** 5


def run_C3(cx, e):
    from decimal import Decimal as Dm, getcontext
    getcontext().prec = 50
    errs = {}
    for x in ("0.01", "0.02", "0.04"):
        xv = Dm(x)
        R = sum(Dm(repr(c)) * xv ** k for k, c in enumerate(D.PCO)) / (1 - Dm(repr(D.GAM)) * xv) ** 5
        errs[x] = float(R - xv.exp())
    r1 = errs["0.02"] / errs["0.01"]
    r2 = errs["0.04"] / errs["0.02"]
    xs = -np.concatenate([np.linspace(0, 10, 100001), np.logspace(1, 4, 100001)])
    absR = np.abs(Rfun(xs))
    ok = bool(absR.max() <= 1.0 + 1e-12)
    return {"status": "pass" if ok else "fail", "R_minus_exp": errs, "ratio_0.02_over_0.01": r1,
            "ratio_0.04_over_0.02": r2, "observed_order_plus1_from_ratios": [float(np.log2(abs(r1))), float(np.log2(abs(r2)))],
            "max_abs_R_on_[-1e4,0]": float(absR.max()), "argmax_x": float(xs[absR.argmax()]),
            "R_at": {str(z): float(Rfun(z)) for z in (-5.5, -11.0, -22.0, -100.0, -1e4)}}, {
        "criterion": "|R| <= 1 on [-1e4, 0] (gated); R - e^x at x = 0.01, 0.02, 0.04 in 50-digit decimal arithmetic "
                     "(the 12-digit printed coefficients leave ~2e-12 x, so the x^6 slope is reported, not gated)"}


def scalar_step(zL, zN, un, un1):
    """The E5d step on u' = lamL u + lamN u (dt = 1, zL = dt lamL, zN = dt lamN), R = 0."""
    lam = zL + zN
    fn, fn1 = lam * un, lam * un1
    uP = un + 1.5 * fn - 0.5 * fn1
    fP = lam * uP
    NP, Nn, Nn1 = zN * uP, zN * un, zN * un1
    Nd = zN * fP
    N2H = -3.5 * NP + 4 * Nn - 0.5 * Nn1 + 3 * Nd
    N3H = -4.5 * NP + 6 * Nn - 1.5 * Nn1 + 3 * Nd
    u2 = zL * fP + Nd
    u3 = zL * u2 + N2H
    u4 = zL * u3 + N3H
    N4 = zN * u4
    pv = lambda cs: sum(c * zL ** k for k, c in enumerate(cs))
    S = pv(D.QCO) * NP + pv(D.ACO) * Nn + pv(D.BCO) * Nn1 + pv(D.CCO) * Nd + pv(D.DCO) * N4
    r = pv(D.PCO) * (un + S) - pv(D.ECO) * uP
    A = pv(D.ECO) - pv(D.PQCO) * zN
    return uP + r / A


def amp_matrix(zL, zN):
    a = scalar_step(zL, zN, 1.0, 0.0)
    b = scalar_step(zL, zN, 0.0, 1.0)
    return np.array([[a, b], [1.0, 0.0]], dtype=complex)


def state_eigs():
    """(z_L, z_N) at 10x and 20x for every in-scope state from the E2/E4 M4 entries (READ-ONLY)."""
    import e5_paths as P
    out = {}
    for s in P.STATES:
        for g in P.GRIDS:
            src = P.STATE_SOURCE[s]
            if src == "e2":
                base, pre = P.E2_ENTRIES, ""
            else:
                base = os.path.join(P.E4_ROOT, "results", "L7" if src == "e4L7" else "L4", "entries")
                pre = "L7__" if src == "e4L7" else "L4__"
            for m in (10, 20):
                rec = {}
                try:
                    dl = json.load(open(os.path.join(base, "%sM4__%s__%d__G__on__zL__%d.json" % (pre, s, g, m))))
                    rec["z_L"] = float(dl["row"]["count_detail"]["z_re"])
                    dn = json.load(open(os.path.join(base, "%sM4__%s__%d__E__on__zN_stable_tangent__%d.json" % (pre, s, g, m))))
                    z10 = dn["row"]["count_detail"]["z10"]
                    zz = max((complex(a, b) for a, b in z10), key=abs)
                    rec["z_N"] = [zz.real, zz.imag]
                except Exception as ex:
                    rec["missing"] = str(ex)[:120]
                out["%s_%d_x%d" % (s, g, m)] = rec
    return out


def run_C7(cx, e):
    zLs = (0.0, -5.5, -11.0, -22.0)
    xr = np.linspace(-6.0, 2.0, 321)
    yi = np.linspace(-6.0, 6.0, 481)
    rho = {}
    for zL in zLs:
        Z = np.zeros((yi.size, xr.size))
        for i, b in enumerate(yi):
            for j, a in enumerate(xr):
                Z[i, j] = np.abs(np.linalg.eigvals(amp_matrix(zL, complex(a, b)))).max()
        rho[zL] = Z
    eig = state_eigs()
    marks = {}
    for k, rec in eig.items():
        if "z_N" in rec:
            zN = complex(*rec["z_N"])
            marks[k] = {"z_L": rec["z_L"], "z_N": rec["z_N"],
                        "rho": float(np.abs(np.linalg.eigvals(amp_matrix(rec["z_L"], zN))).max())}
        else:
            marks[k] = rec
    steady = {}
    for z in (-5.5, -11.0, -22.0):
        pv = lambda cs: sum(c * z ** k for k, c in enumerate(cs))
        br = pv(D.QCO) + pv(D.ACO) + pv(D.BCO)
        w = Rfun(z) * br
        steady[str(z)] = {"R": float(Rfun(z)), "bracket_Q_plus_a_plus_b": float(br), "N_weight": float(w),
                          "phi1_exact": float((np.exp(z) - 1) / z), "ratio_weight_over_phi1": float(w / ((np.exp(z) - 1) / z))}
    # figure: stability boundary rho = 1 in the z_N plane per z_L, with the states' (z_N) at the nearest z_L panel
    figp = None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(DP.FIG_DIR, exist_ok=True)
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
        for ax, zL in zip(axs, zLs):
            ax.contourf(xr, yi, (rho[zL] <= 1.0 + 1e-12).astype(float), levels=[0.5, 1.5], colors=["#9ecae1"])
            ax.contour(xr, yi, rho[zL], levels=[1.0], colors="k", linewidths=1.0)
            for k, mk in marks.items():
                if "z_N" in mk and min(zLs, key=lambda q: abs(q - mk["z_L"])) == zL:
                    ax.plot(mk["z_N"][0], mk["z_N"][1], "o" if k.endswith("x20") else "s", ms=4, color="#d62728")
            ax.set_title("z_L = %g" % zL)
            ax.set_xlabel("Re z_N")
            ax.set_ylabel("Im z_N")
            ax.set_aspect("equal")
        figp = os.path.join(DP.FIG_DIR, "C7_stability_regions.png")
        fig.savefig(figp, dpi=150)
        plt.close(fig)
    except Exception as ex:
        figp = "figure failed: %s" % ex
    frac = {str(zL): float((rho[zL] <= 1.0 + 1e-12).mean()) for zL in zLs}
    return {"status": "ok", "steady_response": steady, "state_marks": marks, "stable_fraction_of_window": frac,
            "figure": figp, "window": {"Re": [-6, 2], "Im": [-6, 6]}}, {
        "model": "u' = lamL u + lamN u, dt = 1; N^P implicit through A, N_n, N_{n-1} explicit, Ndot and N4 from the "
                 "formulas with R = 0; amplification matrix on (u_n, u_{n-1}); markers: circles 20x, squares 10x, "
                 "placed on the panel with the nearest z_L (their exact rho is in state_marks)"}


# ---------------------------------------------------------------------------------------------- field checks
def _hist2(cx, m):
    h, _ = cx.hist(m, 4)
    return h


def run_C1(cx, e):
    m = int(e["h_mult"])
    h = _hist2(cx, m)
    cfg = {"prec": "none", "restart": 30, "tol": 1e-13, "eta": None}
    (un1, fn1, uP, r, delta, sch, rg, N4, S), info = D.one_step_d(cx, m, cfg, hist=h, Lzero=True)
    dt = m * cx.S.h_rk3
    ops = cx.ops
    ops.uP = uP
    Jd = ops.J(un1 - uP)
    form = (h["un"] + dt * (29 / 48 * (rg["NP"] + Jd) + 5 / 12 * rg["Nn"] - 1 / 48 * rg["Nn1"])
            - 1 / 8 * dt ** 2 * (sch.slope(uP, rg["u1"])) + 7 / 1440 * dt ** 5 * N4)
    res = _n(un1 - form) / _n(h["un"])
    ok = bool(res <= 1e-13 and info["outer"].get("status") == "ok")
    return {"status": "pass" if ok else "fail", "residual_over_un": res, "outer_status": info["outer"].get("status"),
            "k": info["outer"].get("its"), "true_final": info["outer"].get("true_final_residual")}, {
        "criterion": "L = 0: u_{n+1} satisfies u_n + dt[(29/48)(N^P + f'(u^P)(u_{n+1} - u^P)) + (5/12) N_n - (1/48) N_{n-1}]"
                     " - (1/8) dt^2 Ndot + (7/1440) dt^5 N4 to <= 1e-13 ||u_n|| (N_{n+1} linearised about u^P, as A "
                     "does)", "h": dt}


def run_C4(cx, e):
    m = int(e["h_mult"])
    h = _hist2(cx, m)
    dt = m * cx.S.h_rk3
    ops = cx.ops
    ops.un = h["un"]
    sch = D.Scheme2(ops, h, dt)
    uP = sch.predictor()
    fP = ops.f(uP)
    ops.uP = uP
    Nd = sch.slope(uP, fP)
    rg = sch.rungs(uP, fP, Nd)
    N4 = sch.toprung(rg)
    S1, S2 = sch.S_horner(rg, Nd, N4), sch.S_term(rg, Nd, N4)
    r1, r2 = sch.r_horner(S1, uP), sch.r_term(S1, uP)
    v = E.random_unit(uP.shape, 9101)
    a1, a2 = sch.A_horner(v), sch.A_term(v)
    nun = _n(h["un"])
    out = {"S_rel_un": _n(S1 - S2) / nun, "r_rel_un": _n(r1 - r2) / nun, "Av_rel": _n(a1 - a2) / _n(a2),
           "S_over_un": _n(S1) / nun, "r_over_un": _n(r1) / nun,
           "PQ_vs_spec_max_abs": float(max(abs(a - b) for a, b in zip(D.PQCO, D.PQ_SPEC)))}
    ok = bool(out["S_rel_un"] <= 1e-13 and out["r_rel_un"] <= 1e-13 and out["Av_rel"] <= 1e-12)
    return {"status": "pass" if ok else "fail", **out}, {"h": dt, "criterion": "S, r agree to 1e-13 ||u_n||; A v to "
                                                                            "1e-12 relative (E5 deviation 18 rule)"}


def run_C5(cx, e):
    dt0 = 1e-3 * cx.S.h_rk3
    h, _ = C.build_history(cx.ops, cx.rk3, 1, 4, cx.S.h_rk3, dt_override=dt0)
    cfg = {"prec": "none", "restart": 30, "tol": 1e-12, "eta": None}
    (un1, fn1, uP, r, delta, sch, rg, N4, S), info = D.one_step_d(cx, 1, cfg, hist=h, dt=dt0)
    d = _n(delta) / _n(uP)
    return {"status": "pass" if d <= 1e-13 else "fail", "delta_rel_u": d, "r_rel_u": _n(r) / _n(uP),
            "outer_status": info["outer"].get("status")}, {"criterion": "||delta|| / ||u|| <= 1e-13 at dt = 1e-3 h_RK3"}


# ---------------------------------------------------------------------------------------------- refined reference
def refined_history(cx, m, sub=8):
    """u_{n-1} = saved state; u_n, u_ref = RK3 at h_RK3/sub over m and 2m h_RK3, Richardson-corrected (p = 3) with the
    h_RK3/(sub/2) march (E3, E5d E3); f at the levels from the corrected states."""
    key = ("ref", m, sub)
    if key in cx.e5d_cache:
        return cx.e5d_cache[key]
    ops, rk3, h = cx.ops, cx.rk3, cx.S.h_rk3

    def march(nsub):
        u = cx.S.u
        lv = []
        for lvl in range(2):
            for _ in range(m * nsub):
                u = rk3(u, h / nsub)
            lv.append(C.sync(u))
        return lv
    fine = march(sub)
    coarse = march(sub // 2)
    corr = [f_ + (f_ - c_) / 7.0 for f_, c_ in zip(fine, coarse)]
    hist = {"un1": cx.S.u, "un": corr[0], "uref": corr[1]}
    hist["fn1"] = C.sync(ops._f(hist["un1"]))
    hist["fn"] = C.sync(ops._f(hist["un"]))
    est = {"ref_correction_rel": _n(corr[1] - fine[1]) / _n(corr[1]), "un_correction_rel": _n(corr[0] - fine[0]) / _n(corr[0])}
    cx.e5d_cache[key] = (hist, est)
    return hist, est


def make_R(cx):
    import e1_ad as AD
    Rs = cx.S.residual("C", False)
    ad = AD.make_ad(Rs.f)
    Rj = jax.jit(lambda u, u1, u2, u3: 4.0 * ad["d2"](u, u1, u3) + 3.0 * ad["d2"](u, u2, u2) +
                 6.0 * ad["d3"](u, u1, u1, u2) + ad["d4"](u, u1, u1, u1, u1))
    return lambda rg, uP: Rj(uP, rg["u1"], rg["u2"], rg["u3"])


ORDER_MULTS = (1, 2, 4)
SOLVE_CFG = {"prec": "M8b", "stencil": "H4", "flux": None, "restart": 20, "tol": 1e-12, "eta": None}


def _orders(errs):
    ms = list(errs)
    return [float(np.log(errs[ms[i + 1]] / errs[ms[i]]) / np.log(ms[i + 1] / ms[i])) for i in range(len(ms) - 1)]


def run_C8(cx, e):
    var = e["variant"]
    R = make_R(cx) if var in ("Rexact", "Rexact_Ndot_new") else None
    errs, recs = {}, {}
    for m in ORDER_MULTS:
        h, est = refined_history(cx, m)
        dt = m * cx.S.h_rk3
        (un1, fn1, uP, r, delta, sch, rg, N4, S), info = D.one_step_d(cx, m, SOLVE_CFG, hist=h, R=R)
        rec = {"first_solve_status": info["outer"].get("status")}
        if var == "Rexact_Ndot_new":
            ops = cx.ops
            ops.uP = un1
            Nd_new = C.sync(sch.slope(un1, fn1))                    # Ndot re-evaluated at u_{n+1} (second solve)
            (un1, fn1, uP2, r2, delta2, sch2, rg2, N42, S2), info2 = D.one_step_d(cx, m, SOLVE_CFG, hist=h, R=R,
                                                                                 Ndot_override=Nd_new)
            rec["second_solve_status"] = info2["outer"].get("status")
        errs[m] = _n(un1 - h["uref"])
        rec.update(step_error_abs_l2=errs[m], step_error_rel=errs[m] / _n(h["uref"]), ref_estimate=est)
        recs[m] = rec
    return {"status": "ok", "variant": var, "orders": _orders(errs), "errors": errs, "detail": recs}, {
        "reference": "RK3 at h_RK3/8, Richardson p = 3 with h_RK3/4 (E3)", "solve": SOLVE_CFG,
        "R": "4 f''[u1,u3] + 3 f''[u2,u2] + 6 f'''[u1,u1,u2] + f''''[u1^4] at u^P (nested jvp, stock residual); the "
             "4 f''[u1,u3] term is present because u3 != 0 in this scheme (deviation E5d-3)",
        "order": "slope of the one-step error over dt = h_RK3 x (1, 2, 4)"}


def run_C6(cx, e):
    errs, recs = {}, {}
    for m in ORDER_MULTS:
        h, est = refined_history(cx, m)
        (un1, fn1, uP, r, delta, sch, rg, N4, S), info = D.one_step_d(cx, m, SOLVE_CFG, hist=h)
        errs[m] = _n(un1 - h["uref"])
        recs[m] = {"step_error_abs_l2": errs[m], "step_error_rel": errs[m] / _n(h["uref"]), "ref_estimate": est,
                   "outer_status": info["outer"].get("status"), "rms": C.rms_fields(un1 - h["uref"])}
    od = _orders(errs)
    out = {"orders": od, "errors": errs, "detail": recs}
    if e.get("ref_study"):
        h8, _ = refined_history(cx, 4, 8)
        h16, _ = refined_history(cx, 4, 16)
        out["reference_h8_vs_h16_rel"] = _n(h8["uref"] - h16["uref"]) / _n(h16["uref"])
        out["reference_h8_vs_h16_over_step_error_x4"] = _n(h8["uref"] - h16["uref"]) / errs[4]
    ok = bool(min(od) >= 3.8)
    return {"status": "pass" if ok else "fail", **out}, {"criterion": "observed order of the one-step error >= 3.8 "
                                                                       "(order 4 or better, 0.2 tolerance)",
                                                         "solve": SOLVE_CFG}


# ---------------------------------------------------------------------------------------------- production
def rk3_ref_estimate(cx, m):
    """E3 (E5d): RK3 at h vs h/2 over the same span (2 levels after the saved state)."""
    key = ("rk3est", m)
    if key not in cx.e5d_cache:
        h, _ = cx.hist(m, 4)
        u = cx.S.u
        for _ in range(3 * m * 2):
            u = cx.rk3(u, cx.S.h_rk3 / 2)
        u = C.sync(u)
        d = h["uref"] - u
        cx.e5d_cache[key] = {"abs_l2": _n(d), "rel": _n(d) / _n(u), "richardson_abs_l2": _n(d) * 8 / 7}
    return cx.e5d_cache[key]


def run_DSOLVE(cx, e, ntimed=10, long_s=180.0, budget_s=1800.0):
    m, cfg = int(e["h_mult"]), e["cfg"]
    h, _ = cx.hist(m, 4)
    (un1, fn1, uP, r, delta, sch, rg, N4, S), info = D.one_step_d(cx, m, cfg, keep_log=True)
    tr = _n(r - sch.A_horner(delta)) / _n(r)
    tr_jvp = None
    if (cfg.get("fd") or {}).get("mode") == "all":                  # E5f G5: true residual with the JVP-based A too
        tr_jvp = _n(r - D.Scheme2(cx.ops, h, m * cx.S.h_rk3).A_horner(delta)) / _n(r)
    fin = bool(E.finite(un1))
    orec = info["outer"]
    thr_rel = info["tol_rel_used"]
    status = ("ok" if (fin and np.isfinite(tr) and tr <= thr_rel * (1 + 1e-9)) else
              ("nonfinite" if not fin else (orec.get("status") if orec.get("status") == "wall_limit" else "not_converged")))
    walls, phases = [], []
    if status == "ok":
        nt = 3 if cfg.get("prec") == "M8c" else ntimed                # D18: M8c timed repeats = 3
        nt = nt if info["t_step_s"] <= long_s else max(2, min(nt, int(budget_s // info["t_step_s"])))
        for _ in range(nt):
            _, i2 = D.one_step_d(cx, m, cfg)
            walls.append(i2["t_step_s"] * 1e3)
            phases.append(i2["phases_s"])
    ph = {k: float(np.mean([p[k] for p in phases])) * 1e3 for k in phases[0]} if phases else \
        {k: v * 1e3 for k, v in info["phases_s"].items()}
    t_step = float(np.mean(walls)) if walls else None
    tf = cx.t_f
    parts = ("a_predictor_fP", "b_slope_jvp", "c_toprung", "d_S", "e_r", "e_e_est", "f_build", "g_outer_solve",
             "g_final_Minv", "h_update", "i_final_f")
    ssum = sum(ph[k] for k in parts)
    k = orec.get("its") or 0
    se = C.step_error(un1, h["uref"]) if fin else None
    cnt = info["counts"]
    row = {"state": cx.state, "grid": cx.grid, "h_mult": m, "cfg_name": D.d_cfg_name(cfg), "k_outer": k,
           "true_residual": tr, "true_residual_jvp_A": tr_jvp, "fd": cfg.get("fd"), "tol_rel_used": thr_rel, "e_est": info["e_est"], "e_est_P": info["e_est_P"],
           "threshold_abs": info["threshold_abs"], "outer_status": orec.get("status"),
           "step_error_rel": se["rel_l2"] if se else None, "step_error_abs": se["abs_rms"] if se else None,
           "step_error_abs_l2": _n(un1 - h["uref"]) if fin else None, "rk3_reference_error_estimate": rk3_ref_estimate(cx, m),
           "t_step_mean_ms": t_step, "t_step_all_ms": walls, "n_timed": len(walls),
           "t_step_over_tf": (t_step / tf) if t_step else None, "t_f_job": tf,
           "split_ms": ph, "split_t_f": {kk: vv / tf for kk, vv in ph.items()},
           "per_iteration_t_f": {"Minv": (ph["g_Minv_in_loop"] / k / tf) if k else None,
                                 "Av": (ph["g_Av_in_loop"] / k / tf) if k else None,
                                 "book": (ph["g_book_in_loop"] / k / tf) if k else None},
           "sum_phases_over_t_step": (ssum / t_step) if t_step else None,
           "jvp_time_ms": {"slope_g": ph["b_slope_jvp"], "toprung_incl_N4_jvp": ph["c_toprung"]},
           "n_heat_jvp": cnt["heat_jvp"], "n_full_jvp": cnt["full_jvp"], "n_f": cnt["f"],
           "n_energy_row_ops": cnt["energy_row_ops"], "n_A": info["n_A"], "n_Minv": info["n_Minv"],
           "inner_statuses": sorted(set(str(x.get("status")) for x in (info["inner_log"] or []))),
           "peak_mem_GB": (E.peak_bytes() or 0) / 1e9, "status": status}
    if e.get("calib") and fin:
        ce = calib_extras(cx, m, cfg, un1, h)
        if row["e_est_P"]:
            ce["solve_induced_over_e_est_P"] = ce["solve_induced_l2"] / row["e_est_P"]
        row["calib"] = ce
    row["role"] = e.get("role")
    return row, {"cfg": cfg, "h": m * cx.S.h_rk3, "unit": cx.unit,
                 "timing": "1 untimed warm-up (compile, counts, errors) + n_timed full steps; failures n_timed = 0"}


def run_DMARCH(cx, e):
    m, cfg, nst = int(e["h_mult"]), e["cfg"], int(e["nsteps"])
    h0, _ = cx.hist(m, 4)
    hist = {"un1": h0["un1"], "un": h0["un"], "fn1": h0["fn1"], "fn": h0["fn"]}
    uref = h0["un"]
    steps, status = [], "ok"
    for k in range(nst):
        (un1, fn1, uP, r, delta, sch, rg, N4, S), info = D.one_step_d(cx, m, cfg, hist=dict(hist, uref=uref))
        for _ in range(m):
            uref = cx.rk3(uref, cx.S.h_rk3)
        uref = C.sync(uref)
        fin = bool(E.finite(un1))
        se = C.step_error(un1, uref) if fin else None
        steps.append({"step": k + 1, "k_outer": info["outer"].get("its"), "outer_status": info["outer"].get("status"),
                      "t_step_over_tf": info["t_step_s"] * 1e3 / cx.t_f, "e_est_P": info["e_est_P"],
                      "step_error_rel": se["rel_l2"] if se else None, "finite": fin})
        if not fin:
            status = "nonfinite"
            break
        hist = {"un1": hist["un"], "un": un1, "fn1": hist["fn"], "fn": fn1}
    return {"status": status, "steps": steps, "n_steps_done": len(steps),
            "nonfinite_at_step": next((s["step"] for s in steps if not s["finite"]), None), "t_f_job_ms": cx.t_f}, {
        "cfg": cfg, "from": e.get("from"), "note": "rebuild every step; global error vs RK3 at h_RK3; first step includes "
                                                    "compilation"}


# ---------------------------------------------------------------------------------------------- more checks (D14-D16)
def _setup_step(cx, m):
    h, _ = cx.hist(m, 4)
    dt = m * cx.S.h_rk3
    ops = cx.ops
    ops.un = h["un"]
    sch = D.Scheme2(ops, h, dt)
    uP = sch.predictor()
    fP = C.sync(ops.f(uP))
    ops.uP = uP
    Nd = sch.slope(uP, fP)
    rg = sch.rungs(uP, fP, Nd)
    N4 = sch.toprung(rg)
    S = sch.S_horner(rg, Nd, N4)
    r = sch.r_horner(S, uP)
    return h, dt, sch, uP, fP, Nd, rg, N4, S, r


def run_EESTD(cx, e):
    """e_est plumbing on the new scheme: P(X) dt^5 d(X) N4 (Horner) = r(N4) - r(0) = term-by-term."""
    m = int(e["h_mult"])
    h, dt, sch, uP, fP, Nd, rg, N4, S, r = _setup_step(cx, m)
    e0, eP = sch.e_est_vecs(N4)
    S0 = sch.S_horner(rg, Nd, jnp.zeros_like(N4))
    r0 = sch.r_horner(S0, uP)
    L = sch.L
    XN = dt * L(N4)
    XXN = dt * L(XN)
    e0t = dt ** 5 * (D.DCO[0] * N4 + D.DCO[1] * XN + D.DCO[2] * XXN)
    a = _n(e0 - e0t) / _n(e0)
    b = _n(eP - (r - r0)) / _n(eP)
    fl, tot = sch.floor(S, uP)
    ok = bool(a <= 1e-12 and b <= max(1e-10, 10 * EPS * tot / _n(eP)))
    return {"status": "pass" if ok else "fail", "e_est_noP": _n(e0), "e_est_P": _n(eP), "noP_horner_vs_terms_rel": a,
            "P_vs_r_minus_r0_rel": b, "floor": fl, "r_norm": _n(r)}, {"h": dt, "criterion": "Horner vs terms <= 1e-12; "
                                                                     "vs r(N4) - r(0) <= max(1e-10, 10 eps sum_terms / e_est)"}


def run_CAD(cx, e):
    """E5c Change A on the new scheme: delta = Z y vs sum_c M^-1(V_c y_c)."""
    import e5c_work as WC
    m, prec = int(e["h_mult"]), e["prec"]
    h, dt, sch, uP, fP, Nd, rg, N4, S, r = _setup_step(cx, m)
    Mp = D.M8(cx, m, dt, D.PREC_KIND[prec], stencil="H4", flux="rus" if prec in ("M8a",) else None)
    delta, rec, uc = WC.fgmres_ab(sch.A_horner, Mp.apply, r, 10, 1e-8)
    t1 = time.perf_counter()
    alt = None
    for u in uc:
        z = Mp.apply(u)
        alt = z if alt is None else alt + z
    alt = C.sync(alt)
    tmv = (time.perf_counter() - t1) / max(len(uc), 1)
    d = _n(delta - alt) / _n(delta)
    exact = prec in ("M8a", "M8b")
    ok = bool(d <= 1e-12) if exact else True
    return {"status": "pass" if ok else ("ok" if not exact else "fail"), "delta_Zy_vs_Minv_Vy_rel": d,
            "exact_preconditioner": exact, "cycles": len(uc), "k_outer": rec.get("its"),
            "time_saved_per_step_over_t_f": tmv * 1e3 / cx.t_f, "Z_memory_GB": 10 * int(np.prod(r.shape)) * 8 / 1e9}, {
        "h": dt, "criterion": "exact (direct ADI) preconditioner: <= 1e-12 (E5c C3); M8c (CG 1e-3 inner): recorded"}


def run_KVAL(cx, e):
    """F6: GCR(10) and GCRO-DR(10, 2) give the FGMRES(10) solution of one 64^3 system to the tolerance."""
    import e5e_krylov as KE
    m = int(e["h_mult"])
    h, dt, sch, uP, fP, Nd, rg, N4, S, r = _setup_step(cx, m)
    Mp = D.M8(cx, m, dt, "b", stencil="H4")              # M8b: converges (smoke); M8a stagnates (deviation E5d-9)
    tol = 1e-10
    xf, rf = C.K4.fgmres(sch.A_horner, Mp.apply, r, restart=10, tol=tol, maxiter=3000, wall_limit_s=1800.0, warmup=False)
    xg, rgc = KE.gcr(sch.A_horner, Mp.apply, r, restart=10, tol=tol)
    rec = KE.Recycle(2)
    y, rd = KE.gcrodr(lambda v: sch.A_horner(Mp.apply(v)), r, m=10, k=2, tol=tol, recycle=rec)
    xd = Mp.apply(y)
    # a second, different system (the next right side scaled + perturbed) exercises the recycled space
    r2 = r + 1e-3 * _n(r) * E.random_unit(r.shape, 9301)
    y2, rd2 = KE.gcrodr(lambda v: sch.A_horner(Mp.apply(v)), r2, m=10, k=2, tol=tol, recycle=rec)
    xf2, _ = C.K4.fgmres(sch.A_horner, Mp.apply, r2, restart=10, tol=tol, maxiter=3000, wall_limit_s=1800.0,
                         warmup=False)
    tr = lambda x, b: _n(b - sch.A_horner(x)) / _n(b)
    out = {"fgmres_true": tr(xf, r), "gcr_true": tr(xg, r), "gcrodr_true": tr(xd, r),
           "gcr_vs_fgmres_rel": _n(xg - xf) / _n(xf), "gcrodr_vs_fgmres_rel": _n(xd - xf) / _n(xf),
           "gcrodr_recycled_true": tr(Mp.apply(y2), r2), "gcrodr_recycled_vs_fgmres_rel": _n(Mp.apply(y2) - xf2) / _n(xf2),
           "its": {"fgmres": rf.get("its"), "gcr": rgc.get("its"), "gcrodr": rd.get("its"), "gcrodr_recycled": rd2.get("its")}}
    ok = bool(max(out["fgmres_true"], out["gcr_true"], out["gcrodr_true"], out["gcrodr_recycled_true"]) <= tol * 1.0001
              and max(out["gcr_vs_fgmres_rel"], out["gcrodr_vs_fgmres_rel"], out["gcrodr_recycled_vs_fgmres_rel"]) <= 1e-6)
    return {"status": "pass" if ok else "fail", **out}, {"h": dt, "criterion": "true residual <= 1e-10 for all; "
                                                                              "solutions within 1e-6 of FGMRES"}


def calib_extras(cx, m, cfg, un1, h):
    """E5c-on-new-scheme calibration: converged (1e-12) step of the same configuration (cached), solve-induced error."""
    key = ("conv", m, D.d_cfg_name(dict(cfg, eta=None, tol=1e-12)))
    if key not in cx.e5d_cache:
        c12 = dict(cfg, eta=None, tol=1e-12)
        (u12, *_), i12 = D.one_step_d(cx, m, c12)
        cx.e5d_cache[key] = (u12, i12["outer"].get("its"), i12["outer"].get("status"))
    u12, k12, st12 = cx.e5d_cache[key]
    ek = ("eest", m)
    if ek not in cx.e5d_cache:
        _h, _dt, sch, _uP, _fP, _Nd, _rg, N4, _S, _r = _setup_step(cx, m)
        e0, eP = sch.e_est_vecs(N4)
        cx.e5d_cache[ek] = (_n(e0), _n(eP))
    e0n, ePn = cx.e5d_cache[ek]
    d = un1 - u12
    se_abs = _n(un1 - h["uref"])
    return {"e_est_noP": e0n, "e_est_P": ePn, "solve_induced_over_e_est_noP": _n(d) / e0n if e0n else None,
            "solve_induced_l2": _n(d), "solve_induced_E": _n(d[4]), "solve_induced_rms": C.rms_fields(d),
            "converged_k": k12, "converged_status": st12, "converged_step_error_rel": _n(u12 - h["uref"]) / _n(h["uref"]),
            "solve_induced_over_step_error": _n(d) / se_abs if se_abs > 0 else None}
