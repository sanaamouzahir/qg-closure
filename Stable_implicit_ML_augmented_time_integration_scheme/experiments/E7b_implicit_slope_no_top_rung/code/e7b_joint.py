"""E7b part 2 (user correction): JOINT order conditions and a refit with all numerators free.  Laptop CPU,
sympy/mpmath 40 digits for the conditions, numpy least squares for the fit.

Joint order conditions (slope at u_{n+1}, no top rung, P unchanged).  Insert the exact solution into
  E u_{n+1} - P u_n = dt [n1 N_{n+1} + nn N_n + nm N_{n-1}] + dt^2 nd Ndot_{n+1}      (n* = numerators, x = dt L)
and expand N_{n+1-j} = sum_m (-j dt)^m / m! N^(m)_{n+1}.  The exact step has dt^{m+1} (-1)^m psi_m(x) E N^(m).
Matching dt^{m+1} N^(m) for m = 0..3 gives the joint moment conditions (residual R_m must be O(x^{4-m}) so that
every leftover term is dt^{m+1} (dt L)^{4-m} N^(m) = O(dt^5)):
  m=0:  n1 + nn + nm           - E psi0   = O(x^4)
  m=1: -nn - 2 nm + nd         + E psi1   = O(x^3)
  m=2: (nn + 4 nm)/2           - E psi2   = O(x^2)
  m=3: (-nn - 8 nm)/6          + E psi3   = O(x)
  and  P - E e^x = O(x^5)  (u_n term; P = T4(E e^x) and gamma kill x^5 too: O(x^6)).
10 linear conditions on the 4 x 5 numerator coefficients; 10 free parameters remain:
  nm1, nn2..nn4, nm2..nm4, nd3, nd4, n1_4.  Dependent: nn0, nm0 (m=2,3), nn1 = 2[E psi2]_1 - 4 nm1 (m=2),
  nd0..nd2 = -[E psi1]_k + nn_k + 2 nm_k (m=1), n1_0..n1_3 = [E psi0]_k - nn_k - nm_k (m=0).
Uniform-in-x ('stiff') order would need R_m = 0 identically; the unique solution of that is the exact psi-weight
set, so no rational set has it; the conditions above are the classical ones, with all weights bounded on x <= 0.
"""
import json
import os
import sys

import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 50
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(os.path.dirname(HERE), "results")
import e7b_core as K   # noqa: E402

x = sp.symbols("x")
DIG = 40
GAM = sp.Float(json.load(open(os.path.join(RES, "e7b_weights.json")))["gamma"], DIG)
E = sp.expand((1 - GAM * x) ** 5)


def psi_s(m, n=12):
    return sum(x ** j / (sp.factorial(j) * (m + j + 1) * sp.factorial(m)) for j in range(n + 1))


def tay(expr, deg=6):
    p = sp.Poly(sp.expand(sp.series(expr, x, 0, deg + 1).removeO()), x).all_coeffs()[::-1]
    return [sp.N(c, DIG) for c in p] + [sp.Integer(0)] * (deg + 1 - len(p))


T = [tay(E * psi_s(m)) for m in range(4)]       # Taylor coefficients of E psi_m, x^0..x^6
TE = tay(E * sp.exp(x))
JW = json.load(open(os.path.join(K.E6B_CODE, "e6_weights.json")))["coeffs"]
RUN = {k: [sp.Float(c, DIG) for c in JW[k]] for k in ("Wnp1", "Wn", "Wnm1", "Wd", "P")}


def pad(c, n=7):
    return list(c) + [sp.Integer(0)] * (n - len(c))


def residuals(n1, nn, nm, nd):
    n1, nn, nm, nd = (pad(c) for c in (n1, nn, nm, nd))
    R = [[n1[k] + nn[k] + nm[k] - T[0][k] for k in range(7)],
         [-nn[k] - 2 * nm[k] + nd[k] + T[1][k] for k in range(7)],
         [(nn[k] + 4 * nm[k]) / 2 - T[2][k] for k in range(7)],
         [(-nn[k] - 8 * nm[k]) / 6 + T[3][k] for k in range(7)]]
    return R


def order_of(R, tol=sp.Float("1e-30")):
    """first k with |R_k| > tol (the residual is O(x^k))."""
    for k, r in enumerate(R):
        if abs(r) > tol:
            return k
    return 99


def build(free, d):
    """free = dict of the 10 free parameters (sympy numbers); d = degree of nd (0..4).  Degree restrictions are
    imposed by over-writing the free parameters that they determine (nd3, nd4 = 0 for d < 3/4; nm1 / nn2 fixed for
    d < 2 / 1 ...)."""
    nm = [None] * 5
    nn = [None] * 5
    nm[0] = (6 * T[3][0] - 2 * T[2][0]) / 4
    nn[0] = 2 * T[2][0] - 4 * nm[0]
    nm[1] = free["nm1"]
    if d < 1:                                          # nd1 = -T1_1 + nn1 + 2nm1 = -T1_1 + 2T2_1 - 2nm1 = 0
        nm[1] = (2 * T[2][1] - T[1][1]) / 2
    nn[1] = 2 * T[2][1] - 4 * nm[1]
    for k in (2, 3, 4):
        nm[k] = free["nm%d" % k]
        nn[k] = free["nn%d" % k]
    if d < 2:                                          # nd2 = -T1_2 + nn2 + 2nm2 = 0
        nn[2] = T[1][2] - 2 * nm[2]
    nd = [-T[1][k] + nn[k] + 2 * nm[k] for k in range(3)] + [free["nd3"] if d >= 3 else 0,
                                                              free["nd4"] if d >= 4 else 0]
    for k in range(d + 1, 5):                          # forced zeros (residue ~1e-40 from the 40-digit solve)
        assert abs(sp.N(nd[k], DIG)) < 1e-30, (k, nd[k])
        nd[k] = sp.Integer(0)
    n1 = [T[0][k] - nn[k] - nm[k] for k in range(4)] + [free["n1_4"]]
    return [sp.N(c, DIG) for c in n1], [sp.N(c, DIG) for c in nn], [sp.N(c, DIG) for c in nm], \
        [sp.N(c, DIG) for c in nd]


FREE = ("nm1", "nn2", "nn3", "nn4", "nm2", "nm3", "nm4", "nd3", "nd4", "n1_4")


def running_free():
    r = RUN
    pd = lambda c: pad(c, 5)
    return {"nm1": pd(r["Wnm1"])[1], "nn2": pd(r["Wn"])[2], "nn3": 0, "nn4": 0, "nm2": pd(r["Wnm1"])[2], "nm3": 0,
            "nm4": 0, "nd3": pd(r["Wd"])[3], "nd4": 0, "n1_4": pd(r["Wnp1"])[4]}


def fnum(c):
    return tuple(float(v) for v in c)


ZF = -np.concatenate([np.linspace(0, 10, 501), np.linspace(10, 100, 451)[1:]])
EXF = np.array([[K.W.exact_weights(z)[k] for k in ("Wnp1", "Wn", "Wnm1", "Wd")] for z in ZF])
ZP = -np.linspace(0, 100, 100001)


def pole_info(n1, nd, zL=ZP):
    """growing-mode poles: smallest p > 0 with 1 - W1 p - Wd p (zL + p) = 0, scanned on zL."""
    E_ = K.pv(K.W.ECO, zL)
    w1, wd = K.pv(fnum(n1), zL) / E_, K.pv(fnum(nd), zL) / E_
    a, b = -wd, w1 + wd * zL                       # D = a p^2 - b p + 1
    disc = b * b - 4 * a
    has = np.where(np.abs(a) > 1e-300, (disc >= 0) & (((b > 0) & (a > 0)) | (a < 0)), b > 0)
    p = np.full(zL.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = (b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        r2 = (b + np.sqrt(np.maximum(disc, 0))) / (2 * a)
    rr = np.where((r1 > 0), r1, r2)
    p[has] = rr[has]
    return {"any_pole_zL_in_[-100,0]": bool(has.any()),
            "zL_range_with_pole": [float(zL[has].max()), float(zL[has].min())] if has.any() else None,
            "min_pole_p": float(np.nanmin(p)) if has.any() else None,
            "max_discriminant": float(disc[np.abs(a) > 0].max()), "disc_at_-100": float(disc[-1])}


def evaluate(nums, d):
    n1, nn, nm, nd = nums
    R = residuals(n1, nn, nm, nd)
    ords = [order_of(R[m]) for m in range(4)]
    ok_order = ords[0] >= 4 and ords[1] >= 3 and ords[2] >= 2 and ords[3] >= 1
    EZ = K.pv(K.W.ECO, ZF)
    wf = np.array([K.pv(fnum(c), ZF) / EZ for c in (n1, nn, nm, nd)]).T
    err = np.abs(wf - EXF).max(axis=0)
    wd = wf[:, 3]
    P_ = sp.Poly([sp.Rational(str(c)) for c in nd[::-1]], x) if any(abs(c) > 0 for c in nd[1:]) else None
    if P_ is not None:
        negroots = [float(r) for r in sp.real_roots(P_) if r < 0]
    else:
        negroots = []
    neg = (len(negroots) == 0) and float(nd[0]) < 0
    return {"residual_orders_m0..3": ords, "joint_conditions_ok": bool(ok_order),
            "Wd_negative_on_x<0": bool(neg), "nd_negative_roots": negroots,
            "max_abs_err_vs_exact_W1_Wn_Wnm1_Wd_on_[-100,0]": [float(v) for v in err],
            "max_rel_err_Wd": float(np.max(np.abs(wd / EXF[:, 3] - 1)[1:])),
            "growing_mode_poles": pole_info(n1, nd), "degree_nd": d}


def lsfit(d, fix=None, wrel=True):
    """least-squares fit of the free parameters to the exact weights on ZF (relative weights), degree of nd = d;
    fix = dict of free parameters held at given values."""
    fix = fix or {}
    names = [f for f in FREE if f not in fix]
    base = {f: sp.Float(fix.get(f, 0), DIG) for f in FREE}

    def vec(free):
        n1, nn, nm, nd = build(free, d)
        EZ = K.pv(K.W.ECO, ZF)
        out = []
        for i, c in enumerate((n1, nn, nm, nd)):
            w = 1 / (np.abs(EXF[:, i]) + 1e-4) if wrel else np.ones(ZF.size)
            out.append(K.pv(fnum(c), ZF) / EZ * w - EXF[:, i] * w)
        return np.concatenate(out)
    r0 = vec(base)
    J = []
    for f in names:            # the map is affine: columns by unit perturbation
        b = dict(base)
        b[f] = base[f] + 1
        J.append(vec(b) - r0)
    J = np.array(J).T
    sc = np.linalg.norm(J, axis=0)
    sc[sc == 0] = 1
    z = np.linalg.lstsq(J / sc, -r0, rcond=None)[0] / sc
    sol = dict(base)
    for f, v in zip(names, z):
        sol[f] = sp.Float(repr(float(v)), DIG)
    return sol


def main():
    out = {"conditions": __doc__}
    # 1. running set: per-numerator mismatch (user's observation) and joint residual orders
    Ew1 = tay(E * (psi_s(0) - sp.Rational(7, 2) * psi_s(2) + sp.Rational(9, 2) * psi_s(3)))
    Ewd = tay(E * (-psi_s(1) + 3 * psi_s(2) - 3 * psi_s(3)))
    out["per_numerator_E_W_exact_vs_running"] = {
        "Wnp1": {"exact_Taylor": [float(c) for c in Ew1[:5]], "running": [float(c) for c in RUN["Wnp1"]]},
        "Wd": {"exact_Taylor": [float(c) for c in Ewd[:5]], "running": [float(c) for c in RUN["Wd"]]}}
    R = residuals(RUN["Wnp1"], RUN["Wn"], RUN["Wnm1"], RUN["Wd"])
    out["running_joint_residual_orders_m0..3"] = [order_of(R[m]) for m in range(4)]
    out["running_joint_residual_coeffs"] = [[float(v) for v in R[m][:6]] for m in range(4)]
    out["P_minus_E_e^x_order"] = order_of([pad(RUN["P"])[k] - TE[k] for k in range(7)])
    rf = running_free()
    chk = build({k: sp.Float(v, DIG) if not isinstance(v, sp.Basic) else v for k, v in rf.items()}, 3)
    out["running_rebuilt_from_free_params_max_diff"] = float(max(
        abs(a - b) for A_, B_ in zip(chk, (RUN["Wnp1"], RUN["Wn"], RUN["Wnm1"], RUN["Wd"])) for a, b in
        zip(pad(A_, 5), pad(B_, 5))))
    assert out["running_rebuilt_from_free_params_max_diff"] < 1e-30
    assert out["running_joint_residual_orders_m0..3"] == [5, 4, 3, 2]    # one order more than needed (order-5 design)
    # 2. candidates
    cands = {}
    g5 = GAM ** 5
    rfs = {k: (v if isinstance(v, sp.Basic) else sp.Integer(v)) for k, v in rf.items()}
    B = dict(rfs)
    B["nd3"] = sp.N(g5, DIG)
    cands["B_deg3_running_others"] = (build(B, 3), 3)
    D2 = dict(rfs)
    cands["deg2_running_others"] = (build(D2, 2), 2)
    for d in range(5):
        cands["LS_deg%d" % d] = (build(lsfit(d), d), d)
        for kap in (0.0, 0.5):
            cands["LS_deg%d_W1tail%.1f" % (d, kap)] = (build(lsfit(d, {"n1_4": float(kap * g5)}), d), d)
    res = {}
    for name, (nums, d) in cands.items():
        ev = evaluate(nums, d)
        ev["numerators"] = {k: [str(c) for c in v] for k, v in zip(("Wnp1", "Wn", "Wnm1", "Wd"), nums)}
        res[name] = ev
        print(name, ev["joint_conditions_ok"], ev["residual_orders_m0..3"], "Wd<0", ev["Wd_negative_on_x<0"],
              "pole", ev["growing_mode_poles"]["zL_range_with_pole"], "err",
              np.round(ev["max_abs_err_vs_exact_W1_Wn_Wnm1_Wd_on_[-100,0]"], 5), "relWd %.3f" % ev["max_rel_err_Wd"])
    out["candidates"] = res
    # option B beyond z_L = -100 (information)
    zfar = -np.logspace(2, 4, 2001)
    nB = cands["B_deg3_running_others"][0]
    out["B_poles_zL_in_[-1e4,-100]"] = pole_info(nB[0], nB[3], zfar)
    ex_far = np.array([[K.W.exact_weights(z)[k] for k in ("Wnp1", "Wd")] for z in zfar[::50]])
    dex = (ex_far[:, 0] + ex_far[:, 1] * zfar[::50]) ** 2 + 4 * ex_far[:, 1]
    out["exact_disc_max_zL_in_[-1e4,-100]"] = float(dex.max())
    zex = -np.linspace(0, 100, 2001)
    ex2 = np.array([[K.W.exact_weights(z)[k] for k in ("Wnp1", "Wd")] for z in zex])
    out["exact_disc_max_zL_in_[-100,0]"] = float(((ex2[:, 0] + ex2[:, 1] * zex) ** 2 + 4 * ex2[:, 1]).max())
    with open(os.path.join(RES, "e7b_joint_weights.json"), "w", newline="\n") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("running_joint_residual_orders_m0..3", "P_minus_E_e^x_order",
                                         "B_poles_zL_in_[-1e4,-100]", "exact_disc_max_zL_in_[-1e4,-100]",
                                         "exact_disc_max_zL_in_[-100,0]", "per_numerator_E_W_exact_vs_running")},
                     indent=1))


if __name__ == "__main__":
    main()
