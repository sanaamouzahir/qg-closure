"""E13 PART_W: full check of a weight set (scalar + all-bin linear).  Scalar checks copied from PART_C c2_search.py
(maxrho, doppler_first, weno_locus, local_err; same grids), plus:
  - order conditions and q == 0 asserted (w_lin.assert_set)
  - heat checks: rho on the heat axis (z_L real in [-1e4, 0]) with z_N in the left sector; |R(x)| and R(-inf);
    W(x) at x = -100 and -1e4 (bounded weights on stiff heat)
  - all-bin linear limits in moving gas (w_lin.allbin), linear-weight and WENO5-Z symbols, with the K term
    (zero for q == 0 sets), per Mach 0..0.9: first acoustic CFL with rho > 1 + 1e-9, first with min Re mu <= 0,
    usable CFL = min of the two, and the same in h_RK3 units M = CFL (1 + Mach) / 0.9.
Usage: python w_eval.py <out tag> <set> [<set> ...]   (set = B | relaxed | path to json)"""
import json
import sys
import time

import numpy as np

import w_lin as WL

L = WL.L


def cvec(ws):
    deg = max(len(ws[k]) for k in ("n1", "nn", "nm", "nd")) - 1
    return WL.pack(ws, deg), float(ws.get("gamma", WL.G0)), deg


def rho_s(ws, zL, zN):
    """scalar rho with optional P5 (ewlib.rho assumes P5 = 0)."""
    c, g, d = cvec(ws)
    w = L.weights(c, g, d, zL)
    E, P = WL.EP(ws)
    R = L.pv(P, zL) / L.pv(E, zL)
    a = 1.0 - w["n1"] * zN - w["nd"] * zN * (zL + zN)
    b = R + w["nn"] * zN
    cc = w["nm"] * zN
    dd = np.sqrt(b * b + 4 * a * cc)
    return np.maximum(np.abs((b + dd) / (2 * a)), np.abs((b - dd) / (2 * a))), a


SZL = np.array([-0.25, -0.5, -0.1, 0.25j, 0.5j, -0.25 + 0.25j, 0.0, 0.0, -0.1 + 0.4j])
SZN = np.array([-0.125, -0.25, 0.3j, -0.15j, 0.2j, -0.1, -0.3, 0.3j, -0.1 - 0.2j])


def local_err(ws):
    c, g, d = cvec(ws)
    w = L.weights(c, g, d, SZL)
    E, P = WL.EP(ws)
    R = L.pv(P, SZL) / L.pv(E, SZL)
    a = 1.0 - w["n1"] * SZN - w["nd"] * SZN * (SZL + SZN)
    b = R + w["nn"] * SZN
    cc = w["nm"] * SZN
    dd = np.sqrt(b * b + 4 * a * cc)
    r1, r2 = (b + dd) / (2 * a), (b - dd) / (2 * a)
    ex = np.exp(SZL + SZN)
    return np.minimum(np.abs(r1 - ex), np.abs(r2 - ex))


def maxrho(ws, rmax, nxh=25, ny=600, nr=30, nphi=49):
    xhs = np.concatenate([[0], -np.geomspace(0.01, 100, nxh - 1)])
    ys = np.concatenate([[0], np.geomspace(1e-3, 100, ny - 1)])
    zN = (np.linspace(0.02, rmax, nr)[:, None] * np.exp(1j * np.linspace(np.pi / 2, 1.5 * np.pi, nphi))[None, :]).ravel()
    worst, at, minmu = 0.0, None, np.inf
    for xh in xhs:
        r, a = rho_s(ws, (xh + 1j * ys)[:, None], zN[None, :])
        i = np.unravel_index(np.argmax(r), r.shape)
        if r[i] > worst:
            worst, at = float(r[i]), {"x_h": float(xh), "y": float(ys[i[0]]), "zN": [float(zN[i[1]].real), float(zN[i[1]].imag)]}
        minmu = min(minmu, float(a.real.min()))
    return worst, at, minmu


def doppler_first(ws):
    out = {}
    ys = np.geomspace(1e-2, 100, 3000)
    for xh in (0.0, -0.5, -1.0, -2.0, -5.0):
        first = None
        for Ma in np.linspace(0.005, 0.9, 180):
            r, _ = rho_s(ws, xh + 1j * ys, -1j * Ma * ys)
            bad = r > 1 + 1e-12
            if bad.any():
                zmin = float((Ma * ys[bad]).min())
                first = zmin if first is None else min(first, zmin)
        out[str(xh)] = first
    return out


def weno_locus(ws):
    th = np.linspace(1e-4, np.pi, 20001)
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    cst = {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60}
    ReG = (sum(v * np.exp(1j * k * th) for k, v in cst.items()) * (1 - np.exp(-1j * th))).real
    first, maxr = None, 0.0
    for Cf in np.linspace(0.1, 50, 500):
        r, a = rho_s(ws, -1j * s6 * Cf, -ReG * Cf)
        maxr = max(maxr, float(r.max()))
        if first is None and a.real.min() <= 0:
            first = float(Cf)
    return first, maxr


def heat_checks(ws):
    c, g, d = cvec(ws)
    E, P = WL.EP(ws)
    xs = -np.concatenate([[0.0], np.geomspace(1e-3, 1e4, 4000)])
    R = L.pv(P, xs) / L.pv(E, xs)
    # rho on the heat axis x_h in [-1e4, 0] with z_N in the left sector |z_N| <= 3 (WENO dissipation / slow modes)
    zN = (np.linspace(0.01, 3, 40)[:, None] * np.exp(1j * np.linspace(0.75 * np.pi, 1.25 * np.pi, 21))[None, :]).ravel()
    rr, aa = rho_s(ws, xs[:, None].astype(complex), zN[None, :])
    w100 = L.weights(c, g, d, np.array([-100.0, -1e4]))
    pc_ext = L.pole_and_sign(c, g, d, xs=-np.geomspace(100, 1e4, 20000))
    return {"pole_check_x_in_[-1e4,-100]": pc_ext, "max_absR_heat_axis": float(np.max(np.abs(R))), "R(-inf)": float(P[5] / E[5]),
            "max_rho_heat_axis_x>=-1e4_leftsector_r<=3": float(rr.max()),
            "min_Re_a_heat_axis": float(aa.real.min()),
            "W_at_x=-100": {k: float(w100[k][0].real) for k in ("n1", "nn", "nm", "nd")},
            "W_at_x=-1e4": {k: float(w100[k][1].real) for k in ("n1", "nn", "nm", "nd")}}


def allbin_table(ws, sym, ys=WL.YS_STD):
    tab = {}
    for recon in ("Jl", "Jw"):
        lim, o = WL.limits(ws, sym, ys, None, recon, withK=True)
        rows = []
        for im, Ma in enumerate(WL.MACHS_ALL):
            r = lim[im]
            cr = r["y_rho"] / WL.S6 if r["y_rho"] is not None else None
            cm = r["y_mu"] / WL.S6 if r["y_mu"] is not None else None
            us = min([v for v in (cr, cm) if v is not None], default=None)
            rows.append({"Mach": Ma, "CFL_rho>1": cr, "bin_at_onset": r["kb_rho"], "CFL_mu<=0": cm, "CFL_usable": us,
                         "M_usable": (us * (1 + Ma) / 0.9) if us is not None else None})
        tab[recon] = rows
    return tab


def evaluate(ws, sym, name=None, need_q0=None):
    t0 = time.time()
    q = WL.q_coeffs(ws)
    if need_q0 is None:
        need_q0 = bool(np.max(np.abs(q)) < 1e-12)
    ores = WL.assert_set(ws, need_q0=need_q0)
    c, g, d = cvec(ws)
    rep = {"name": name or ws.get("name"), "gamma": g, "P5": float(ws.get("P5", 0.0)), "deg": d,
           "order_residual": ores, "q": q.tolist()}
    for rm in (2.0, 2.5, 3.0):
        w, at, mu = maxrho(ws, rm)
        rep["max_rho |zN|<=%g" % rm] = w
        rep["at |zN|<=%g" % rm] = at
        rep["min_Re_a |zN|<=%g" % rm] = mu
    rep["Doppler first |zN| rho>1 per x_h"] = doppler_first(ws)
    f, mr = weno_locus(ws)
    rep["dissipation limit acoustic CFL (Re a = 0 on WENO5 sound locus)"] = f
    rep["max rho on WENO5 sound locus CFL<=50"] = mr
    rep["residual_orders"] = L.residual_orders(c, g, d) if abs(ws.get("P5", 0.0)) < 1e-300 else "P5 != 0: see order_residual"
    le_B = local_err(WL.load_set("B"))
    le = local_err(ws) / le_B
    rep["local error ratio to option B mean / max"] = [float(np.mean(le)), float(np.max(le))]
    rep["absR_iy_2_5_20"] = [float(abs(L.pv(WL.EP(ws)[1], 1j * y) / L.pv(WL.EP(ws)[0], 1j * y))) for y in (2, 5, 20)]
    pc = L.pole_and_sign(c, g, d)
    rep["pole_check_100k"] = pc
    zl = -np.geomspace(1e-2, 100, 40)[:, None]
    zn = (-np.geomspace(1e-2, 50, 20))[None, :]
    rep["max rho real axis & left sector"] = float(rho_s(ws, zl.astype(complex), zn.astype(complex))[0].max())
    rep["heat"] = heat_checks(ws)
    try:
        WL.assert_prod_compatible(ws)
        rep["production_formula_compatible"] = True
    except AssertionError as ex:
        rep["production_formula_compatible"] = "NO: %s" % (ex,)
    rep["allbin"] = allbin_table(ws, sym)
    rep["wall_s"] = time.time() - t0
    return rep


if __name__ == "__main__":
    tag = sys.argv[1]
    sym = WL.build_symbols()
    out = {"doc": __doc__}
    for s in sys.argv[2:]:
        ws = WL.load_set(s)
        rep = evaluate(ws, sym)
        out[ws["name"]] = rep
        WL.dump("eval_%s.json" % tag, out)
        print(ws["name"], json.dumps({k: rep[k] for k in ("max_rho |zN|<=2", "min_Re_a |zN|<=2",
              "dissipation limit acoustic CFL (Re a = 0 on WENO5 sound locus)", "local error ratio to option B mean / max")}))
        for r in rep["allbin"]["Jl"]:
            print("  Ma %.2f  rho>1 at CFL %s (bin %s)  mu<=0 at %s  usable %s  M %s" % (
                r["Mach"], r["CFL_rho>1"] and round(r["CFL_rho>1"], 2), r["bin_at_onset"], r["CFL_mu<=0"] and round(r["CFL_mu<=0"], 2),
                r["CFL_usable"] and round(r["CFL_usable"], 2), r["M_usable"] and round(r["M_usable"], 2)))
