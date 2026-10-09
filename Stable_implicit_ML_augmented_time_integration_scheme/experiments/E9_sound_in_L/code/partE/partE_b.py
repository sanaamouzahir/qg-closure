"""E9 Part E-b: can a weight set satisfy the joint 4th-order conditions AND rho <= 1 for z_L = x_h + i y_ac,
z_N = -i Ma y_ac (|Ma| <= 0.9, both signs), x_h in [-100, 0], y_ac in [0, 100]?  L_ac stays at rest.
Stages: (1) option B on that grid; (2) small-y expansion (why the band starts at |Ma| ~ 0.05); (3) optimisation over
the free parameters of the family (degree-4 numerators: 10 free; degree 5: 14 free; gamma free: +1), objective =
max(rho - 1) on an optimisation grid, with W_d < 0 and no growing-mode pole on x <= 0 enforced; (4) full-grid check
and costs of the best set (order residuals, real-axis behaviour, the earlier B2 box, deviation from exact weights)."""
import json
import os
import time

import numpy as np
from scipy.optimize import minimize

import ewlib as L

RES = os.path.join(L.B.E9, "results", "partE")
os.makedirs(RES, exist_ok=True)
T0 = time.time()
g0 = L.B.GAMMA_W


def grid(xh, ys, mas):
    X, Y, M = np.meshgrid(xh, ys, mas, indexing="ij")
    zL = X + 1j * Y
    zN = -1j * M * Y
    return zL.ravel(), zN.ravel(), X.ravel(), Y.ravel(), M.ravel()


FULL = grid(np.array([0, -0.1, -0.25, -0.5, -1, -1.5, -2, -3, -5, -10, -22, -50, -100.0]),
            np.geomspace(0.01, 100, 300), np.linspace(-0.9, 0.9, 73))
OPT = grid(np.array([0, -0.5, -1, -2, -4.0]), np.geomspace(0.05, 100, 90), np.linspace(-0.9, 0.9, 37))
XPOLE = -np.geomspace(1e-3, 100, 3000)


def scan(c, g, deg, G=FULL):
    zL, zN, X, Y, M = G
    r, a = L.rho(c, g, deg, zL, zN)
    i = int(np.argmax(r))
    out = {"max_rho": float(r[i]), "at": {"x_h": float(X[i]), "y_ac": float(Y[i]), "Ma": float(M[i])},
           "frac_rho_gt_1": float(np.mean(r > 1 + 1e-12)), "min_abs_a": float(np.abs(a).min()),
           "min_Re_mu": float(a.real.min())}
    # by sign of Ma (Ma > 0: z_N imaginary part opposite to y_ac)
    for nm, s in (("opposite_sign", M > 0), ("same_sign", M < 0)):
        out["max_rho_" + nm] = float(r[s].max())
    bad = r > 1 + 1e-12
    if bad.any():
        out["unstable_x_h_max"] = float(X[bad].max())
        out["unstable_y_range"] = [float(Y[bad].min()), float(Y[bad].max())]
        out["unstable_Ma_range"] = [float(M[bad].min()), float(M[bad].max())]
    return out


def costs(c, g, deg):
    out = {"residual_orders_m0..3": L.residual_orders(c, g, deg), "pole": L.pole_and_sign(c, g, deg)}
    xs = -np.geomspace(1e-3, 100, 2000)
    w = L.weights(c, g, deg, xs)
    ex = {k: np.array([float(v) for v in col]) for k, col in zip(
        ("n1", "nn", "nm", "nd"), zip(*[[L.B.W.W6.exact_weights(x)[k] for k in ("Wnp1", "Wn", "Wnm1", "Wd")]
                                         for x in xs[::20]]))}
    out["max_abs_dev_from_exact_on_x<=0 (sampled)"] = {k: float(np.max(np.abs(w[k].real[::20] - ex[k])))
                                                       for k in ex}
    # real-axis behaviour: z_L real <= 0 with z_N on the negative real axis and in the left half plane |z_N| <= 3
    zl = -np.concatenate([[0], np.geomspace(1e-3, 100, 200)])
    r_axis = []
    for zn in np.concatenate([-np.geomspace(1e-3, 100, 120), 3 * np.exp(1j * np.linspace(np.pi / 2, np.pi, 19)),
                              np.exp(1j * np.linspace(np.pi / 2, np.pi, 19))]):
        r_axis.append(L.rho(c, g, deg, zl, zn)[0].max())
    out["max_rho_real_axis_and_left_sector"] = float(max(r_axis))
    # the earlier B2 box: x_h in [-100,0], y in [0,100], |zN| <= 3, left half plane
    xh = np.concatenate([[0], -np.geomspace(1e-2, 100, 30)])
    yy = np.concatenate([[0], np.geomspace(1e-2, 100, 40)])
    zN = (np.linspace(0.1, 3, 15)[:, None] * np.exp(1j * np.linspace(np.pi / 2, 1.5 * np.pi, 25))[None, :]).ravel()
    Z = (xh[:, None] + 1j * yy[None, :]).ravel()
    rr, aa = L.rho(c, g, deg, Z[:, None], zN[None, :])
    out["B2_box_max_rho"] = float(rr.max())
    out["B2_box_min_Re_mu_absZN<=2"] = float(np.where(np.abs(zN)[None, :] <= 2.0001, aa.real, np.inf).min())
    out["absR_iy_at_2_5_20"] = [float(abs(L.weights(c, g, deg, np.array([1j * y]))["R"][0])) for y in (2, 5, 20)]
    return out


out = {"doc": __doc__}
cB = L.optionB(4)
out["optionB_scan"] = scan(cB, g0, 4)
print("option B:", out["optionB_scan"], flush=True)

# (2) small-y expansion: (rho - 1)/y^6 at small y vs Ma, x_h = 0
sm = []
for Ma in (-0.9, -0.5, -0.1, -0.05, 0.0, 0.02, 0.05, 0.1, 0.3, 0.5, 0.9):
    vals = []
    for y in (0.05, 0.1, 0.2):
        r, _ = L.rho(cB, g0, 4, np.array([1j * y]), np.array([-1j * Ma * y]))
        vals.append(float((r[0] - 1) / y ** 6))
    sm.append({"Ma": Ma, "(rho-1)/y^6 at y=0.05,0.1,0.2": vals})
out["optionB_small_y"] = sm
print("small y:", sm, flush=True)


# (3) optimisation
def make_obj(fam, free_gamma):
    def obj(p):
        t = p[:-1] if free_gamma else p
        g = p[-1] if free_gamma else g0
        if not (0.15 < g < 0.45):
            return 10.0
        c = fam.coeffs(t, g)
        zL, zN = OPT[0], OPT[1]
        r, _ = L.rho(c, g, fam.deg, zL, zN)
        val = float(np.max(r) - 1.0)
        w = L.weights(c, g, fam.deg, XPOLE)
        Wd, Wp = w["nd"].real, w["n1"].real
        pen = 0.0
        if np.any(Wd >= 0):
            pen += 1.0 + float(np.max(Wd))
        bq = Wp + Wd * XPOLE
        disc = bq * bq - 4 * (-Wd)
        bad = (bq > 0) & (disc >= 0)
        if bad.any():
            pen += 1.0 + float(np.max(disc[bad]))
        # keep the real-axis / left-sector stability of the original scheme on a light check
        rr, _ = L.rho(c, g, fam.deg, -np.geomspace(1e-2, 100, 40)[:, None], (-np.geomspace(1e-2, 50, 20))[None, :])
        pen += max(0.0, float(rr.max()) - 1.0 - 1e-9) * 10
        if not np.isfinite(val):
            return 10.0
        return val + pen
    return obj


runs = []
rng = np.random.default_rng(0)
for deg, free_gamma in ((4, False), (5, False), (5, True)):
    fam = L.Family(deg)
    nfree = fam.basis(g0)[1].shape[1]
    obj = make_obj(fam, free_gamma)
    p0 = np.zeros(nfree + (1 if free_gamma else 0))
    if free_gamma:
        p0[-1] = g0
    best = (obj(p0), p0)
    starts = [p0] + [np.concatenate([rng.normal(0, s, nfree), [g0 + rng.normal(0, 0.03)] if free_gamma else []])
                     for s in (1e-3, 1e-2, 1e-2, 3e-2) for _ in range(3)]
    for st in starts:
        res = minimize(obj, st, method="Nelder-Mead", options={"maxiter": 6000, "maxfev": 6000, "xatol": 1e-10,
                                                                "fatol": 1e-12, "adaptive": True})
        res = minimize(obj, res.x, method="Powell", options={"maxiter": 20000, "xtol": 1e-10, "ftol": 1e-13})
        if res.fun < best[0]:
            best = (float(res.fun), res.x)
        print("deg", deg, "gamma free" if free_gamma else "gamma fixed", "start ->", res.fun, "best", best[0],
              round(time.time() - T0), flush=True)
    p = best[1]
    g = p[-1] if free_gamma else g0
    c = fam.coeffs(p[:-1] if free_gamma else p, g)
    ent = {"deg": deg, "gamma_free": free_gamma, "gamma": float(g), "objective_opt_grid": best[0],
           "coeffs": {k: v.tolist() for k, v in fam.split(c).items()}, "full_scan": scan(c, g, deg),
           "costs": costs(c, g, deg)}
    runs.append(ent)
    print(json.dumps({k: ent[k] for k in ("deg", "gamma_free", "gamma", "objective_opt_grid", "full_scan")}),
          flush=True)
    json.dump({**out, "runs": runs}, open(os.path.join(RES, "partE_b.json"), "w"), indent=1, default=str)
out["optionB_costs"] = costs(cB, g0, 4)
out["runs"] = runs
out["wall_s"] = time.time() - T0
json.dump(out, open(os.path.join(RES, "partE_b.json"), "w"), indent=1, default=str)
print("done", out["wall_s"])
