"""E-b relaxed target (physically motivated: the inner solve already caps the convective eigenvalue at |z_N| ~ 2):
is there an admissible weight set (joint 4th-order conditions, W_d < 0, no growing-mode pole on [-100, 0], rho <= 1 on
the real axis / left sector) with rho <= 1 on the ORIGINAL box restricted to |z_N| <= 2:
    z_L = x_h + i y, x_h in [-100, 0], y in [0, 100];  z_N = r e^{i phi}, r <= 2, phi in [90, 270] deg (both signs)?
Option B fails it (rho = 2.10).  Objective log(max rho) on the box grid; inadmissible -> 1e3 + violation.
Usage: python partE_b4.py <deg> <gamma_free 0/1>; writes partE_b4_<deg>_<gf>.json.  Final check on a finer grid."""
import json, os, sys, time
import numpy as np
from scipy.optimize import differential_evolution, minimize
import ewlib as L
g0 = L.B.GAMMA_W
RES = os.path.join(L.B.E9, "results", "partE")
deg, fg = int(sys.argv[1]), bool(int(sys.argv[2]))


def box(nx, ny, nr, nphi):
    xh = np.concatenate([[0], -np.geomspace(0.05, 100, nx - 1)])
    yy = np.concatenate([[0], np.geomspace(0.01, 100, ny - 1)])
    zN = (np.geomspace(0.01, 2, nr)[:, None] * np.exp(1j * np.linspace(np.pi / 2, 1.5 * np.pi, nphi))[None, :]).ravel()
    zL = (xh[:, None] + 1j * yy[None, :]).ravel()
    return zL[:, None], zN[None, :]


BOX = box(9, 70, 10, 13)
FINE = box(25, 300, 30, 49)
XPOLE = -np.linspace(1e-3, 100, 20000)
ZLAX = -np.geomspace(1e-2, 100, 40)[:, None]
ZNAX = (-np.geomspace(1e-2, 50, 20))[None, :]
fam = L.Family(deg)
cache = {}


def coeffs(p):
    g = p[-1] if fg else g0
    k = round(float(g), 12)
    if k not in cache:
        cache.clear(); cache[k] = fam.basis(g)
    cp, Nb = cache[k]
    return cp + Nb @ (p[:-1] if fg else p), g


def viol(c, g):
    w = L.weights(c, g, deg, XPOLE)
    Wd, Wp = w["nd"].real, w["n1"].real
    v = 0.0
    if np.any(Wd >= 0):
        v += 1.0 + float(np.max(Wd))
    bq = Wp + Wd * XPOLE
    disc = bq * bq + 4 * Wd
    bad = (bq > 0) & (disc >= 0)
    if bad.any():
        v += 1.0 + float(np.max(disc[bad]))
    rr, _ = L.rho(c, g, deg, ZLAX, ZNAX)
    if rr.max() > 1 + 1e-9:
        v += float(rr.max()) - 1.0
    return v


def obj(p):
    c, g = coeffs(p)
    v = viol(c, g)
    if v > 0 or not np.isfinite(v):
        return 1e3 + v
    r, _ = L.rho(c, g, deg, BOX[0], BOX[1])
    m = float(np.max(r))
    return np.log(m) if np.isfinite(m) else 1e3


nfree = fam.basis(g0)[1].shape[1]
bounds = [(-0.05, 0.05)] * nfree + ([(0.2, 0.4)] if fg else [])
x0 = np.zeros(len(bounds))
if fg:
    x0[-1] = g0
T0 = time.time()
f0 = obj(x0)
res = differential_evolution(obj, bounds, seed=2, popsize=20, maxiter=300, tol=1e-12, polish=False, x0=x0,
                             updating="immediate")
pol = minimize(obj, res.x, method="Nelder-Mead", options={"maxiter": 20000, "maxfev": 20000, "xatol": 1e-12,
                                                          "fatol": 1e-14, "adaptive": True})
best = pol if pol.fun < res.fun else res
c, g = coeffs(best.x)
rf, af = L.rho(c, g, deg, FINE[0], FINE[1])
i = np.unravel_index(np.argmax(rf), rf.shape)
out = {"doc": __doc__, "deg": deg, "gamma_free": fg, "gamma": float(g), "obj_optionB": float(f0),
       "obj_best": float(best.fun), "max_rho_box_coarse": float(np.exp(best.fun)) if best.fun < 1e3 else None,
       "max_rho_box_fine": float(rf.max()),
       "at_fine": {"zL": [float(FINE[0][i[0], 0].real), float(FINE[0][i[0], 0].imag)],
                   "zN": [float(FINE[1][0, i[1]].real), float(FINE[1][0, i[1]].imag)]},
       "min_Re_mu_fine": float(af.real.min()), "violation_fine_pole_grid": viol(c, g),
       "pole_check_100k": L.pole_and_sign(c, g, deg), "residual_orders": L.residual_orders(c, g, deg),
       "absR_iy_2_5_20": [float(abs(L.weights(c, g, deg, np.array([1j * y]))["R"][0])) for y in (2, 5, 20)],
       "coeffs": {k: v.tolist() for k, v in fam.split(c).items()}, "wall_s": time.time() - T0}
json.dump(out, open(os.path.join(RES, "partE_b4_%d_%d.json" % (deg, int(fg))), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ("coeffs", "doc")}))
