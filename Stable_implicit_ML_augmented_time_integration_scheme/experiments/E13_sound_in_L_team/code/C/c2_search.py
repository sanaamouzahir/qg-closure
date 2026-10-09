"""PART_C C2: weight search with the target box restricted to |z_N| <= R (R = 3 or 2.5).
Pattern of E9 baseE/partE_b4.py (copied logic, not imported, so the E9 file is untouched), with:
  - target: z_L = x_h + i y, x_h in [-100, 0], y in [0, 100];  z_N = r e^{i phi}, r <= R, phi in [90, 270] deg
  - family: joint 4th-order conditions, numerators of degree deg (4, 5, 6), gamma fixed (production) or free
  - HARD barrier (E9 incident: a soft penalty returned an inadmissible optimum): any inadmissible point scores
    1e3 + violation; admissibility = W_d < 0 on x < 0 (or, variant 'wdfree', no zero of the leading coefficient a
    for real z_N in [-ZMAX, 0] on x in [-100, 0]), no growing-mode pole on [-100, 0] (20,000 points; 100,000 in the
    final check), rho <= 1 on the real axis and the left sector
  - objective log(max rho) on the coarse target grid; once max rho <= 1 + 1e-12, a tie-breaker 1e-2 * (local error
    ratio to option B - 1) on a small-z set (prefers accurate sets among the stable ones)
  - start point: the relaxed set (padded/projected into the family) and option B in the initial population
  - wall limit (DE callback stops the search) and a JSON checkpoint of the best point every generation
Final report per run (fine grid): max rho on |z_N| <= 2 / 2.5 / 3, min Re mu on the target, Doppler-line smallest
|z_N| with rho > 1 per x_h, dissipation limit (first acoustic CFL with Re mu <= 0 on the WENO5 sound locus), residual
orders and leading coefficients, local error vs option B, |R(iy)|, pole count on the Doppler line (winding number).
Variant 'ssp': adds the steady-state-preservation identity q == 0 (see c_common.q_poly; the U5 finding).
Usage: python c2_search.py <R> <deg> <gamma_free 0/1> [wdfree] [ssp] [wall=<s>]"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

import c_common as Cc
import ewlib as L

g0 = float(Cc.OPTB["gamma"])
R = float(sys.argv[1])
deg, fg = int(sys.argv[2]), bool(int(sys.argv[3]))
FLAGS = sys.argv[4:]
wdfree = "wdfree" in FLAGS
ssp = "ssp" in FLAGS
WALLS = float(next((f.split("=")[1] for f in FLAGS if f.startswith("wall=")), 1500.0))
ZMAX = 64.0
TAG = "R%g_d%d_g%d%s%s" % (R, deg, int(fg), "_wdfree" if wdfree else "", "_ssp" if ssp else "")
assert abs(L.B.GAMMA_W - g0) < 1e-15, "production gamma must be installed when the search starts"


def box(nx, ny, nr, nphi, rmax):
    xh = np.concatenate([[0], -np.geomspace(0.05, 100, nx - 1)])
    yy = np.concatenate([[0], np.geomspace(0.01, 100, ny - 1)])
    zN = (np.geomspace(0.01, rmax, nr)[:, None] * np.exp(1j * np.linspace(np.pi / 2, 1.5 * np.pi, nphi))[None, :]).ravel()
    zL = (xh[:, None] + 1j * yy[None, :]).ravel()
    return zL[:, None], zN[None, :]


BOX = box(9, 70, 10, 13, R)
XPOLE = -np.linspace(1e-3, 100, 20000)
ZLAX = -np.geomspace(1e-2, 100, 40)[:, None]
ZNAX = (-np.geomspace(1e-2, 50, 20))[None, :]
ZNREAL = -np.geomspace(1e-3, ZMAX, 400)
XREAL = -np.concatenate([[0], np.geomspace(1e-2, 100, 60)])
# small-z set for the local error |xi - e^{zL + zN}| (principal root)
SZL = np.array([-0.25, -0.5, -0.1, 0.25j, 0.5j, -0.25 + 0.25j, 0.0, 0.0, -0.1 + 0.4j])
SZN = np.array([-0.125, -0.25, 0.3j, -0.15j, 0.2j, -0.1, -0.3, 0.3j, -0.1 - 0.2j])
class FamilySSP(L.Family):
    """Family with the steady-state-preservation identity q(x) = (E - P)/x + n1 + nn + nm == 0 added
    (rows k = 4..deg: n1_k + nn_k + nm_k = -(E - P)_{k+1}); option B satisfies it, the E9 relaxed set does not."""
    def basis(self, g):
        A, b = L.conditions(g, self.deg)
        Lp = self.deg + 1
        E = L.Ecoef(g)
        for k in range(4, self.deg + 1):
            r = np.zeros(4 * Lp)
            for i in range(3):
                r[i * Lp + k] = 1.0
            A = np.vstack([A, r]); b = np.append(b, -(E[k + 1] if k + 1 < len(E) else 0.0))
        c0 = L.optionB(self.deg)
        cp = c0 + np.linalg.lstsq(A, b - A @ c0, rcond=None)[0]
        _, sv, Vt = np.linalg.svd(A)
        return cp, Vt[len(sv):].T


fam = FamilySSP(deg) if ssp else L.Family(deg)
cache = {}


def coeffs(p):
    g = p[-1] if fg else g0
    k = round(float(g), 12)
    if k not in cache:
        cache.clear(); cache[k] = fam.basis(g)
    cp, Nb = cache[k]
    return cp + Nb @ (p[:-1] if fg else p), g


def local_err(c, g, d):
    w = L.weights(c, g, d, SZL)
    a = 1.0 - w["n1"] * SZN - w["nd"] * SZN * (SZL + SZN)
    b = w["R"] + w["nn"] * SZN
    cc = w["nm"] * SZN
    dd = np.sqrt(b * b + 4 * a * cc)
    r1, r2 = (b + dd) / (2 * a), (b - dd) / (2 * a)
    ex = np.exp(SZL + SZN)
    return np.minimum(np.abs(r1 - ex), np.abs(r2 - ex))


LE_B = local_err(L.optionB(4), g0, 4)


def viol(c, g):
    w = L.weights(c, g, deg, XPOLE)
    Wd, Wp = w["nd"].real, w["n1"].real
    v = 0.0
    if not wdfree:
        if np.any(Wd >= 0):
            v += 1.0 + float(np.max(Wd))
    else:
        wx = L.weights(c, g, deg, XREAL)
        a = 1.0 - wx["n1"][:, None] * ZNREAL[None, :] - wx["nd"][:, None] * ZNREAL[None, :] * (XREAL[:, None] + ZNREAL[None, :])
        sgn = np.sign(a.real)
        if np.any(sgn <= 0):
            v += 1.0 + float(np.mean(sgn <= 0))
    bq = Wp + Wd * XPOLE
    disc = bq * bq + 4 * Wd
    bad = (bq > 0) & (disc >= 0) & (Wd < 0)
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
    if not np.isfinite(m):
        return 1e3
    if m > 1 + 1e-12:
        return np.log(m)
    return 1e-2 * (float(np.mean(local_err(c, g, deg) / LE_B)) - 1.0) - 1.0   # stable: rank by accuracy


def project(cfull):
    """Point of the family closest to a numerator vector (for the start population)."""
    cp, Nb = fam.basis(g0)
    t = Nb.T @ (cfull - cp)
    return t


def pad(cs4):
    Lp = deg + 1
    c = np.zeros(4 * Lp)
    for i, k in enumerate(("n1", "nn", "nm", "nd")):
        v = np.array(cs4[k], float)[:Lp]
        c[i * Lp:i * Lp + len(v)] = v
    return c


nfree = fam.basis(g0)[1].shape[1]
bounds = [(-0.05, 0.05)] * nfree + ([(0.2, 0.4)] if fg else [])
tR = project(pad(Cc.RELAXED))
tB = project(pad({"n1": Cc.OPTB["n1"], "nn": Cc.OPTB["nn"], "nm": Cc.OPTB["nm"], "nd": Cc.OPTB["nd"]}))
x0 = np.concatenate([np.clip(tR, -0.05, 0.05), [g0] if fg else []])
xB = np.concatenate([np.clip(tB, -0.05, 0.05), [g0] if fg else []])
rng = np.random.default_rng(7)
pop = 20 * len(bounds)
init = np.array([[rng.uniform(lo, hi) for lo, hi in bounds] for _ in range(pop)])
init[0], init[1] = x0, xB
T0 = time.time()
f_relaxed, f_B = obj(x0), obj(xB)
CK = os.path.join(Cc.RES, "c2_%s.json" % TAG)
state = {"best": None, "fun": np.inf, "gen": 0}


def save(status, extra=None):
    out = {"doc": __doc__, "tag": TAG, "R": R, "deg": deg, "gamma_free": fg, "wdfree": wdfree, "status": status,
           "obj_relaxed_start": f_relaxed, "obj_optionB": f_B, "best_obj": state["fun"], "generations": state["gen"],
           "best_x": None if state["best"] is None else list(map(float, state["best"])), "wall_s": time.time() - T0}
    if extra:
        out.update(extra)
    Cc.dump(os.path.basename(CK), out)


def cb(xk, convergence=None):
    state["gen"] += 1
    f = obj(xk)
    if f < state["fun"]:
        state["fun"], state["best"] = f, np.array(xk)
    save("running")
    print("gen", state["gen"], "best", state["fun"], "t", round(time.time() - T0), flush=True)
    return time.time() - T0 > WALLS


res = differential_evolution(obj, bounds, seed=2, popsize=20, maxiter=400, tol=1e-12, polish=False, init=init,
                             updating="immediate", callback=cb)
if res.fun < state["fun"]:
    state["fun"], state["best"] = res.fun, res.x
pol = minimize(obj, state["best"], method="Nelder-Mead", options={"maxiter": 8000, "maxfev": 8000, "xatol": 1e-12,
                                                                    "fatol": 1e-14, "adaptive": True})
if pol.fun < state["fun"]:
    state["fun"], state["best"] = pol.fun, pol.x
c, g = coeffs(state["best"])


# ------------------------------------------------------------------ final dense checks
def maxrho(c, g, d, rmax, nxh=25, ny=600, nr=30, nphi=49):
    xhs = np.concatenate([[0], -np.geomspace(0.01, 100, nxh - 1)])
    ys = np.concatenate([[0], np.geomspace(1e-3, 100, ny - 1)])
    zN = (np.linspace(0.02, rmax, nr)[:, None] * np.exp(1j * np.linspace(np.pi / 2, 1.5 * np.pi, nphi))[None, :]).ravel()
    worst, at, minmu = 0.0, None, np.inf
    for xh in xhs:
        r, a = L.rho(c, g, d, (xh + 1j * ys)[:, None], zN[None, :])
        i = np.unravel_index(np.argmax(r), r.shape)
        if r[i] > worst:
            worst, at = float(r[i]), {"x_h": float(xh), "y": float(ys[i[0]]), "zN": [float(zN[i[1]].real), float(zN[i[1]].imag)]}
        minmu = min(minmu, float(a.real.min()))
    return worst, at, minmu


def doppler_first(c, g, d):
    out = {}
    for xh in (0.0, -0.5, -1.0, -2.0, -5.0):
        ys = np.geomspace(1e-2, 100, 3000)
        first = None
        for Ma in np.linspace(0.005, 0.9, 180):
            r, _ = L.rho(c, g, d, xh + 1j * ys, -1j * Ma * ys)
            bad = r > 1 + 1e-12
            if bad.any():
                zmin = float((Ma * ys[bad]).min())
                first = zmin if first is None else min(first, zmin)
        out[str(xh)] = first
    return out


def weno_locus(c, g, d):
    th = np.linspace(1e-4, np.pi, 20001)
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    cst = {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60}
    ReG = (sum(v * np.exp(1j * k * th) for k, v in cst.items()) * (1 - np.exp(-1j * th))).real
    first, maxr = None, 0.0
    for Cf in np.linspace(0.1, 50, 500):
        r, a = L.rho(c, g, d, -1j * s6 * Cf, -ReG * Cf)
        maxr = max(maxr, float(r.max()))
        if first is None and a.real.min() <= 0:
            first = float(Cf)
    return first, maxr


def winding(c, g, d, xh, n=4000):
    def a(y, Ma):
        zL = xh + 1j * y
        zN = -1j * Ma * y
        w = L.weights(c, g, d, zL)
        return 1 - w["n1"] * zN - w["nd"] * zN * (zL + zN)
    ys = np.linspace(0, 100, n); ms = np.linspace(0, 0.9, n)
    path = np.concatenate([a(ys, 0 * ys), a(100 + 0 * ms, ms), a(ys[::-1], 0.9 + 0 * ys), a(0 * ms, ms[::-1])])
    ph = np.unwrap(np.angle(path))
    return int(round((ph[-1] - ph[0]) / (2 * np.pi)))


def report(c, g, d):
    rep = {}
    for rm in (2.0, 2.5, 3.0):
        w, at, mu = maxrho(c, g, d, rm)
        rep["max_rho |zN|<=%g" % rm] = w
        rep["at |zN|<=%g" % rm] = at
        rep["min_Re_mu |zN|<=%g" % rm] = mu
    rep["Doppler line smallest |zN| with rho>1 per x_h"] = doppler_first(c, g, d)
    f, mr = weno_locus(c, g, d)
    rep["dissipation limit (acoustic CFL, Re mu = 0 on WENO5 sound locus)"] = f
    rep["max rho on WENO5 sound locus CFL<=50"] = mr
    rep["residual_orders"] = L.residual_orders(c, g, d)
    rep["local error ratio to option B (9 small-z points)"] = (local_err(c, g, d) / LE_B).tolist()
    rep["local error ratio mean / max"] = [float(np.mean(local_err(c, g, d) / LE_B)), float(np.max(local_err(c, g, d) / LE_B))]
    rep["absR_iy_2_5_20"] = [float(abs(L.weights(c, g, d, np.array([1j * y]))["R"][0])) for y in (2, 5, 20)]
    rep["pole_check_100k"] = L.pole_and_sign(c, g, d)
    rep["poles on Doppler line (winding, y<=100, Ma<=0.9) per x_h"] = {str(xh): winding(c, g, d, xh) for xh in (0.0, -0.5, -2.0, -10.0)}
    rep["max rho real axis & left sector"] = float(L.rho(c, g, d, ZLAX, ZNAX)[0].max())
    Lp = d + 1
    E = L.Ecoef(g)
    qv = [float(sum(c[i * Lp + k] for i in range(3)) + (E[k + 1] if k + 1 < len(E) else 0.0) - (L.Pcoef(g)[k + 1] if k + 1 < 5 else 0.0)) for k in range(0, d + 1)]
    rep["q coefficients (steady-state defect; 0 = preserves f(U)=0 states)"] = qv
    return rep


final = {"best_coeffs": {k: v.tolist() for k, v in fam.split(c).items()}, "gamma": float(g),
         "violation_20k": viol(c, g), "report_best": report(c, g, deg)}
if R == 3.0 and deg == 4 and not fg and not wdfree and not ssp:
    final["report_optionB"] = report(L.optionB(4), g0, 4)
    cr = pad(Cc.RELAXED) if deg == 4 else None
    final["report_relaxed"] = report(cr, g0, 4)
save("done", final)
print(json.dumps({k: final["report_best"][k] for k in ("max_rho |zN|<=2", "max_rho |zN|<=2.5", "max_rho |zN|<=3",
                                                       "min_Re_mu |zN|<=3", "local error ratio mean / max")}))
