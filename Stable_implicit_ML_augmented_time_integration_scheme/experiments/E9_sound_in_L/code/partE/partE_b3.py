"""E9 Part E-b, corrected search on the FULL x_h range (partE_b2 optimised on x_h >= -4 only; its degree-4 point is unstable at x_h = -50). Otherwise identical: (supersedes the optimisation stage of partE_b.py, whose penalty for a growing-mode
pole (~1) was weaker than option B's own rho - 1 (~169), so the optimiser traded feasibility for rho: its best
degree-4 point has a pole at x = -2.25 and is NOT admissible).
Here: objective = log(max rho) on the optimisation grid for admissible points; inadmissible points (W_d >= 0 somewhere
on x < 0, a growing-mode pole on [-100, 0], or rho > 1 on the real axis / left sector) get 1e3 + violation.
Global search = differential evolution over the null-space coordinates (bounds +-B) [and gamma in [0.2, 0.4]],
then Nelder-Mead polish.  Families: degree-4 numerators (10 free), degree 5 (14 free), degree 5 + gamma (15 free).
Writes partE_b3.json."""
import json, os, time
import numpy as np
from scipy.optimize import differential_evolution, minimize
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "partE_b.py")).read().split("# (3) optimisation")[0]
src = src.replace('out["optionB_scan"] = scan(cB, g0, 4)', 'out["optionB_scan"] = None').replace(
    'print("option B:", out["optionB_scan"], flush=True)', '')
ns = {"__file__": os.path.join(HERE, "partE_b.py")}
exec(compile(src, "partE_b.py", "exec"), ns)
L, scan, costs, OPT, XPOLE, g0, RES = ns["L"], ns["scan"], ns["costs"], ns["OPT"], ns["XPOLE"], ns["g0"], ns["RES"]
ZLAX = -np.geomspace(1e-2, 100, 40)[:, None]
ZNAX = np.concatenate([-np.geomspace(1e-2, 50, 20), np.exp(1j * np.linspace(np.pi / 2, np.pi, 7)),
                       3 * np.exp(1j * np.linspace(np.pi / 2, np.pi, 7))])[None, :]


def make(fam, free_gamma):
    cache = {}

    def basis(g):
        k = round(float(g), 12)
        if k not in cache:
            cache.clear(); cache[k] = fam.basis(g)
        return cache[k]

    def obj(p):
        g = p[-1] if free_gamma else g0
        t = p[:-1] if free_gamma else p
        cp, Nb = basis(g)
        c = cp + Nb @ t
        w = L.weights(c, g, fam.deg, XPOLE)
        Wd, Wp = w["nd"].real, w["n1"].real
        viol = 0.0
        if np.any(Wd >= 0):
            viol += 1.0 + float(np.max(Wd))
        bq = Wp + Wd * XPOLE
        disc = bq * bq + 4 * Wd
        bad = (bq > 0) & (disc >= 0)
        if bad.any():
            viol += 1.0 + float(np.max(disc[bad]))
        rr, _ = L.rho(c, g, fam.deg, ZLAX, ZNAX)
        if rr.max() > 1 + 1e-9:
            viol += float(rr.max()) - 1.0
        if viol > 0 or not np.isfinite(viol):
            return 1e3 + viol
        r, _ = L.rho(c, g, fam.deg, OPT[0], OPT[1])
        m = float(np.max(r))
        return np.log(m) if np.isfinite(m) else 1e3
    return obj


OPT = ns["grid"](np.array([0, -0.5, -1, -2, -5, -10, -22, -50, -100.0]), np.geomspace(0.05, 100, 80), np.linspace(-0.9, 0.9, 31))
T0 = time.time()
runs = []
for deg, fg, bnd in ((4, False, 0.05), (5, False, 0.05), (5, True, 0.05)):
    fam = L.Family(deg)
    nfree = fam.basis(g0)[1].shape[1]
    obj = make(fam, fg)
    bounds = [(-bnd, bnd)] * nfree + ([(0.2, 0.4)] if fg else [])
    x0 = np.zeros(nfree + (1 if fg else 0))
    if fg:
        x0[-1] = g0
    f0 = obj(x0)
    res = differential_evolution(obj, bounds, seed=1, popsize=20, maxiter=400, tol=1e-10, polish=False, x0=x0,
                                 updating="immediate", workers=1)
    pol = minimize(obj, res.x, method="Nelder-Mead", options={"maxiter": 20000, "maxfev": 20000, "xatol": 1e-12,
                                                              "fatol": 1e-14, "adaptive": True})
    best = pol if pol.fun < res.fun else res
    p = best.x
    g = p[-1] if fg else g0
    c = fam.coeffs(p[:-1] if fg else p, g)
    ent = {"deg": deg, "gamma_free": fg, "bound": bnd, "gamma": float(g), "obj_optionB_start": float(f0),
           "obj_best (log max rho on opt grid, >=1e3 = inadmissible)": float(best.fun), "admissible": bool(best.fun < 1e3),
           "coeffs": {k: v.tolist() for k, v in fam.split(c).items()}, "full_scan": scan(c, g, deg), "costs": costs(c, g, deg)}
    runs.append(ent)
    print(json.dumps({k: ent[k] for k in ent if k not in ("coeffs", "costs")}), round(time.time() - T0), flush=True)
    json.dump({"doc": __doc__, "runs": runs}, open(os.path.join(RES, "partE_b3.json"), "w"), indent=1, default=str)
print("done", time.time() - T0)
