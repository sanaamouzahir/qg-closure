"""E27 B2 floor check: the smallest sup|P/E - e^x| on [-2000, 0] reachable with 5 poles when P = T4(E e^x) (the u_n
order condition), i.e. ignoring the numerators.  If this floor is above 1e-3, no Route 2 set (degree-5 E) can pass B4.
Layouts 'cc r' and 'c rrr' (and 'rrrrr' all real distinct), Nelder-Mead from 200 random starts each, then polish."""
import json, math, os, sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_design as B
xs = B.grid(n1=1500, n2=2500)
ex = np.exp(xs)

def Ecoef(params, layout):
    if layout == "rrrrr":
        poly = np.array([1.0])
        for r in params:
            poly = np.convolve(poly, [1.0, -1.0 / math.exp(r)])
        return poly
    return B.E_from_poles(params, layout)[0]

def pabs(e):
    Ex = np.polyval(e[::-1], xs)
    if np.min(Ex) <= 0:
        return 1e9
    P = B.T4_Eexp(e)
    return float(np.max(np.abs(np.polyval(P[::-1], xs) / Ex - ex)))

rng = np.random.default_rng(7)
out = {}
for layout in ("cc r", "c rrr", "rrrrr"):
    best = (1e9, None)
    for s in range(200):
        if layout == "cc r":
            x0 = [rng.uniform(-1, 3), rng.uniform(0, 8), rng.uniform(-1, 3), rng.uniform(0, 8), rng.uniform(-1, 3)]
        elif layout == "c rrr":
            x0 = [rng.uniform(-1, 3), rng.uniform(0, 8)] + list(rng.uniform(-1, 3, 3))
        else:
            x0 = list(rng.uniform(-1, 3, 5))
        r = minimize(lambda p: pabs(Ecoef(p, layout)), x0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-10})
        if r.fun < best[0]:
            best = (r.fun, list(r.x))
    e = Ecoef(best[1], layout)
    out[layout] = {"P_abs_floor": best[0], "params": best[1], "E": list(e), "P": list(B.T4_Eexp(e))}
    print(layout, "floor sup|P/E - e^x| = %.4e" % best[0], flush=True)
json.dump(out, open(os.path.join(B.OUT, "route2_P_floor.json"), "w"), indent=1)
