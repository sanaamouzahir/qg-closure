"""X4 F1 addendum 2: (i) independent given-E check: take a deg-3 E from the feasible family (all poles in the RHP) and solve
the given-E numerator system with the ordinary builder (exact rank test); (ii) best transient fit sup|P/E - e^x| on
(-inf,0] within the feasible deg-3 (1 param) and deg-4 (3 params) families subject to poles in the RHP and
max|P/E(iy)| <= 1 (A-stable in L). Run: python -I x4_F1_best.py"""
import json, os, sys
import numpy as np
from fractions import Fraction as Fr
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_fg_part2 as G
import x4_exact as X
out = {}
def E3(t): return [1, -6*t - 0.5, 4*t + 1/12, -t]
def E4(p): t0, t1, t2 = p; return [1, -12*t0 - 6*t1 - 0.5, 4*t1 - 6*t2 + 1/12, 2*t0 - t1 + 4*t2, -t2]
def trunc(E, n):
    from math import factorial
    return [sum(E[i] / factorial(k - i) for i in range(min(k, len(E) - 1) + 1)) for k in range(n)]
xg = -np.unique(np.concatenate([np.linspace(0, 60, 6001), np.logspace(1.7, 8, 1500)]))
yg = np.unique(np.concatenate([np.linspace(0, 60, 6001), np.logspace(1.7, 7, 1500)]))
def metrics(E):
    d = len(E) - 1; P = trunc(E, d)      # P of degree d-1 = trunc_{d-1}(E e^x) (forced by strict accuracy)
    R = np.polyval(P[::-1], xg) / np.polyval(E[::-1], xg)
    Ri = np.abs(np.polyval(P[::-1], 1j * yg) / np.polyval(E[::-1], 1j * yg))
    roots = np.roots(E[::-1])
    return float(np.max(np.abs(R - np.exp(xg)))), float(Ri.max()), float(np.min(roots.real)), P
# (i) given-E exact check with a feasible deg-3 E (tau = 0.05 sample-like) and with the locked-E builder path
for t in (0.05, -0.05):
    E = E3(t); Efr = [Fr(v) for v in E]
    A, b, sizes, _ = G.build_generic(Efr, G.TWO, [2, 2, 1, 0, 1], 3, k_order_row=4)
    rA, rAb, sol, null = X.rref_solve(A, b)
    out["given_E_deg3_tau%g" % t] = {"E": E, "rank_A": rA, "rank_Ab": rAb, "family_dim": null if rA == rAb else None,
                                     "P_is_trunc2": [float(v) for v in sol[:3]] if sol else None, "trunc2": trunc(E, 3)}
# (ii) best constrained fit
def obj(E):
    s, ri, mr, _ = metrics(E)
    pen = max(0, ri - 1 - 1e-12) * 1e3 + max(0, 1e-6 - mr) * 1e3
    return s + pen
ts = np.linspace(-0.2, 0.2, 4001)
vals = [(obj(E3(t)), t) for t in ts]
v, t = min(vals)
r = minimize(lambda p: obj(E3(p[0])), [t], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
s, ri, mr, P = metrics(E3(r.x[0]))
out["deg3_best"] = {"tau": float(r.x[0]), "sup": s, "max|PE(iy)|": ri, "min_Re_pole": mr, "E": E3(r.x[0]), "P": P,
                    "poles": [str(z) for z in np.roots(E3(r.x[0])[::-1])]}
best = (1e9, None)
rng = np.random.default_rng(1)
for _ in range(16):
    p0 = rng.normal(0, 0.03, 3)
    rr = minimize(lambda p: obj(E4(p)), p0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 2500})
    if rr.fun < best[0]: best = (rr.fun, rr.x)
s, ri, mr, P = metrics(E4(best[1]))
out["deg4_best"] = {"params": list(map(float, best[1])), "sup": s, "max|PE(iy)|": ri, "min_Re_pole": mr, "E": E4(best[1]),
                    "P": P, "poles": [str(z) for z in np.roots(E4(best[1])[::-1])]}
out["deg5_pfloor_sup"] = 1.4694e-4
json.dump(out, open(os.path.join(X.NUM, "out", "x4_F1_best.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
