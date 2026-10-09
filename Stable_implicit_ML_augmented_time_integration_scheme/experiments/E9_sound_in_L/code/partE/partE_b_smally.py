"""E-b leading-order (small y) analysis.  At z_L = i y, z_N = -i Ma y, y -> 0: rho - 1 = Q(Ma) y^6 + O(y^7), with
Q(0) = [y^6] of (|R(iy)| - 1) fixed by gamma (-5.3e-4) and the Ma-dependence set by the degree-6 mixed error terms.
Q is computed numerically at y = 0.05 ((rho - 1)/y^6, checked against y = 0.1).  Question: within the family
(degree-5 numerators, 14 free), is there t with Q(Ma; t) <= 0 for all |Ma| <= 0.9?  Linearise Q in t at option B and
solve the LP  min s.t. Q0 + J t <= -eps, |t| <= tb; then verify by direct evaluation (nonlinear)."""
import json, os
import numpy as np
from scipy.optimize import linprog
import ewlib as L
g = L.B.GAMMA_W
fam = L.Family(5)
cp, Nb = fam.basis(g)
mas = np.linspace(-0.9, 0.9, 61)
def Q(t, y=0.05):
    c = cp + Nb @ t
    r, _ = L.rho(c, g, 5, 1j * y * np.ones_like(mas), -1j * mas * y)
    return (r - 1) / y ** 6
t0 = np.zeros(Nb.shape[1])
Q0 = Q(t0)
h = 1e-4
J = np.stack([(Q(t0 + h * e) - Q(t0 - h * e)) / (2 * h) for e in np.eye(len(t0))], axis=1)
out = {"Q_optionB": dict(zip(map(float, mas[::10]), map(float, Q0[::10]))), "rank_J": int(np.linalg.matrix_rank(J, 1e-8)),
       "LP": []}
for tb in (1e-3, 1e-2, 5e-2):
    res = linprog(np.zeros(len(t0)), A_ub=J, b_ub=-Q0 - 1e-5, bounds=[(-tb, tb)] * len(t0), method="highs")
    ent = {"bound": tb, "status": res.message}
    if res.success:
        q = Q(res.x)
        ent["Q_nonlinear_max"] = float(q.max()); ent["Q_check_y0.1_max"] = float(Q(res.x, 0.1).max())
        ent["pole"] = L.pole_and_sign(cp + Nb @ res.x, g, 5)
        ent["t"] = res.x.tolist()
    out["LP"].append(ent)
    print(ent if "t" not in ent else {k: v for k, v in ent.items() if k != "t"})
json.dump(out, open(os.path.join(L.B.E9, "results", "partE", "partE_b_smally.json"), "w"), indent=1, default=str)
