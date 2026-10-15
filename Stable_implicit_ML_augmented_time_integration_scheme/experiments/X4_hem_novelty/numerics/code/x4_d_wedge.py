"""X4 (d) addendum: complex z_L. (1) critical angle phi* (from the negative real axis) below which rHEM2 is A-stable in
z_N for EVERY |z_L| (bisection on phi of max_{r,y} rho(z_L = r e^{i(pi-phi)}, z_N = i y) - 1, both signs of phi via
both signs of y); mpmath confirmation of the worst point. (2) for phi in the failing band, the A(alpha) angle in z_N
(largest alpha with rho <= 1 on |arg(-z_N)| <= alpha), worst over r. Uses x4_d_stability's root kernel.
Run: python -I x4_d_wedge.py"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_d_stability as D
import x4_exact as X

R = np.logspace(-3, 2.5, 1101)
Y = np.concatenate([-np.logspace(-4, 5, 3601)[::-1], [0.0], np.logspace(-4, 5, 3601)])

def worst(phi):
    th = np.deg2rad(phi); best = (0, None, None)
    for r in R:
        zL = r * (-np.cos(th) + 1j * np.sin(th))
        rho = D.roots_max(D.coeffs_at(zL), zL, 1j * Y)
        i = int(np.argmax(rho))
        if rho[i] > best[0]: best = (float(rho[i]), float(r), float(Y[i]))
    return best

def refine(phi, r0, y0):
    th = np.deg2rad(phi)
    # r = exp(p0) keeps z_L in the left half plane (an unconstrained r wandered to r < 0 = right half plane)
    def f(p):
        zL = np.exp(p[0]) * (-np.cos(th) + 1j * np.sin(th))
        return -D.roots_max(D.coeffs_at(zL), zL, np.array([1j * p[1]]))[0]
    res = minimize(f, [np.log(r0), y0], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 4000})
    return float(-res.fun), float(np.exp(res.x[0])), float(res.x[1])

out = {"scan": []}
for phi in [80, 82, 84, 85, 85.5, 86, 86.5, 87, 88, 88.83]:
    w = worst(phi); rf = refine(phi, w[1], w[2])
    out["scan"].append({"phi": phi, "grid_max": w, "refined_max_rho_r_y": rf})
# bisection on phi using the refined max (excluding the trivial r -> 0 limit rho -> 1^-)
lo, hi = 84.0, 87.0
def excess(phi):
    w = worst(phi); return refine(phi, w[1], w[2])
for _ in range(30):
    mid = 0.5 * (lo + hi)
    if excess(mid)[0] > 1 + 1e-12: hi = mid
    else: lo = mid
    if hi - lo < 1e-6: break
out["phi_star_deg"] = [lo, hi]
rf = excess(hi)
out["at_phi_star_plus"] = rf
r, y = rf[1], rf[2]; th = np.deg2rad(hi)
out["mp_confirm_rho_minus_1_at_phi_star_plus"] = float(D.mp_rho(r * (-np.cos(th) + 1j * np.sin(th)), 1j * y) - 1)
# A(alpha) in z_N for failing angles
al = {}
rad = np.logspace(-4, 5, 1201)
for phi in [86.5, 87, 88, 88.83]:
    th = np.deg2rad(phi); amin = 90.0
    for r in R[::5]:
        zL = r * (-np.cos(th) + 1j * np.sin(th)); C = D.coeffs_at(zL)
        a_ok = 90.0
        for ang in np.arange(90.0, -0.01, -0.25):   # angle from the negative real axis, both sides
            t = np.deg2rad(ang)
            zN = np.concatenate([rad * (-np.cos(t) + 1j * np.sin(t)), rad * (-np.cos(t) - 1j * np.sin(t))])
            if np.max(D.roots_max(C, zL, zN)) <= 1 + 1e-12: a_ok = ang; break
        amin = min(amin, a_ok)
    al[str(phi)] = amin
out["A_alpha_in_zN_worst_over_r"] = al
json.dump(out, open(os.path.join(X.NUM, "out", "x4_d_wedge.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
