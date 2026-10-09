"""E27 Part B: weight sets uniformly accurate on the stiff axis x in [-X, 0], X = 2000 (laptop, scalar model).

For a given common denominator E (degree 5, E(0) = 1, real coefficients, no zero on x <= 0):
  P = T4(E e^x)                       (the u_n order condition P - E e^x = O(x^5); fixes P)
  numerators n1 (deg d1 <= 4), nn (dn), nm (dm), nd (dd <= 3) satisfy the four JOINT moment conditions on record
  (E7b / E8 e8_gate.py, verified identically zero for the exact weights in A1):
      m=0:  n1 + nn + nm - E psi0 = O(x^4)      m=1: -nn - 2 nm + nd + E psi1 = O(x^3)
      m=2:  (nn + 4 nm)/2 - E psi2 = O(x^2)     m=3: (-nn - 8 nm)/6 + E psi3 = O(x)
  (10 linear equalities; they keep the x -> 0 values 29/48, 5/12, -1/48, -1/8, hence mu(z) = 1 - 29/48 z + 1/8 z^2).
  The free numerator coefficients minimise  t = max_k max_x |n_k/E - W_k^exact| / (|W_k^exact| + 1e-3)  by a linear
  program (exact minimax on the sample grid), with the extra linear constraints W_d <= 0 on the grid (W_d < 0 on x < 0).
Objective of a set:  S = max( sup_x |P/E - e^x| ,  t ).
Route 1: E = (1 - gamma x)^5, gamma scanned.   Route 2: E = prod_j (1 - x/p_j), poles in the right half plane
(2 complex pairs + 1 real, or 1 pair + 3 real), optimised by Nelder-Mead from many starts, LP inside.
Grid: x = -[linspace(0, 10, 2000) U logspace(1, log10 X, 3000)] (5000 points) + a check grid 4x denser.
Exact weights: e6_weights.exact_weights (80-digit decimal psi recursion; the E6 artefact, cross-checked in A1).
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import linprog, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
sys.path.append(os.path.join(EXP, "E8_implicit_slope_first_march", "code"))
import e6_weights as W6  # noqa: E402
import e8_weights as W8  # noqa: E402

OUT = os.path.join(E27, "results", "B")
os.makedirs(OUT, exist_ok=True)
XMAX = 2000.0
FLOOR = 1e-3
NAMES = ("Wnp1", "Wn", "Wnm1", "Wd")


def grid(X=XMAX, n1=2000, n2=3000):
    return -np.unique(np.concatenate([np.linspace(0, 10, n1 + 1)[1:], np.logspace(1, np.log10(X), n2)]))


_EXC = {}


def exact_table(xs):
    key = (len(xs), float(xs[0]), float(xs[-1]))
    if key not in _EXC:
        rows = [W6.exact_weights(float(z)) for z in xs]
        _EXC[key] = {k: np.array([r[k] for r in rows]) for k in NAMES + ("PE",)}
    return _EXC[key]


def psi_taylor(m, n):
    return np.array([1.0 / (math.factorial(j) * (m + j + 1) * math.factorial(m)) for j in range(n)])


def conv(a, b, n):
    out = np.zeros(n)
    for i, ai in enumerate(a[:n]):
        out[i:n] += ai * np.asarray(b[:n - i])
    return out


def T4_Eexp(e):
    ex = [1.0 / math.factorial(j) for j in range(8)]
    return np.array([sum(e[i] * ex[k - i] for i in range(min(k, len(e) - 1) + 1)) for k in range(5)])


def joint_constraints(e, degs):
    """Aeq z = beq for z = [n1 (d1+1), nn (dn+1), nm (dm+1), nd (dd+1)] (constant first)."""
    d1, dn, dm, dd = degs
    sizes = [d1 + 1, dn + 1, dm + 1, dd + 1]
    off = np.cumsum([0] + sizes)
    nz = off[-1]
    rows, rhs = [], []
    Ep = [conv(e, psi_taylor(m, 8), 8) for m in range(4)]

    def coef(block, k):
        v = np.zeros(nz)
        if k < sizes[block]:
            v[off[block] + k] = 1.0
        return v
    for k in range(4):                                      # m = 0: n1 + nn + nm = E psi0
        rows.append(coef(0, k) + coef(1, k) + coef(2, k)); rhs.append(Ep[0][k])
    for k in range(3):                                      # m = 1: -nn - 2 nm + nd = -E psi1
        rows.append(-coef(1, k) - 2 * coef(2, k) + coef(3, k)); rhs.append(-Ep[1][k])
    for k in range(2):                                      # m = 2: (nn + 4 nm)/2 = E psi2
        rows.append(0.5 * coef(1, k) + 2.0 * coef(2, k)); rhs.append(Ep[2][k])
    rows.append(-coef(1, 0) / 6.0 - 8.0 * coef(2, 0) / 6.0); rhs.append(-Ep[3][0])   # m = 3
    return np.array(rows), np.array(rhs), off, sizes


def vander(xs, d):
    return np.vander(xs, d + 1, increasing=True)


def fit_numerators(e, xs, degs=(4, 2, 2, 3), wd_neg=True):
    """LP: minimise t s.t. |n_k(x)/E(x) - W_k(x)| <= t (|W_k| + FLOOR) on xs, joint equalities, (W_d <= 0)."""
    ex = exact_table(xs)
    Ex = np.polyval(e[::-1], xs)
    Aeq, beq, off, sizes = joint_constraints(e, degs)
    nz = off[-1]
    A_ub, b_ub = [], []
    for b, name in enumerate(NAMES):
        V = np.zeros((len(xs), nz + 1))
        V[:, off[b]:off[b] + sizes[b]] = vander(xs, sizes[b] - 1) / Ex[:, None]
        s = np.abs(ex[name]) + FLOOR
        Vp = V.copy(); Vp[:, -1] = -s
        A_ub.append(Vp); b_ub.append(ex[name])              # n/E - W <= t s
        Vm = -V; Vm[:, -1] = -s
        A_ub.append(Vm); b_ub.append(-ex[name])             # -(n/E - W) <= t s
        if wd_neg and name == "Wd":
            Vw = V.copy(); Vw[:, -1] = 0.0
            A_ub.append(Vw); b_ub.append(np.zeros(len(xs)))
    A_ub = np.vstack(A_ub); b_ub = np.concatenate(b_ub)
    c = np.zeros(nz + 1); c[-1] = 1.0
    Aeq2 = np.hstack([Aeq, np.zeros((Aeq.shape[0], 1))])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=Aeq2, b_eq=beq, bounds=[(None, None)] * nz + [(0, None)],
                  method="highs")
    if res.status != 0:
        return None
    z = res.x[:nz]
    nums = {name: z[off[b]:off[b] + sizes[b]] for b, name in enumerate(NAMES)}
    return {"t": float(res.x[-1]), "nums": nums}


def evaluate(e, nums, xs):
    ex = exact_table(xs)
    Ex = np.polyval(e[::-1], xs)
    P = T4_Eexp(e)
    out = {"P_abs": float(np.max(np.abs(np.polyval(P[::-1], xs) / Ex - np.exp(xs))))}
    for name in NAMES:
        W = np.polyval(nums[name][::-1], xs) / Ex
        out[name + "_rel"] = float(np.max(np.abs(W - ex[name]) / (np.abs(ex[name]) + FLOOR)))
    out["S"] = max(out.values())
    out["Wd_max_on_grid"] = float(np.max(np.polyval(nums["Wd"][::-1], xs) / Ex))
    out["min_E_on_grid"] = float(np.min(Ex))
    return out


def E_from_poles(params, layout):
    """layout 'cc r' : params = (a1, b1, a2, b2, r) -> poles a1 +- i b1, a2 +- i b2, r; a_j = exp(.) > 0 (right half
    plane), 'c rrr': (a1, b1, r1, r2, r3).  Returns real coefficients (const first) of prod (1 - x/p)."""
    p = []
    if layout == "cc r":
        a1, b1, a2, b2, r = params
        p = [complex(math.exp(a1), b1), complex(math.exp(a1), -b1), complex(math.exp(a2), b2),
             complex(math.exp(a2), -b2), math.exp(r)]
    elif layout == "c rrr":
        a1, b1, r1, r2, r3 = params
        p = [complex(math.exp(a1), b1), complex(math.exp(a1), -b1), math.exp(r1), math.exp(r2), math.exp(r3)]
    poly = np.array([1.0 + 0j])
    for q in p:
        poly = np.convolve(poly, np.array([1.0, -1.0 / q]))
    return np.real(poly), p


def objective(e, xs, degs=(4, 2, 2, 3)):
    Ex = np.polyval(e[::-1], xs)
    if np.min(Ex) <= 0:
        return 1e9, None
    fit = fit_numerators(e, xs, degs)
    if fit is None:
        return 1e9, None
    P = T4_Eexp(e)
    pa = float(np.max(np.abs(np.polyval(P[::-1], xs) / Ex - np.exp(xs))))
    return max(pa, fit["t"]), {"P_abs": pa, "t": fit["t"], "nums": fit["nums"]}


def running_report(xs):
    e = np.array(W8.ECO)
    nums = {"Wnp1": np.array(W8.WNP1), "Wn": np.array(W8.WN), "Wnm1": np.array(W8.WNM1), "Wd": np.array(W8.WD)}
    return evaluate(e, nums, xs)


if __name__ == "__main__":
    xs = grid()
    print("running set:", running_report(xs))
