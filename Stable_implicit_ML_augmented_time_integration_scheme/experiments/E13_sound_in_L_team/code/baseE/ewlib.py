"""E9 Part E-b library: the weight family as a linear space.

Step (scalar model, chord converged; E7b report section 0 / 7.1):
  [E - n1 zN - nd zN (zL + zN)] xi^2 = [P + nn zN] xi + nm zN,   W_X = n_X / E,  R = P / E
Joint order conditions (E7b report 7.1, P and E fixed):
  m=0: [n1 + nn + nm - E psi0]_k = 0, k = 0..3
  m=1: [-nn - 2 nm + nd + E psi1]_k = 0, k = 0..2
  m=2: [(nn + 4 nm)/2 - E psi2]_k = 0, k = 0..1
  m=3: [(-nn - 8 nm)/6 + E psi3]_0 = 0
  u_n: P - E e^x = O(x^5)  (P = degree-4 Taylor polynomial of E e^x)
E = (1 - gamma x)^5.  Numerators of degree <= deg (deg <= 5 keeps every W bounded on x <= 0).
Production option-B numerators are the base point (imported from e8_weights via bc_common, not retyped)."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "base"))  # E13 copy
import bc_common as B  # noqa: E402

NAMES = ("n1", "nn", "nm", "nd")
KMAX = 12


def psi_coeffs(m, K=KMAX):
    return np.array([1.0 / (math.factorial(j) * math.factorial(m) * (m + j + 1)) for j in range(K)])


def Ecoef(g, K=KMAX):
    c = np.zeros(K)
    for k in range(6):
        c[k] = math.comb(5, k) * (-g) ** k
    return c


def Pcoef(g):
    E = Ecoef(g)
    ex = np.array([1.0 / math.factorial(j) for j in range(KMAX)])
    return np.convolve(E, ex)[:5]


def EpsiCoef(g, m):
    return np.convolve(Ecoef(g), psi_coeffs(m))[:KMAX]


def conditions(g, deg):
    """A c = b, c = concat(n1, nn, nm, nd) each of length deg + 1."""
    L = deg + 1
    rows, rhs = [], []

    def row(coefs):     # coefs: dict name -> (scale, k)
        r = np.zeros(4 * L)
        for nm_, (s, k) in coefs:
            if k < L:
                r[NAMES.index(nm_) * L + k] += s
        return r
    Ep = [EpsiCoef(g, m) for m in range(4)]
    for k in range(4):
        rows.append(row([("n1", (1, k)), ("nn", (1, k)), ("nm", (1, k))])); rhs.append(Ep[0][k])
    for k in range(3):
        rows.append(row([("nn", (-1, k)), ("nm", (-2, k)), ("nd", (1, k))])); rhs.append(-Ep[1][k])
    for k in range(2):
        rows.append(row([("nn", (0.5, k)), ("nm", (2.0, k))])); rhs.append(Ep[2][k])
    rows.append(row([("nn", (-1 / 6, 0)), ("nm", (-8 / 6, 0))])); rhs.append(-Ep[3][0])
    return np.array(rows), np.array(rhs)


def optionB(deg):
    L = deg + 1
    c = np.zeros(4 * L)
    for i, cs in enumerate((B.W.WNP1, B.W.WN, B.W.WNM1, B.W.WD)):
        c[i * L:i * L + len(cs)] = cs
    return c


def residual_orders(c, g, deg):
    """First non-vanishing order of each R_m and its coefficient."""
    L = deg + 1
    n = {k: np.pad(c[i * L:(i + 1) * L], (0, KMAX - L)) for i, k in enumerate(NAMES)}
    Ep = [EpsiCoef(g, m) for m in range(4)]
    R = [n["n1"] + n["nn"] + n["nm"] - Ep[0], -n["nn"] - 2 * n["nm"] + n["nd"] + Ep[1],
         (n["nn"] + 4 * n["nm"]) / 2 - Ep[2], (-n["nn"] - 8 * n["nm"]) / 6 + Ep[3]]
    out = []
    for r in R:
        k = next(i for i in range(KMAX) if abs(r[i]) > 1e-13)
        out.append((k, float(r[k])))
    return out


class Family:
    def __init__(self, deg=4, gamma=None):
        self.deg = deg
        self.L = deg + 1
        self.g0 = B.GAMMA_W if gamma is None else gamma

    def basis(self, g):
        A, b = conditions(g, self.deg)
        c0 = optionB(self.deg)
        # particular: closest to option B satisfying A c = b
        cp = c0 + np.linalg.lstsq(A, b - A @ c0, rcond=None)[0]
        _, s, Vt = np.linalg.svd(A)
        Nb = Vt[len(s):].T
        return cp, Nb

    def coeffs(self, t, g):
        cp, Nb = self.basis(g)
        return cp + Nb @ t

    def split(self, c):
        L = self.L
        return {k: c[i * L:(i + 1) * L] for i, k in enumerate(NAMES)}


def pv(cs, z):
    acc = np.zeros_like(np.asarray(z, dtype=complex)) + cs[-1]
    for cc in cs[-2::-1]:
        acc = acc * z + cc
    return acc


def weights(c, g, deg, z):
    L = deg + 1
    E = pv(Ecoef(g)[:6], z)
    w = {k: pv(c[i * L:(i + 1) * L], z) / E for i, k in enumerate(NAMES)}
    w["R"] = pv(Pcoef(g), z) / E
    return w


def rho(c, g, deg, zL, zN):
    w = weights(c, g, deg, zL)
    a = 1.0 - w["n1"] * zN - w["nd"] * zN * (zL + zN)
    b = w["R"] + w["nn"] * zN
    cc = w["nm"] * zN
    d = np.sqrt(b * b + 4 * a * cc)
    return np.maximum(np.abs((b + d) / (2 * a)), np.abs((b - d) / (2 * a))), a


def pole_and_sign(c, g, deg, xs=None):
    """W_d < 0 on x < 0 and the E7b growing-mode pole criterion (b > 0 and b^2 >= 4a, a = -W_d, b = W_{n+1} + W_d x)."""
    xs = -np.concatenate([np.linspace(1e-3, 100, 100000)]) if xs is None else xs
    w = weights(c, g, deg, xs)
    Wd = w["nd"].real
    Wp = w["n1"].real
    a = -Wd
    bq = Wp + Wd * xs
    pole = (bq > 0) & (bq * bq >= 4 * a)
    return {"Wd_neg_everywhere": bool(np.all(Wd < 0)), "max_Wd": float(Wd.max()),
            "pole_free": bool(not np.any(pole & (a > 0))) and bool(np.all(Wd < 0)),
            "first_pole_x": float(xs[np.argmax(pole)]) if pole.any() else None}
