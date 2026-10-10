"""E27 lane O1 laptop design toolkit (spec/O1_design_spec.md): step-defect design of the weight set.

Set = dict(E, P, Wnp1, Wn, Wnm1, Wd) coefficient lists (constant first), x = dt lambda.
Defects (divided by E):
  R_P = P/E - e^x;   R_0 = (n1 + nn + nm)/E - psi0,  R_1 = (-nn - 2 nm + nd)/E + psi1,  R_2 = (nn + 4 nm)/(2E) - psi2,
  R_3 = (-nn - 8 nm)/(6E) + psi3,   psi_m(x) = (1/m!) int_0^1 e^{x s} s^m ds;
  D_J (local defect on u = s^J, N = u' - L u, nodes s = -1, 0, 1 + slope at 1, J = 0..4):
  D_J = 1 - [R d_J0 + W1 (J - x) + Wn (d_J1 - x d_J0) + Wm (J (-1)^(J-1) - x (-1)^J) + Wd J (J - 1 - x)].
  Exact set: R_P = R_m = 0 and D_0..D_3 = 0 identically; D_4 = the Hermite remainder (common to every set).
psi_m: mpmath (dps 40) recursion psi_0 = (e^x - 1)/x, psi_m = e^x/(x m!) - psi_{m-1}/x (series for |x| < 1e-3),
cross-checked against e6_weights.exact_weights (the E6 decimal artefact) in selftest().
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
sys.path.append(os.path.join(EXP, "E8_implicit_slope_first_march", "code"))
OUT = os.path.join(E27, "results", "O1", "design")
os.makedirs(OUT, exist_ok=True)
NAMES = ("Wnp1", "Wn", "Wnm1", "Wd")
XMAX = 2000.0


def grid(X=XMAX, n1=1500, n2=2500):
    return -np.unique(np.concatenate([np.linspace(0, 10, n1 + 1)[1:], np.logspace(1, np.log10(X), n2)]))


_EX = {}


def exact(xs):
    """dict: ex = e^x, psi = (4, n) array, W = exact weights (Wnp1, Wn, Wnm1, Wd)."""
    key = (len(xs), float(xs[0]), float(xs[-1]), float(np.sum(xs)))
    if key in _EX:
        return _EX[key]
    import mpmath as mp
    mp.mp.dps = 40
    ps = np.zeros((4, len(xs)))
    ex = np.zeros(len(xs))
    for i, x in enumerate(xs):
        z = mp.mpf(float(x))
        ez = mp.e ** z
        ex[i] = float(ez)
        if abs(x) < 1e-3:
            for m in range(4):
                ps[m, i] = float(mp.nsum(lambda j: z ** j / (mp.factorial(j) * (m + j + 1) * mp.factorial(m)),
                                         [0, 40]))
        else:
            p = (ez - 1) / z
            ps[0, i] = float(p)
            for m in range(1, 4):
                p = ez / (z * mp.factorial(m)) - p / z
                ps[m, i] = float(p)
    # exact weights from the joint-moment identities (R_m = 0):
    #  psi0 = W1 + Wn + Wm ; psi1 = Wn + 2 Wm - Wd ; psi2 = (Wn + 4 Wm)/2 ; psi3 = (Wn + 8 Wm)/6
    Wm = (6 * ps[3] - 2 * ps[2]) / 4.0
    Wn = 2 * ps[2] - 4 * Wm
    Wd = Wn + 2 * Wm - ps[1]
    W1 = ps[0] - Wn - Wm
    out = {"ex": ex, "psi": ps, "W": {"Wnp1": W1, "Wn": Wn, "Wnm1": Wm, "Wd": Wd}}
    _EX[key] = out
    return out


def pv(c, x):
    return np.polyval(np.asarray(c, dtype=float)[::-1], x)


def weights(S, xs):
    E = pv(S["E"], xs)
    return {"R": pv(S["P"], xs) / E, **{k: pv(S[k], xs) / E for k in NAMES}}


def D_of(w, xs, J):
    d0 = 1.0 if J == 0 else 0.0
    d1 = 1.0 if J == 1 else 0.0
    t = (w["R"] * d0 + w["Wnp1"] * (J - xs) + w["Wn"] * (d1 - xs * d0)
         + w["Wnm1"] * ((J * (-1.0) ** (J - 1) if J > 0 else 0.0) - xs * (-1.0) ** J) + w["Wd"] * J * (J - 1 - xs))
    return 1.0 - t


def defects(S, xs):
    ex = exact(xs)
    w = weights(S, xs)
    ps = ex["psi"]
    R = [w["Wnp1"] + w["Wn"] + w["Wnm1"] - ps[0], -w["Wn"] - 2 * w["Wnm1"] + w["Wd"] + ps[1],
         0.5 * w["Wn"] + 2 * w["Wnm1"] - ps[2], (-w["Wn"] - 8 * w["Wnm1"]) / 6.0 + ps[3]]
    return {"RP": w["R"] - ex["ex"], "R": R, "D": [D_of(w, xs, J) for J in range(5)], "w": w}


def exact_set_defects(xs):
    ex = exact(xs)
    w = {"R": ex["ex"], **ex["W"]}
    return {"D": [D_of(w, xs, J) for J in range(5)]}


# ------------------------------------------------------------------------------------------------ constraints
def psi_taylor(m, n):
    return np.array([1.0 / (math.factorial(j) * (m + j + 1) * math.factorial(m)) for j in range(n)])


def conv(a, b, n):
    out = np.zeros(n)
    for i, ai in enumerate(a[:n]):
        out[i:n] += ai * np.asarray(b[:n - i])
    return out


def T4_Eexp(e, deg=4):
    ex = [1.0 / math.factorial(j) for j in range(12)]
    return np.array([sum(e[i] * ex[k - i] for i in range(min(k, len(e) - 1) + 1)) for k in range(deg + 1)])


def joint_rows(e, degs, extra=(0, 0, 0, 0)):
    """Aeq z = beq: the joint moment conditions R_m = O(x^(4-m+extra_m)) (z = [n1, nn, nm, nd] coefficients)."""
    sizes = [d + 1 for d in degs]
    off = np.cumsum([0] + sizes)
    nz = off[-1]
    Ep = [conv(e, psi_taylor(m, 12), 12) for m in range(4)]

    def coef(b, k):
        v = np.zeros(nz)
        if k < sizes[b]:
            v[off[b] + k] = 1.0
        return v
    rows, rhs = [], []
    for k in range(4 + extra[0]):
        rows.append(coef(0, k) + coef(1, k) + coef(2, k)); rhs.append(Ep[0][k])
    for k in range(3 + extra[1]):
        rows.append(-coef(1, k) - 2 * coef(2, k) + coef(3, k)); rhs.append(-Ep[1][k])
    for k in range(2 + extra[2]):
        rows.append(0.5 * coef(1, k) + 2.0 * coef(2, k)); rhs.append(Ep[2][k])
    for k in range(1 + extra[3]):
        rows.append(-coef(1, k) / 6.0 - 8.0 * coef(2, k) / 6.0); rhs.append(-Ep[3][k])
    return np.array(rows), np.array(rhs), off, sizes


def E_from_poles(poles):
    poly = np.array([1.0 + 0j])
    for q in poles:
        poly = np.convolve(poly, np.array([1.0, -1.0 / q]))
    assert np.max(np.abs(np.imag(poly))) < 1e-12
    return np.real(poly)


# ------------------------------------------------------------------------------------------------ the LP
def design_numerators(e, xs, obj="Ra", degs=(4, 4, 4, 3), xc=1.0, q=None, extra=(0, 0, 0, 0), wd_neg=True,
                      Jset=(0, 1, 2, 3), Rw=None):
    """Minimise t subject to |defect_i(x)| <= t * s_i(x) on xs, joint equalities, (W_d <= 0).
    obj 'Ra': defects R_0..R_3 (absolute), s = w_m(x) = (|x|/(|x|+xc))^q_m (q = None -> 1);
    obj 'D' : defects D_J (J in Jset), s = (|x|/(|x|+xc))^q_J;  R_P is fixed by E (reported, not optimised here)."""
    ex = exact(xs)
    Ex = pv(e, xs)
    P = T4_Eexp(e)
    Rx = pv(P, xs) / Ex
    Aeq, beq, off, sizes = joint_rows(e, degs, extra)
    nz = off[-1]
    V = {}
    for b, name in enumerate(NAMES):
        M = np.zeros((len(xs), nz))
        M[:, off[b]:off[b] + sizes[b]] = np.vander(xs, sizes[b], increasing=True) / Ex[:, None]
        V[name] = M
    ps = ex["psi"]
    lin = []                                        # (A_i (n x nz), c_i (n), s_i (n)) : defect = A z + c
    ax = np.abs(xs)
    if obj == "Ra":
        qq = q if q is not None else (0, 0, 0, 0)
        defs = [(V["Wnp1"] + V["Wn"] + V["Wnm1"], -ps[0]), (-V["Wn"] - 2 * V["Wnm1"] + V["Wd"], ps[1]),
                (0.5 * V["Wn"] + 2 * V["Wnm1"], -ps[2]), ((-V["Wn"] - 8 * V["Wnm1"]) / 6.0, ps[3])]
        for m, (Am, cm) in enumerate(defs):
            s = (ax / (ax + xc)) ** qq[m] if qq[m] else np.ones_like(xs)
            if Rw is not None:
                s = s * Rw[m]
            lin.append((Am, cm, s))
    else:
        qq = q if q is not None else (0, 0, 0, 0, 0)
        for J in Jset:
            d0 = 1.0 if J == 0 else 0.0
            d1 = 1.0 if J == 1 else 0.0
            cm_ = (J * (-1.0) ** (J - 1) if J > 0 else 0.0)
            Am = -(V["Wnp1"] * (J - xs)[:, None] + V["Wn"] * (d1 - xs * d0)[:, None]
                   + V["Wnm1"] * (cm_ - xs * (-1.0) ** J)[:, None] + V["Wd"] * (J * (J - 1 - xs))[:, None])
            c = 1.0 - Rx * d0
            s = (ax / (ax + xc)) ** qq[J] if qq[J] else np.ones_like(xs)
            lin.append((Am, c, s))
    A_ub, b_ub = [], []
    for Am, c, s in lin:
        A_ub.append(np.hstack([Am, -s[:, None]])); b_ub.append(-c)
        A_ub.append(np.hstack([-Am, -s[:, None]])); b_ub.append(c)
    if wd_neg:
        A_ub.append(np.hstack([V["Wd"], np.zeros((len(xs), 1))])); b_ub.append(np.zeros(len(xs)))
    A_ub = np.vstack(A_ub)
    b_ub = np.concatenate(b_ub)
    # row scaling for conditioning
    sc = np.maximum(np.abs(A_ub).max(axis=1), 1e-300)
    A_ub = A_ub / sc[:, None]
    b_ub = b_ub / sc
    cvec = np.zeros(nz + 1); cvec[-1] = 1.0
    res = linprog(cvec, A_ub=A_ub, b_ub=b_ub, A_eq=np.hstack([Aeq, np.zeros((Aeq.shape[0], 1))]), b_eq=beq,
                  bounds=[(None, None)] * nz + [(0, None)], method="highs")
    if res.status != 0:
        return None
    z = res.x[:nz]
    S = {"E": list(e), "P": list(P)}
    for b, name in enumerate(NAMES):
        S[name] = list(z[off[b]:off[b] + sizes[b]])
    return {"t": float(res.x[-1]), "set": S}


# ------------------------------------------------------------------------------------------------ checks
def rho_map(S, zLs=None):
    if zLs is None:
        zLs = -np.array([0, 0.5] + list(range(1, 101)) + [150, 300, 600, 1000, 2000], dtype=float)
    th = np.deg2rad(np.arange(90, 181, 1.0))
    r = np.linspace(0, 100, 401)
    zN = (r[:, None] * np.exp(1j * th[None, :])).ravel()
    worst, where = 0.0, None
    for zL in zLs:
        D = pv(S["E"], zL) - pv(S["Wnp1"], zL) * zN - pv(S["Wd"], zL) * zN * (zL + zN)
        a = (pv(S["P"], zL) + pv(S["Wn"], zL) * zN) / D
        b = pv(S["Wnm1"], zL) * zN / D
        disc = np.sqrt(a * a + 4 * b)
        rho = np.maximum(abs(0.5 * (a + disc)), abs(0.5 * (a - disc)))
        i = int(np.argmax(rho))
        if rho[i] > worst:
            worst, where = float(rho[i]), [float(zL), float(zN[i].real), float(zN[i].imag)]
    return worst, where


def profile(S, xs_report=(-0.5, -1, -2, -5, -10, -20, -50, -150, -600, -2000)):
    xs = np.array(xs_report, dtype=float)
    d = defects(S, xs)
    return {"x": list(xs_report), "RP": [float(v) for v in d["RP"]],
            "R": [[float(v) for v in r] for r in d["R"]], "D": [[float(v) for v in r] for r in d["D"][:4]]}


def sup_summary(S, xs=None, xr=(0, 2000)):
    if xs is None:
        xs = grid(n1=3000, n2=5000)
    d = defects(S, xs)
    sel = (np.abs(xs) >= xr[0]) & (np.abs(xs) <= xr[1])
    out = {"RP": float(np.max(np.abs(d["RP"][sel])))}
    for m in range(4):
        out["R%d" % m] = float(np.max(np.abs(d["R"][m][sel])))
    for J in range(4):
        out["D%d" % J] = float(np.max(np.abs(d["D"][J][sel])))
    out["Wd_max"] = float(np.max(d["w"]["Wd"]))
    out["E_min"] = float(np.min(pv(S["E"], xs)))
    return out


def running_set():
    import e8_weights as W8
    return {"E": list(W8.ECO), "P": list(W8.PCO), "Wnp1": list(W8.WNP1), "Wn": list(W8.WN), "Wnm1": list(W8.WNM1),
            "Wd": list(W8.WD)}


def selftest():
    import e6_weights as W6
    xs = np.array([-0.0005, -0.3, -3.0, -40.0, -900.0])
    ex = exact(xs)
    worst = 0.0
    for i, x in enumerate(xs):
        r = W6.exact_weights(float(x))
        for k in NAMES:
            worst = max(worst, abs(ex["W"][k][i] - r[k]) / max(abs(r[k]), 1e-300))
    xs2 = grid(n1=200, n2=300)
    De = exact_set_defects(xs2)["D"]
    dmax = [float(np.max(np.abs(De[J]))) for J in range(5)]
    print("selftest: exact weights vs e6_weights decimal artefact max rel %.2e; exact-set D_0..D_3 sup %s; D_4 sup %.3e"
          % (worst, ["%.1e" % v for v in dmax[:4]], dmax[4]))
    assert worst < 1e-10 and max(dmax[:4]) < 1e-9
    run = running_set()
    xs3 = np.array([-1e-3, -1e-2])
    d = defects(run, xs3)
    print("running set at x = -1e-3, -1e-2: |RP| %s, |R_m| %s, |D_J| %s" % (
        np.abs(d["RP"]), [np.abs(r) for r in d["R"]], [np.abs(r) for r in d["D"][:4]]))
    return True


# ------------------------------------------------------------------------------------------------ polynomial-exact family
def poly_exact_set(e, degs=(4, 4, 4, 4, 3)):
    """Given E (real coefficients, E(0) = 1): the unique (P, EW_{n+1}, EW_n, EW_{n-1}, EW_d) with degrees `degs` such that
    E D_J == 0 as POLYNOMIALS in x for J = 0..3 (the step is exact on every cubic-in-time solution, for every x: the
    property the exact phi-weights have) and the x -> 0 values 29/48, 5/12, -1/48, -1/8 (D_4(0) = 0, order 4).
    Linear system (36 x 24, rank 24, consistent); returns (set, residual)."""
    dp, d1, dn, dm, dd = degs
    sizes = [dp + 1, d1 + 1, dn + 1, dm + 1, dd + 1]
    off = np.cumsum([0] + sizes)
    nz = off[-1]
    rows, rhs = [], []
    for J in range(4):
        d0 = 1.0 if J == 0 else 0.0
        d1_ = 1.0 if J == 1 else 0.0
        cm = (J * (-1.0) ** (J - 1) if J > 0 else 0.0)
        polys = {0: [d0], 1: [J, -1.0], 2: [d1_, -d0], 3: [cm, -(-1.0) ** J], 4: [J * (J - 1), -J]}
        for k in range(8):
            r = np.zeros(nz)
            for b in range(5):
                for i in range(sizes[b]):
                    for j, fj in enumerate(polys[b]):
                        if i + j == k:
                            r[off[b] + i] += fj
            rows.append(r)
            rhs.append(e[k] if k < len(e) else 0.0)
    for b, v in ((1, 29 / 48), (2, 5 / 12), (3, -1 / 48), (4, -1 / 8)):
        r = np.zeros(nz)
        r[off[b]] = 1.0
        rows.append(r)
        rhs.append(v)
    A = np.array(rows)
    bb = np.array(rhs)
    z = np.linalg.lstsq(A, bb, rcond=None)[0]
    for _ in range(2):                                  # iterative refinement
        z = z + np.linalg.lstsq(A, bb - A @ z, rcond=None)[0]
    S = {"E": [float(x) for x in e]}
    for b, nm in enumerate(("P", "Wnp1", "Wn", "Wnm1", "Wd")):
        S[nm] = [float(x) for x in z[off[b]:off[b] + sizes[b]]]
    return S, float(np.linalg.norm(A @ z - bb)), int(np.linalg.matrix_rank(A))


if __name__ == "__main__":
    selftest()
