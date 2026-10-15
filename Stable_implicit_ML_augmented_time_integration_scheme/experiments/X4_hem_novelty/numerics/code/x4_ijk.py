"""X4 numerics, Part III items (Opus lead, 2026-10-15). Originals c9/c10 are NOT on the laptop: independent reproduction.

(i) Theorem D (sum-stability). Characteristic polynomial (x = z_L, z = z_N):
        [E - z EW1 - z(x+z) EWd] zeta^2 - [P + z EW0] zeta - z EWm = 0,
    as a quadratic in z for zeta = e^{i theta}:  A2 z^2 + A1 z + A0 = 0,
        A2 = -EWd zeta^2,  A1 = -(EW1 + x EWd) zeta^2 - EW0 zeta - EWm,  A0 = E zeta^2 - P zeta.
    Boundary locus deficit  D(x) = min_theta Re z(theta) + Re x  (>= 0 needed: no locus point inside Re(x+z) < 0).
    7200 angles + local refinement; plus a DIRECT check: max|zeta| on a grid of the half-plane Re(x+z) <= 0, and the
    zeros of a(z) = E - z EW1 - z(x+z) EWd there. Real x down to -1e4; complex x at 0,30,60,80,85,86,86.24,86.5,87,88 deg.
    Point check |zeta| at x = -10, z = 10.1.
(j) Theorem E(iii): k = 3 (nodes -2..1 + derivative at 1), strict accuracy on t^0..t^4 for every x + order 5 at x = 0,
    stiff-decay pattern (P, W1, W0, Wm1, Wm2, Wd) = (d-1, d-1, d-3, d-3, d-3, d-2). EXACT ranks (Fractions):
    (a) jointly linear system with E free (E_0 = 1): rank A vs rank [A|b] -> exists SOME E of degree d?
    (b) given a generic E of degree d (random rationals, fixed seed, 3 draws): rank A vs rank [A|b].
    Same for k = 2 (d = 2..6) for Theorem E(ii).
(k) HEM3 numerators with a degree-7 E. c10's E is not available; illustrative choice E7 = E_locked * (1 - x/r)^2,
    r = the locked real pole (4.157...) (reuses an existing factor; poles all in the RHP). Report A-stability/fit.
Run: python -I -B x4_ijk.py     (RAM < 300 MB)
"""
import json
import math
import os
import random
import sys
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402
import x4_fg_part2 as G  # noqa: E402

OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef")
VERSION = "x4n-v1"
S = json.load(open(os.path.join(COEF, "rHEM2_locked_E_numerators_v1.json")))
NAMES = ("E", "P", "W1", "W0", "Wm", "Wd")


def pv(c, z):
    r = 0j * np.asarray(z)
    for v in reversed(c):
        r = r * z + v
    return r


def C_at(x):
    return {k: complex(pv(S[k], x)) for k in NAMES}


def locus_z(C, x, th):
    zeta = np.exp(1j * th)
    A2 = -C["Wd"] * zeta ** 2
    A1 = -(C["W1"] + x * C["Wd"]) * zeta ** 2 - C["W0"] * zeta - C["Wm"]
    A0 = C["E"] * zeta ** 2 - C["P"] * zeta
    d = np.sqrt(A1 * A1 - 4 * A2 * A0 + 0j)
    return (-A1 + d) / (2 * A2), (-A1 - d) / (2 * A2)


def deficit(x, n=7200):
    C = C_at(x)
    th = np.linspace(-np.pi, np.pi, n, endpoint=False)
    z1, z2 = locus_z(C, x, th)
    re = np.minimum(z1.real, z2.real)
    i = int(np.argmin(re))
    best = (float(re[i]), float(th[i]))
    for br in (0, 1):
        f = lambda t: locus_z(C, x, np.array([t]))[br][0].real  # noqa: E731
        r = minimize_scalar(f, bounds=(th[i] - 2 * np.pi / n, th[i] + 2 * np.pi / n), method="bounded",
                            options={"xatol": 1e-14})
        if r.fun < best[0]:
            best = (float(r.fun), float(r.x))
    D = best[0] + np.real(x)
    return {"x": [float(np.real(x)), float(np.imag(x))], "min_Re_z": best[0], "theta_at_min": best[1],
            "deficit": float(D), "rel_deficit": float(D / max(1.0, abs(x)))}


def rho(C, x, z):
    a = C["E"] - z * C["W1"] - z * (x + z) * C["Wd"]
    b = -(C["P"] + z * C["W0"])
    c = -z * C["Wm"]
    d = np.sqrt(b * b - 4 * a * c + 0j)
    sg = np.where(np.real(np.conj(b) * d) >= 0, 1.0, -1.0)
    q = -0.5 * (b + sg * d)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(q != 0, c / q, 0)
    return np.maximum(np.abs(q / a), np.abs(r2))


def direct(x, n=200):
    """max |zeta| over a grid of {Re z <= -Re x}: Re z = -Re x - s, s in [0, 1e6] log, Im z in +-[0, 1e6] log."""
    C = C_at(x)
    s = np.concatenate([[0.0], np.logspace(-4, 6, n)])
    im = np.concatenate([-np.logspace(-4, 6, n)[::-1], [0.0], np.logspace(-4, 6, n)])
    SR, SI = np.meshgrid(-np.real(x) - s, im)
    Z = SR + 1j * SI
    r = rho(C, x, Z)
    r_in = r[:, 1:]                                   # strictly inside (s > 0)
    za = np.roots([-C["Wd"], -(C["W1"] + x * C["Wd"]), C["E"]])
    return {"max_rho_closed": float(np.nanmax(r)), "max_rho_strict_interior": float(np.nanmax(r_in)),
            "a_zeros_Re_plus_Re_x": [float(np.real(v) + np.real(x)) for v in za]}


def joint_rank(blocks, degs, kmax, korder, d):
    A, b, _, _ = G.build_generic(None, blocks, degs, kmax, k_order_row=korder, E_unknown_deg=d)
    rA, rAb, _, null = X.rref_solve(A, b)
    return {"unknowns_incl_E": len(A[0]), "rows": len(A), "rank_A": rA, "rank_Ab": rAb, "consistent": rA == rAb,
            "solution_dim_incl_E": null if rA == rAb else None}


def given_rank(blocks, degs, kmax, korder, E):
    A, b, _, _ = G.build_generic(E, blocks, degs, kmax, k_order_row=korder)
    rA, rAb, _, null = X.rref_solve(A, b)
    return {"rank_A": rA, "rank_Ab": rAb, "consistent": rA == rAb, "family_dim": null if rA == rAb else None}


def main():
    rep = {"version": VERSION}
    # ---------------------------------------------------------------- (i)
    reals = [0.0, -1e-2, -0.1, -0.5, -1.0, -2.0, -5.0, -10.0, -30.0, -100.0, -300.0, -1e3, -3e3, -1e4]
    rep["i_real"] = [dict(deficit(x), **direct(x)) for x in reals]
    cx = []
    for ang in (0, 30, 60, 80, 85, 86, 86.24, 86.5, 87, 88):
        for r in (1.0, 3.0, 5.5, 10.0, 100.0):
            x = r * (-math.cos(math.radians(ang)) + 1j * math.sin(math.radians(ang)))
            d = deficit(x)
            d.update(direct(x, n=120))
            d["angle"] = ang
            d["r"] = r
            cx.append(d)
    rep["i_complex"] = cx
    C = C_at(-10.0)
    rep["i_point_x-10_z10.1"] = float(rho(C, -10.0, np.array([10.1 + 0j]))[0])
    rep["i_point_x-1_z-1"] = float(rho(C_at(-1.0), -1.0, np.array([-1.0 + 0j]))[0])

    # ---------------------------------------------------------------- (j)
    THREE = G.THREE
    TWO = G.TWO
    rng = random.Random(20261015)
    j3, j2 = {}, {}
    for d in (3, 4, 5, 6, 7, 8):
        degs = [d - 1, d - 1, d - 3, d - 3, d - 3, d - 2]
        rec = {"degs_(P,W1,W0,Wm1,Wm2,Wd)": degs, "joint_E_free": joint_rank(THREE, degs, 4, 5, d)}
        rec["given_generic_E"] = [given_rank(THREE, degs, 4, 5, [Fr(1)] + [Fr(rng.randint(-999, 999), 997) for _ in
                                                                          range(d)]) for _ in range(3)]
        j3["deg%d" % d] = rec
    for d in (2, 3, 4, 5, 6):
        degs = [d - 1, d - 1, d - 2, d - 3, d - 2]
        rec = {"degs_(P,W1,W0,Wm,Wd)": degs, "joint_E_free": joint_rank(TWO, degs, 3, 4, d)}
        rec["given_generic_E"] = [given_rank(TWO, degs, 3, 4, [Fr(1)] + [Fr(rng.randint(-999, 999), 997) for _ in
                                                                        range(d)]) for _ in range(3)]
        j2["deg%d" % d] = rec
    rep["j_k3"] = j3
    rep["j_k2"] = j2
    # Taylor characterisation: strict accuracy (k-step, order k+2) => P/E - e^x = O(x^{k+3}) with deg P = d-1:
    # conditions (E e^x)_m = 0 for m = d .. k+2 on the d free E coefficients
    char = {}
    for k in (2, 3):
        for d in range(2, 9):
            ncond = max(0, k + 3 - d)
            char["k%d_deg%d" % (k, d)] = {"taylor_conditions_on_E": ncond, "E_free_params": d,
                                          "predicted_E_dim": d - ncond if d >= ncond else "none"}
    rep["j_taylor_characterisation"] = char

    # ---------------------------------------------------------------- (k) HEM3 with a degree-7 E
    L = X.locked_set()
    Ef = X.to_fr(L["E"])
    rpole = Fr(L["poles"][2][0])
    E7 = X.pmul(X.pmul(Ef, [Fr(1), -1 / rpole]), [Fr(1), -1 / rpole])
    degs7 = [6, 6, 4, 4, 4, 5]
    A, b, sizes, _ = G.build_generic(E7, THREE, degs7, 4, k_order_row=5)
    rA, rAb, sol, null = X.rref_solve(A, b)
    k = {"E7": "E_locked * (1 - x/r)^2, r = %.15g" % float(rpole), "degs": degs7, "rank_A": rA, "rank_Ab": rAb,
         "family_dim": null if rA == rAb else None}
    if sol is not None:
        nm6 = ["P", "W1", "W0", "Wm1", "Wm2", "Wd"]
        S3 = X.split(sol, sizes, nm6)
        k["W_at_0"] = {n: str(S3[n][0]) for n in nm6[1:]}
        Pf = [float(v) for v in S3["P"]]
        E7f = [float(v) for v in E7]
        yy = np.concatenate([np.linspace(0, 40, 400001), np.logspace(1.6, 7, 20001)])
        Ri = np.abs(pv(Pf, 1j * yy) / pv(E7f, 1j * yy))
        k["max_|PE(iy)|"] = float(Ri.max())
        k["y_at_max"] = float(yy[int(Ri.argmax())])
        xg = -np.concatenate([np.linspace(0, 40, 40001), np.logspace(1.6, 8, 20001)])
        Rn = np.real(pv(Pf, xg) / pv(E7f, xg))
        k["sup_|PE-e^x|_neg"] = float(np.max(np.abs(Rn - np.exp(xg))))
        k["P_is_trunc6"] = [S3["P"][m] == sum(E7[i] * Fr(1, math.factorial(m - i)) for i in range(m + 1))
                            for m in range(7)]
        X.write_coef_json(os.path.join(COEF, "rHEM3_deg7E_numerators_v1.json"), {
            "version": VERSION,
            "name": "rHEM3 (k = 3, order 5) numerators, ILLUSTRATIVE degree-7 E = E_locked*(1-x/r)^2 (c10's E unavailable)",
            "degree_pattern": dict(zip(nm6, degs7)), "E": E7f, **{n: [float(v) for v in S3[n]] for n in nm6},
            "exact_30_digits": {n: [X.fr_str(v) for v in S3[n]] for n in nm6},
            "convention": "E u_{n+1} - h EW1 N_{n+1} - h^2 EWd Ndot_{n+1} = P u_n + h(EW0 N_n + EWm1 N_{n-1} + EWm2 N_{n-2})",
            "checks": {"max|P/E(iy)|": k["max_|PE(iy)|"], "sup|P/E-e^x|": k["sup_|PE-e^x|_neg"]}},
            os.path.abspath(__file__), {"pe_pfloor.json": X.sha256_file(X.PFLOOR)})
    rep["k_HEM3_deg7"] = k
    with open(os.path.join(OUT, "x4_ijk.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
