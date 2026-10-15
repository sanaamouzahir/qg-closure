"""X4 (k) revised: HEM3 (k = 3, order 5) with a STABLE degree-4 denominator from the unrestricted search (Opus lead).
The k = 3 stiff-decay family at deg E = 4 is a 1-parameter affine set E(tau) (exact, sympy). We scan tau, keep E with
all poles Re > 0 and |P/E| <= 1 on both axes (exact certificate on the imaginary axis), pick the best transient fit,
solve the HEM3 numerators exactly, and check: x = 0 weights (Enright k = 3), A-stability in z_N for real z_L (cubic
characteristic polynomial, imaginary-axis scan), and sum-stability by direct sampling of Re(z_L + z_N) <= 0.
Run: python -I -B x4_k3deg4.py"""
import json
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_exact as X  # noqa: E402
import x4_fg_part2 as G  # noqa: E402
import x4_jprime as JP  # noqa: E402

OUT = os.path.join(X.NUM, "out")
COEF = os.path.join(X.NUM, "coef")


def main():
    blocks, degs, kmax, kord = JP.patterns(3, 4, "A")
    A, b, sizes, off = G.build_generic(None, blocks, degs, kmax, k_order_row=kord, E_unknown_deg=4, rows_deg=7)
    M = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in r] for r in A])
    bb = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in b])
    sol, params = M.gauss_jordan_solve(bb)
    (t,) = list(params)
    Eexpr = [sp.Integer(1)] + [sp.expand(sol[i]) for i in range(4)]
    rep = {"E_family_k3_deg4": [str(e) for e in Eexpr]}
    fE = sp.lambdify(t, Eexpr, "numpy")
    best = None
    scan = []
    for tv in np.linspace(-0.5, 0.5, 20001):
        Ec = [float(v) for v in fE(tv)]
        Pc = [sum(Ec[i] / math.factorial(k - i) for i in range(k + 1)) for k in range(4)]
        m = JP.stab_metrics(Ec, Pc)
        okk = JP.penalty(m) <= 0
        scan.append((tv, okk))
        if okk and (best is None or m["sup"] < best[1]["sup"]):
            best = (tv, m)
    adm = [s for s, o in scan if o]
    rep["admissible_tau"] = [min(adm), max(adm)] if adm else None
    rep["n_admissible_grid"] = len(adm)
    if best is None:
        rep["verdict"] = "no stable E on the tau grid"
        json.dump(rep, open(os.path.join(OUT, "x4_k3deg4.json"), "w"), indent=1)
        print(rep)
        return
    tau = sp.Rational(Fr(best[0]).limit_denominator(10 ** 12).numerator, Fr(best[0]).limit_denominator(10 ** 12).denominator)
    Efr = [Fr(int(sp.fraction(e.subs(t, tau))[0]), int(sp.fraction(e.subs(t, tau))[1])) for e in Eexpr]
    rep["tau"] = str(tau)
    rep["E"] = [float(v) for v in Efr]
    A2, b2, sizes2, _ = G.build_generic(Efr, blocks, degs, kmax, k_order_row=kord, rows_deg=7)
    rA, rAb, s2, null = X.rref_solve(A2, b2)
    rep["given_E_rank"] = [rA, rAb, null]
    nm6 = ["P", "W1", "W0", "Wm1", "Wm2", "Wd"]
    S = X.split(s2, sizes2, nm6)
    rep["W_at_0"] = {k: str(S[k][0]) for k in nm6[1:]}
    Sf = {k: [float(v) for v in S[k]] for k in nm6}
    Ef = [float(v) for v in Efr]
    rep["poles"] = [[float(p.real), float(p.imag)] for p in np.roots(Ef[::-1])]
    m = JP.stab_metrics(Ef, Sf["P"])
    rep["metrics"] = m
    # exact imaginary-axis certificate
    y, Y = sp.symbols("y", real=True), sp.symbols("Y", positive=True)
    Ey = sum(sp.Rational(v.numerator, v.denominator) * (sp.I * y) ** k for k, v in enumerate(Efr))
    Py = sum(sp.Rational(v.numerator, v.denominator) * (sp.I * y) ** k for k, v in enumerate(S["P"]))
    D = sp.expand(sp.expand(Ey * sp.conjugate(Ey)) - sp.expand(Py * sp.conjugate(Py)))
    cY = sp.Poly(D.subs(y, sp.sqrt(Y)), Y).all_coeffs()[::-1]
    m0 = next(i for i, c in enumerate(cY) if c != 0)
    Q = sp.Poly(sum(c * Y ** (i - m0) for i, c in enumerate(cY) if i >= m0), Y)
    rep["imag_certificate"] = {"m": m0, "Q_pos_roots": len([r for r in sp.real_roots(Q) if r > 0]),
                               "Q0": float(Q.eval(0))}

    def maxroot(zL, zN):
        C = {k: np.polyval(np.array(Sf[k][::-1]), zL) for k in nm6}
        Ev = np.polyval(np.array(Ef[::-1]), zL)
        c3 = Ev - zN * C["W1"] - zN * (zL + zN) * C["Wd"]
        return np.abs(np.roots([c3, -(C["P"] + zN * C["W0"]), -zN * C["Wm1"], -zN * C["Wm2"]])).max()
    ys = np.concatenate([np.logspace(-4, 5, 600)])
    zn_ast = {}
    for zL in (0.0, -0.1, -1.0, -10.0, -100.0, -1e3):
        zn_ast[str(zL)] = float(max(max(maxroot(zL, 1j * v), maxroot(zL, -1j * v)) for v in ys))
    rep["max_root_on_imag_zN_axis"] = zn_ast
    # sum-stability sampling: z = -zL + s e^{i phi}, Re <= 0 shift
    worst = 0.0
    for zL in (-0.1, -1.0, -5.0, -10.0, -100.0):
        for s_ in np.logspace(-3, 4, 120):
            for ph in np.linspace(90, 270, 61):
                z = -zL + s_ * np.exp(1j * np.deg2rad(ph))
                worst = max(worst, maxroot(zL, z))
    rep["sum_stability_sampled_max_root_real_zL"] = float(worst)
    X.write_coef_json(os.path.join(COEF, "rHEM3_deg4E_numerators_v1.json"), {
        "version": "x4n-v1", "name": "rHEM3 (k = 3) with a stable degree-4 E from the unrestricted search (not optimised)",
        "E_family": rep["E_family_k3_deg4"], "tau": rep["tau"], "E": Ef, "degree_pattern": dict(zip(nm6, degs)),
        **Sf, "exact_30_digits": {k: [X.fr_str(v) for v in S[k]] for k in nm6},
        "convention": "E u_{n+1} - h EW1 N_{n+1} - h^2 EWd Ndot_{n+1} = P u_n + h(EW0 N_n + EWm1 N_{n-1} + EWm2 N_{n-2})",
        "checks": {"metrics": m, "imag_certificate": rep["imag_certificate"]}}, os.path.abspath(__file__))
    json.dump(rep, open(os.path.join(OUT, "x4_k3deg4.json"), "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
