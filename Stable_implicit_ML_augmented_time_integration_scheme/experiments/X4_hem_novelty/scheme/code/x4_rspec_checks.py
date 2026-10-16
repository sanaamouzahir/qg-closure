"""X4R: consistency checks (L003) of the rHEM2(E3) deployment spec (inputs/RHEM2_DEPLOY_SPEC.md) against
(i) exact rational arithmetic, (ii) the numerics lane's coefficient file rHEM2_Edeg3_numerators_v2.json,
(iii) an independent companion-matrix amplification computed here (spec §9(b) values are compared, not copied: L008).

Run:  python -I x4_rspec_checks.py <out.json>     (pure numpy/mpmath/sympy; no jax; seconds)
"""
import json
import os
import sys
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
mp.mp.dps = 50

# spec §2 (exact) and §7
SPEC = {
    "E": [Fr(1), Fr(-11, 16), Fr(5, 24), Fr(-1, 32)],
    "P": [Fr(1), Fr(5, 16), Fr(1, 48)],
    "EW1": [Fr(29, 48), Fr(-5, 24), Fr(1, 32)],
    "EW0": [Fr(5, 12), Fr(1, 48)],
    "EWm": [Fr(-1, 48)],
    "EWd": [Fr(-1, 8), Fr(1, 32)],
    "EWom": [Fr(7, 48)],
}
SPEC1 = {"P": [Fr(1), Fr(5, 16), Fr(1, 48)], "W1": [Fr(1, 2), Fr(-5, 24), Fr(1, 32)], "W0": [Fr(1, 2), Fr(1, 48)],
         "Wd0": [Fr(1, 12)], "Wd1": [Fr(-1, 12), Fr(1, 32)]}
# spec §2 printed poles / residues / shifts / weights (9 digits)
SPEC_PF = {"rho1": 2.885665842, "A1": -3.762201808, "g1": 0.346540471, "c1": 1.303755193,
           "rho2": complex(1.890500411, 2.741405338), "A2": complex(1.881100904, -0.682863844),
           "g2": complex(0.170479758, -0.247211868), "c2": complex(-0.151877595, 0.581444933)}
SPEC_9B = [((0, -1), 0.610109), ((0, 50j), 0.057851), ((-10, -1), 0.039622), ((-10, 9.9), 0.918056),
           ((-10, 10.5), 1.543806), ((-1000, -20), 0.000115), ((-1000, 20j), 0.000116), ((-1000, 999), 0.322873),
           ((-1000, 1001), 3.097605)]


def pev(c, x):
    return sum(ci * x ** i for i, ci in enumerate(c))


def main(out):
    R = {"spec_file": "inputs/RHEM2_DEPLOY_SPEC.md"}
    x = sp.symbols("x")
    poly = {k: sum(sp.Rational(c.numerator, c.denominator) * x ** i for i, c in enumerate(v)) for k, v in SPEC.items()}
    E = poly["E"]
    # 1. large-|x| limits (leading term of W = EW/E as x -> inf)
    lim = {}
    for k in ("P", "EW1", "EW0", "EWm", "EWd", "EWom"):
        r = sp.simplify(poly[k] / E)
        lead = sp.limit(r * x ** (sp.degree(E, x) - sp.degree(poly[k], x)), x, sp.oo)
        lim[k] = f"{lead} * x^-{sp.degree(E, x) - sp.degree(poly[k], x)}"
    R["large_x_limits"] = lim
    R["spec_claims_large_x"] = {"W1": "-1/x", "Wd": "-1/x", "P/E": "-2/(3x)"}
    R["Wd_claim_check"] = {"spec": "-1/x", "computed": lim["EWd"],
                           "verdict": "MISMATCH: W_d ~ -1/x^2 (EW_d degree 1 over E degree 3)" if lim["EWd"].endswith("x^-2") else "ok"}
    # 2. partial fractions at 50 digits
    roots = sp.Poly(E, x).nroots(n=40)
    rr = sorted(roots, key=lambda z: (bool(abs(float(sp.im(z))) > 1e-30), -float(sp.im(z))))
    rho1 = mp.mpf(str(sp.re(rr[0])))
    rho2 = mp.mpc(str(sp.re(rr[1])), str(sp.im(rr[1])))
    if mp.im(rho2) < 0:
        rho2 = mp.conj(rho2)
    Ep = sp.lambdify(x, sp.diff(E, x), "mpmath")
    Ef = sp.lambdify(x, E, "mpmath")
    A1, A2 = 1 / Ep(rho1), 1 / Ep(rho2)
    g1, g2 = 1 / rho1, 1 / rho2
    c1, c2 = -A1 / rho1, -A2 / rho2
    comp = {"rho1": rho1, "A1": A1, "g1": g1, "c1": c1, "rho2": rho2, "A2": A2, "g2": g2, "c2": c2}
    devs = {k: float(abs(complex(comp[k]) - complex(SPEC_PF[k]))) for k in comp}
    R["partial_fractions"] = {k: str(mp.nstr(v, 15)) for k, v in comp.items()}
    R["pf_vs_spec_printed_absdev"] = devs
    R["pf_vs_spec_max_absdev"] = max(devs.values())
    R["c1_plus_2Re_c2_minus_1"] = float(c1 + 2 * mp.re(c2) - 1)
    R["c1_plus_2Re_c2_spec_printed_minus_1"] = SPEC_PF["c1"] + 2 * SPEC_PF["c2"].real - 1
    # 1/E(-3)
    invE3 = 1 / Ef(-3)
    pf3 = A1 / (-3 - rho1) + 2 * mp.re(A2 / (-3 - rho2))
    R["invE_m3"] = {"exact": str(sp.Rational(1) / E.subs(x, -3)), "float": float(invE3), "pf": float(pf3),
                    "spec": 0.172972973, "dev_spec": float(abs(invE3 - mp.mpf("0.172972973")))}
    # 3. x = 0 reduction (Enright k=2) and its order (polynomial exactness)
    W0 = {k: str(sp.Rational(SPEC[k][0].numerator, SPEC[k][0].denominator)) for k in ("EW1", "EW0", "EWm", "EWd")}
    R["x0_weights"] = W0
    # u_{n+1} = u_n + h(b1 f_{n+1} + b0 f_n + bm f_{n-1}) + h^2 bd f'_{n+1};  test u = t^q, t_{n+1}=1, h=1
    b1, b0, bm, bd = Fr(29, 48), Fr(5, 12), Fr(-1, 48), Fr(-1, 8)
    exact = {}
    for q in range(0, 7):
        u = lambda t: Fr(t) ** q
        du = lambda t: q * Fr(t) ** (q - 1) if q >= 1 else Fr(0)
        d2u = lambda t: q * (q - 1) * Fr(t) ** (q - 2) if q >= 2 else Fr(0)
        res = u(1) - u(0) - (b1 * du(1) + b0 * du(0) + bm * du(-1)) - bd * d2u(1)
        exact[q] = str(res)
    R["enright2_defect_t^q"] = exact
    R["enright2_order"] = max(q for q in exact if all(Fr(exact[j]) == 0 for j in range(q + 1)))
    # 4. strict accuracy: P/E = e^x + O(x^5);  scheme exact on u'=x u (N=0): zeta = P/E must match e^x to order 4
    ser = sp.series(poly["P"] / E - sp.exp(x), x, 0, 7).removeO()
    R["P_over_E_minus_exp_series"] = str(sp.nsimplify(ser))
    # 5. coefficient file match
    cf = json.load(open(os.path.join(ROOT, "numerics", "coef", "rHEM2_Edeg3_numerators_v2.json"), encoding="utf-8"))
    mm = {}
    mm["E"] = cf["E_exact"] == [str(c) for c in SPEC["E"]]
    names = {"P": "P", "EW1": "W1", "EW0": "W0", "EWm": "Wm", "EWd": "Wd"}
    for k, j in names.items():
        mm[k] = cf["two_step_exact"][j] == [str(c) for c in SPEC[k]]
    mm["EWom"] = cf["EW_om_exact"] == [str(c) for c in SPEC["EWom"]]
    for k in SPEC1:
        mm["onestep_" + k] = cf["HEM_S_exact"][k] == [str(c) for c in SPEC1[k]]
    R["coef_file_match"] = mm
    R["coef_file_all_match"] = all(mm.values())
    # 6. amplification (independent companion matrix; Delta t = 1)
    #   zeta^2 [E - s EW1 - s(x+s) EWd] - zeta [P + s EW0] - s EWm = 0,  x = z_L, s = z_N
    #   (N(u)=s u, Ndot = J f - L f = (x+s)s u - x s u ... = s(x+s) u)
    def amp(zl, zn):
        a = pev(SPEC["E"], zl) - zn * pev(SPEC["EW1"], zl) - zn * (zl + zn) * pev(SPEC["EWd"], zl)
        b = -(pev(SPEC["P"], zl) + zn * pev(SPEC["EW0"], zl))
        c = -zn * pev(SPEC["EWm"], zl)
        coef = [complex(a), complex(b), complex(c)]
        return float(max(abs(np.roots(coef)))) if abs(coef[0]) > 0 else float("inf")
    tab = []
    for (zl, zn), want in SPEC_9B:
        got = amp(complex(zl), complex(zn))
        tab.append({"zL": str(zl), "zN": str(zn), "computed": got, "spec": want, "absdev": abs(got - want)})
    R["amp_9b"] = tab
    R["amp_9b_max_absdev"] = max(t["absdev"] for t in tab)
    # 7. "exactly on Re(zL+zN)<0": search for STABLE points with Re z_L <= 0 and Re(zL+zN) > 0
    cex = []
    for zl, zn in [(0, 1000), (0, 100), (-10, 1000), (-1000, 1e5), (0, 50 + 1j), (-1, 30j + 40)]:
        m = amp(complex(zl), complex(zn))
        cex.append({"zL": str(zl), "zN": str(zn), "Re_sum": float(np.real(zl + zn)), "max_zeta": m, "stable": m < 1})
    R["exactly_claim_counterexamples"] = cex
    R["exactly_claim_verdict"] = ("REFUTED: stable points exist with Re z_L<=0 and Re(z_L+z_N)>0 (overstability, as for "
                                  "every A-stable implicit method); Theorem D''' proves stability ON the closed half-plane "
                                  "(sufficiency) only") if any(c["stable"] for c in cex) else "no counterexample found"
    # 8. PF residue magnitudes per weight (pole-wise): W(x) = sum_k c_k EW(rho_k) / (1 - g_k x)
    res = {}
    for k in ("P", "EW1", "EW0", "EWm", "EWd", "EWom"):
        f = sp.lambdify(x, poly[k], "mpmath")
        res[k] = [float(abs(c1 * f(rho1))), float(abs(c2 * f(rho2)))]
    R["polewise_residues_abs"] = res
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=1, default=str)
    print(json.dumps({k: R[k] for k in ("large_x_limits", "Wd_claim_check", "pf_vs_spec_max_absdev",
                                         "c1_plus_2Re_c2_minus_1", "c1_plus_2Re_c2_spec_printed_minus_1", "invE_m3",
                                         "enright2_order", "P_over_E_minus_exp_series", "coef_file_all_match",
                                         "amp_9b_max_absdev", "exactly_claim_verdict")}, indent=1, default=str))
    for t in tab:
        print(t)
    for c in cex:
        print(c)


if __name__ == "__main__":
    main(sys.argv[1])
