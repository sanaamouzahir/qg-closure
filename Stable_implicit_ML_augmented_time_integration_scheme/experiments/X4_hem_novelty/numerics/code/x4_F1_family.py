"""X4 F1 addendum: the deg E = 3 and 4 strict-accuracy + order-4 solutions that the joint linear system admits.
Exact (sympy Rationals): general solution = particular + nullspace; report the E-part, its roots, P/E Taylor order,
and max|P/E(iy)| (A-stability in L) along the family. Run: python -I x4_F1_family.py"""
import json, os, sys
import numpy as np
import sympy as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x4_fg_part2 as G
import x4_exact as X
out = {}
for d in (3, 4, 5):
    degs = [d - 1, d - 1, d - 2, d - 3, d - 2]
    A, b, sizes, off = G.build_generic(None, G.TWO, degs, 3, k_order_row=4, E_unknown_deg=d)
    M = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in r] for r in A])
    bb = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in b])
    sol, params = M.gauss_jordan_solve(bb)
    Epart = [sp.Integer(1)] + [sp.simplify(sol[i]) for i in range(d)]
    Ppart = [sp.simplify(sol[off[0] + i]) for i in range(sizes[0])]
    taus = list(params)
    rec = {"free_params": len(taus), "E_coeffs": [str(e) for e in Epart], "P_coeffs": [str(p) for p in Ppart]}
    # sample the family: E roots and max |P/E(iy)|
    rng = np.random.default_rng(0)
    samples = []
    vals_list = [[0] * len(taus)] + [list(rng.normal(0, s, len(taus))) for s in (0.1, 1, 10) for _ in range(3)]
    for vals in vals_list:
        sub = dict(zip(taus, [sp.Rational(v).limit_denominator(10**6) for v in vals]))
        Ec = [float(sp.N(e.subs(sub))) for e in Epart]
        Pc = [float(sp.N(p.subs(sub))) for p in Ppart]
        roots = np.roots(Ec[::-1])
        y = np.concatenate([np.linspace(0, 50, 50001), np.logspace(1.7, 6, 5000)])
        R = np.abs(np.polyval(Pc[::-1], 1j * y) / np.polyval(Ec[::-1], 1j * y))
        xg = -np.concatenate([np.linspace(0, 50, 50001), np.logspace(1.7, 7, 5000)])
        Rn = np.polyval(Pc[::-1], xg) / np.polyval(Ec[::-1], xg)
        samples.append({"params": [float(v) for v in vals], "E": Ec, "E_roots": [str(np.round(r, 5)) for r in roots],
                        "min_Re_root": float(np.min(roots.real)), "max|P/E(iy)|": float(R.max()),
                        "sup|P/E-e^x|_neg": float(np.nanmax(np.abs(Rn - np.exp(xg))))})
    rec["samples"] = samples
    # is P/E - e^x = O(x^5)?  Taylor of P - E e^x up to x^5 at params = 0
    x = sp.symbols('x')
    sub0 = dict(zip(taus, [0] * len(taus)))
    Ex = sum(e.subs(sub0) * x**i for i, e in enumerate(Epart)); Px = sum(p.subs(sub0) * x**i for i, p in enumerate(Ppart))
    rec["P_minus_Eexp_series_at_params0"] = str(sp.series(Px - Ex * sp.exp(x), x, 0, 7).removeO())
    out["deg%d" % d] = rec
json.dump(out, open(os.path.join(X.NUM, "out", "x4_F1_family.json"), "w"), indent=1)
for k, v in out.items():
    print(k, "free params", v["free_params"], "E:", v["E_coeffs"])
    for s in v["samples"][:10]:
        print("   minRe root %.4f  max|PE(iy)| %.4g  sup %.3g  roots %s" % (s["min_Re_root"], s["max|P/E(iy)|"], s["sup|P/E-e^x|_neg"], s["E_roots"]))
