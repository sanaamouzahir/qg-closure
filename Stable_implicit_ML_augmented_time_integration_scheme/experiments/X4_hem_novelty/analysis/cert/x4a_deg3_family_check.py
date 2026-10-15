"""X4A independent check of Theorem D'' sufficiency (cubic family E_e, e = -1/48 - u, u >= 0):
recompute numerators exactly from strict accuracy (own solver), form H, K = H/(1-c), and verify that the univariate
polynomials of the D' certificate have non-negative coefficients in (t, u), t = -x >= 0, u >= 0.
Also report the critical e for the theta = 0 locus root.  Usage: python -I x4a_deg3_family_check.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
import x4a_sumstab_certificate as C
x = C.x
e, u, t, c = sp.symbols('e u t c')
s_ = sp.Symbol('s')
degs = dict(P=2, W1=2, W0=1, Wm=0, Wd=1)
unk = {q: [sp.Symbol(f'{q}{i}') for i in range(dg + 1)] for q, dg in degs.items()}
poly = {q: sum(a * x ** i for i, a in enumerate(v)) for q, v in unk.items()}
E1, E2 = sp.symbols('E1 E2'); E = 1 + E1 * x + E2 * x ** 2 + e * x ** 3
def resid(uu):
    N = sp.diff(uu, s_) - x * uu; Nd = sp.diff(uu, s_, 2) - x * sp.diff(uu, s_)
    return sp.expand(E * uu.subs(s_, 1) - poly['W1'] * N.subs(s_, 1) - poly['Wd'] * Nd.subs(s_, 1)
                     - poly['P'] * uu.subs(s_, 0) - poly['W0'] * N.subs(s_, 0) - poly['Wm'] * N.subs(s_, -1))
eqs = []
for j in range(4): eqs += sp.Poly(resid(s_ ** j), x).all_coeffs()
eqs.append(resid(s_ ** 4).subs(x, 0))
sol = sp.solve(eqs, sum(unk.values(), []) + [E1, E2], dict=True); assert len(sol) == 1
E = sp.expand(E.subs(sol[0])); num = {q: sp.expand(poly[q].subs(sol[0])) for q in poly}
print("E_e =", sp.expand(E))
W1, W0, Wm, Wd, P = (num[q] for q in ('W1', 'W0', 'Wm', 'Wd', 'P'))
M = -Wd; A = sp.expand(E + x * W1); D = sp.expand(x * Wm)
B1 = x * M + W1 + W0 * c + Wm * (2 * c ** 2 - 1)
H = sp.expand(B1 ** 2 * (A - D * (1 + 2 * c)) - (1 + c) * (A + D - 2 * D * c) * ((W0 + 2 * c * Wm) * B1 + M * (A + D - 2 * D * c)))
K, r = sp.div(sp.Poly(H, c), sp.Poly(1 - c, c))
assert r.is_zero, "H must vanish at c = 1"
K = K.as_expr(); kk = [sp.Poly(K, c).coeff_monomial(c ** i) for i in range(3)]
rho4 = sp.expand(E - W1 * (4 - x) - Wd * (12 - 4 * x) - Wm * (-4 - x))
print("identity K(1,x) - rho4 (A-D)^2/6 =", sp.simplify(sp.expand(K.subs(c, 1) - rho4 * (A - D) ** 2 / 6)))
polys = {'M': M, 'EW1 + xM': W1 + x * M, 'A': A, '-EWm': -Wm, 'A - D': A - D,
         'B1(-1)': B1.subs(c, -1), 'EW_omega = -rho4/x': sp.cancel(-rho4 / x), 'K(-1)': K.subs(c, -1), 'k0 - k2': kk[0] - kk[2]}
allok = True
for name, p in polys.items():
    q = sp.Poly(sp.expand(p.subs({x: -t, e: -sp.Rational(1, 48) - u})), t, u)
    neg = [(m, cf) for m, cf in q.terms() if cf < 0]
    allok &= not neg
    print(f"  {name:20s}: {'all coefficients >= 0 in (t,u)' if not neg else 'NEGATIVE: ' + str(neg)}   const = {q.coeff_monomial(1)}")
print("D'' sufficiency (e <= -1/48) certificate:", "HOLDS" if allok else "FAILS")
print("A - D in terms of e:", sp.factor(sp.expand((A - D).subs(x, -t))))
