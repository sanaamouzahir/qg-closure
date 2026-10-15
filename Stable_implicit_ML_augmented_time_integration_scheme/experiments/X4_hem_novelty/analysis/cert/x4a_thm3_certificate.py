"""X4A Theorem 3 certificate (exact rational arithmetic, sympy).
rHEM2 with the locked denominator E (documented decimals read as exact rationals):
 (1) solve the strict-accuracy (u = t^k, k=0..3, identically in x) + order-4-at-x=0 system EXACTLY for the
     numerators with degree pattern (P4, W1 4, W0 3, Wm 2, Wd 3); report uniqueness;
 (2) boundary locus: for zeta = e^{i theta}, the characteristic equation is a quadratic in zN; with w = -zN the
     monic quadratic w^2 + S w + Pp has S = A1 + i B1 (over omega_d = -Wd), Pp = A2 + i B2 (over omega_d);
     complex Hurwitz (Bilharz/Frank) for degree 2: both roots in Re w < 0  iff  A1 > 0 and
     Q := A1^2 A2 + A1 B1 B2 - omega_d B2^2 > 0  (after clearing omega_d^3 > 0);
 (3) certify A1 > 0 and Q > 0 on zL = -y, y >= 0, cos(theta) = 1 - 2v, v in [0,1]: substitute v = t/(1+t),
     clear (1+t)^deg_v, and show every coefficient in (y, t) is >= 0 with the needed pure monomials > 0;
     the edge v = 1 (theta = pi) is checked separately;
 (4) numeric cross-checks: random test of the Hurwitz criterion; boundary-locus roots for random (zL, theta).
Usage: python -I x4a_thm3_certificate.py [--documented]   (--documented: use the 6-digit documented numerators)"""
import sys
import numpy as np
import sympy as sp

x, y, v, t, s = sp.symbols('x y v t s')
c = sp.Symbol('c')
EDEC = ['1', '-0.70061', '0.232401', '-0.047439', '0.0063571', '-0.00047864']
DOC = {'P': ['1', '0.29939', '0.031793', '0.0013247', '1.7327e-5'],
       'W1': ['0.604167', '-0.210632', '0.045786', '-0.0063571', '0.00047864'],
       'W0': ['0.416667', '0.0078768', '0.0032220', '1.73e-5'],
       'Wm': ['-0.0208333', '0.0021468', '-0.00024365'],
       'Wd': ['-0.125', '0.029141', '-0.0049299', '0.00047864']}
E = sum(sp.Rational(q) * x ** i for i, q in enumerate(EDEC))


def strict_numerators():
    degs = dict(P=4, W1=4, W0=3, Wm=2, Wd=3)
    unk = {k: [sp.Symbol(f'{k}{i}') for i in range(d + 1)] for k, d in degs.items()}
    poly = {k: sum(a * x ** i for i, a in enumerate(vv)) for k, vv in unk.items()}

    def resid(u):
        N = sp.diff(u, s) - x * u
        Nd = sp.diff(u, s, 2) - x * sp.diff(u, s)
        return sp.expand(E * u.subs(s, 1) - poly['W1'] * N.subs(s, 1) - poly['Wd'] * Nd.subs(s, 1)
                         - poly['P'] * u.subs(s, 0) - poly['W0'] * N.subs(s, 0) - poly['Wm'] * N.subs(s, -1))
    eqs = []
    for k in range(4):
        eqs += sp.Poly(resid(s ** k), x).all_coeffs()
    eqs.append(resid(s ** 4).subs(x, 0))
    sols = sp.solve(eqs, sum(unk.values(), []), dict=True)
    assert len(sols) == 1 and not any(sp.sympify(q).free_symbols for q in sols[0].values()), "not unique"
    return {k: sp.expand(poly[k].subs(sols[0])) for k in poly}


def documented():
    return {k: sum(sp.Rational(q) * x ** i for i, q in enumerate(vv)) for k, vv in DOC.items()}


def certify(f, name):
    dv = sp.Poly(f, v).degree()
    g = sp.Poly(sp.expand(sp.cancel(f.subs(v, t / (1 + t)) * (1 + t) ** dv)), y, t)
    cs = g.coeffs()
    neg = [(m, q) for m, q in zip(g.monoms(), cs) if q < 0]
    pure_y = sorted([m for m, q in zip(g.monoms(), cs) if m[1] == 0 and q > 0])
    pure_t = sorted([m for m, q in zip(g.monoms(), cs) if m[0] == 0 and q > 0])
    edge = sp.Poly(sp.expand(f.subs(v, 1)), y).all_coeffs()
    print(f"  {name}: deg_v={dv}, deg_y={sp.Poly(f, y).degree()}, monomials={len(cs)}, negative coefficients={len(neg)}")
    print(f"     lowest pure-y monomial {pure_y[0] if pure_y else None}, lowest pure-t monomial {pure_t[0] if pure_t else None}")
    print(f"     edge v=1 (theta=pi): all coefficients in y positive: {all(q > 0 for q in edge)}")
    return len(neg) == 0 and all(q > 0 for q in edge), pure_y, pure_t, neg


def main():
    use_doc = '--documented' in sys.argv
    num = documented() if use_doc else strict_numerators()
    print("numerator set:", "DOCUMENTED 6-digit" if use_doc else "EXACT strict-accuracy solution (unique)")
    for k in ['P', 'W1', 'W0', 'Wm', 'Wd']:
        print(f"  {k}: {[float(q) for q in sp.Poly(num[k], x).all_coeffs()[::-1]]}   value at x=0: {num[k].subs(x, 0)}")
    W1, W0, Wm, Wd, P = (num[k] for k in ('W1', 'W0', 'Wm', 'Wd', 'P'))
    print("  -Wd(-y) coefficients (all > 0 => omega_d > 0 on zL <= 0):", sp.Poly(sp.expand(-Wd.subs(x, -y)), y).all_coeffs())
    print("  E(-y) coefficients (all > 0 => E > 0 on zL <= 0):", sp.Poly(sp.expand(E.subs(x, -y)), y).all_coeffs())
    A1 = W1 + x * Wd + W0 * c + Wm * (2 * c ** 2 - 1)
    A2 = E - P * c
    S2 = 1 - c ** 2                       # sin^2(theta); B1 = -sin*(W0 + 2c Wm), B2 = P sin
    Q = sp.expand(A1 ** 2 * A2 - A1 * S2 * (W0 + 2 * c * Wm) * P - (-Wd) * P ** 2 * S2)
    print("  Q at zL=0 factorised:", sp.factor(Q.subs(x, 0)))
    A1y = sp.expand(A1.subs({x: -y, c: 1 - 2 * v}))
    Qy = sp.expand(Q.subs({x: -y, c: 1 - 2 * v}))
    print("certificate:")
    okA, _, _, _ = certify(A1y, "A1")
    okQ, py, pt, negQ = certify(Qy, "Q ")
    print("  Q(0,0) =", Qy.subs({y: 0, v: 0}))
    verdict = okA and okQ and (1, 0) in py and len(pt) > 0
    print("CERTIFIED: A1 > 0 on the closed strip; Q > 0 on the closed strip except the corner (zL=0, theta=0)" if verdict
          else "NOT CERTIFIED by the one-box test (negative coefficients: %d)" % len(negQ))
    # numeric cross-checks
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(20000):
        co = rng.standard_normal(4)
        a1, b1, a2, b2 = co
        r = np.roots([1, a1 + 1j * b1, a2 + 1j * b2])
        hur = (a1 > 0) and (a1 * a1 * a2 + a1 * b1 * b2 - b2 * b2 > 0)
        bad += hur != bool(np.all(r.real < 0))
    print("Hurwitz criterion random test: mismatches", bad, "of 20000")
    f = {k: sp.lambdify(x, num[k]) for k in num}
    fE = sp.lambdify(x, E)
    worst = np.inf
    for _ in range(20000):
        X = -10 ** rng.uniform(-4, 5)
        th = rng.uniform(1e-6, np.pi)
        z_ = np.exp(1j * th)
        co = [-f['Wd'](X) * z_ ** 2, -(f['W1'](X) + X * f['Wd'](X)) * z_ ** 2 - f['W0'](X) * z_ - f['Wm'](X),
              fE(X) * z_ ** 2 - f['P'](X) * z_]
        worst = min(worst, np.roots(co).real.min())
    print("min Re zN on the boundary locus, 20000 random (zL in [-1e5,-1e-4], theta in (0,pi]):", worst)


if __name__ == '__main__':
    main()
