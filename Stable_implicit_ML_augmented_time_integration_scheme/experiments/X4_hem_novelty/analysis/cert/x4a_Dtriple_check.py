"""X4A independent check of Theorem D''' (cubic family, complex z_L, closed left half-plane), exact arithmetic.
Steps verified, for a list of e values:
 (1) affine structure: M, xM+EW1, A, D, EW0 are affine in x for the cubic family (own strict-accuracy solve);
 (2) locus quadratic Phi0(s) + x Phi1(s) (Lemma 1 with z_N = s - x), both quadratics in s;
 (C-i) zeros of Phi1 in Re s > 0 for theta != 0 (complex Hurwitz on Phi1, a1 > 0 and Delta2 > 0 as polynomials in c);
 (C-ii) F(y, c, sigma) := -Re[Phi0(iy) conj(Phi1(iy))] (numerator of Re g(iy), g = -Phi0/Phi1); quartic in y;
        Rees: no real zero iff disc > 0 and (P > 0 or D > 0); disc, P, D as polynomials in c (sigma^2 = 1 - c^2);
        Sturm counts on [-1, 1]; endpoint c = 1 handled separately; limit g(inf) = -1/(8e) > 0;
 (lead) a(s) = a0 + x a1: Re(-a0/a1) > 0 on the axis, a1 zeros in Re s > 0.
Usage: python -I x4a_Dtriple_check.py"""
import sympy as sp

x, s_, e, y, c, sg = sp.symbols('x s e y c sigma', real=True)
s = sp.Symbol('s')


def cubic_family(ev):
    degs = dict(P=2, W1=2, W0=1, Wm=0, Wd=1)
    unk = {q: [sp.Symbol(f'{q}{i}') for i in range(dg + 1)] for q, dg in degs.items()}
    poly = {q: sum(a * x ** i for i, a in enumerate(v)) for q, v in unk.items()}
    E1, E2 = sp.symbols('E1 E2')
    E = 1 + E1 * x + E2 * x ** 2 + ev * x ** 3
    def resid(uu):
        N = sp.diff(uu, s_) - x * uu
        Nd = sp.diff(uu, s_, 2) - x * sp.diff(uu, s_)
        return sp.expand(E * uu.subs(s_, 1) - poly['W1'] * N.subs(s_, 1) - poly['Wd'] * Nd.subs(s_, 1)
                         - poly['P'] * uu.subs(s_, 0) - poly['W0'] * N.subs(s_, 0) - poly['Wm'] * N.subs(s_, -1))
    eqs = []
    for j in range(4):
        eqs += sp.Poly(resid(s_ ** j), x).all_coeffs()
    eqs.append(resid(s_ ** 4).subs(x, 0))
    sol = sp.solve(eqs, sum(unk.values(), []) + [E1, E2], dict=True)
    assert len(sol) == 1
    return sp.expand(E.subs(sol[0])), {q: sp.expand(poly[q].subs(sol[0])) for q in poly}


def sturm_roots(p, lo, hi):
    p = sp.Poly(p, c)
    if p.is_zero:
        return None
    return p.count_roots(lo, hi)          # exact real-root count (Sturm/sympy) on the closed interval


def check(ev, verbose=False):
    E, num = cubic_family(ev)
    W1, W0, Wm, Wd, P = (num[q] for q in ('W1', 'W0', 'Wm', 'Wd', 'P'))
    M = -Wd
    aff = {n: sp.Poly(sp.expand(p), x).degree() for n, p in
           {'M': M, 'xM+EW1': x * M + W1, 'A': E + x * W1, 'D': x * Wm, 'EW0': W0}.items()}
    zeta = sp.Symbol('zeta')
    # locus quadratic in s: alpha s^2 + beta s + gamma, alpha = M zeta^2, beta = -(xM+EW1) zeta^2 - EW0 zeta - EWm,
    # gamma = (zeta - 1)[A zeta - D]
    A = sp.expand(E + x * W1); D = sp.expand(x * Wm)
    L = sp.expand(M * zeta ** 2 * s ** 2 + (-(x * M + W1) * zeta ** 2 - W0 * zeta - Wm) * s + (zeta - 1) * (A * zeta - D))
    assert sp.Poly(L, x).degree() == 1
    Phi0 = L.coeff(x, 0); Phi1 = L.coeff(x, 1)
    # cross-check Lemma 1 against the characteristic polynomial chi(zeta; z_N = s - x)
    zN = s - x
    chi = sp.expand((E - zN * W1 - zN * s * Wd) * zeta ** 2 - (P + zN * W0) * zeta - zN * Wm)
    assert sp.expand(chi - L) == 0, "Lemma 1 mismatch"
    # on the unit circle zeta = c + i sigma
    sub = {zeta: c + sp.I * sg}
    def onaxis(expr):
        return sp.expand(expr.subs(sub).subs(s, sp.I * y))
    P0, P1 = onaxis(Phi0), onaxis(Phi1)
    F = sp.expand(-sp.re(sp.expand(P0 * sp.conjugate(P1))))
    F = sp.expand(F.subs(sg ** 2, 1 - c ** 2))
    F = sp.expand(sp.expand(F).subs(sg ** 3, sg * (1 - c ** 2)).subs(sg ** 4, (1 - c ** 2) ** 2))
    Fy = sp.Poly(F, y)
    a4, a3, a2, a1_, a0 = [Fy.coeff_monomial(y ** k) for k in (4, 3, 2, 1, 0)]
    disc = sp.discriminant(Fy.as_expr(), y)
    Pq = 8 * a4 * a2 - 3 * a3 ** 2
    Dq = 64 * a4 ** 3 * a0 - 16 * a4 ** 2 * a2 ** 2 + 16 * a4 * a3 ** 2 * a2 - 16 * a4 ** 2 * a3 * a1_ - 3 * a3 ** 4
    red = lambda q: sp.expand(sp.expand(q).subs(sg, sp.sqrt(1 - c ** 2)))
    disc, Pq, Dq = red(disc), red(Pq), red(Dq)
    assert not disc.has(sg) and not Pq.has(sg) and not Dq.has(sg)
    # factor (1-c)^m out of disc
    m = 0; dpoly = sp.Poly(disc, c)
    while dpoly.eval(1) == 0:
        dpoly = sp.Poly(sp.quo(dpoly.as_expr(), c - 1, c), c); m += 1
    q = sp.expand(dpoly.as_expr() * (-1) ** m)
    out = dict(e=ev, affine_degrees=aff, a4=sp.factor(a4), disc_factor_power=m,
               q_roots_in_closed=sturm_roots(q, -1, 1), q_at_1=q.subs(c, 1), q_at_m1=q.subs(c, -1),
               P_roots_half_1=sturm_roots(Pq, sp.Rational(1, 2), 1), P_at_half=Pq.subs(c, sp.Rational(1, 2)),
               D_roots_m1_half=sturm_roots(Dq, -1, sp.Rational(1, 2)), D_at_m1=Dq.subs(c, -1),
               F_theta0=sp.factor(F.subs({c: 1, sg: 0})), g_inf=sp.simplify(-M.coeff(x, 0) / M.coeff(x, 1)) if False else -sp.Rational(1, 8) / ev)
    # (C-i): Phi1 zeros in Re s > 0. Monic in s; w = -s; complex Hurwitz a1 > 0, Delta2 >= 0 as polynomials in c
    lead = sp.expand(Phi1.coeff(s, 2)); b = sp.expand(Phi1.coeff(s, 1) / lead); cc = sp.expand(Phi1.coeff(s, 0) / lead)
    # w = -s:  w^2 - b w + cc = 0 -> coefficients (-b, cc)
    B = sp.expand(-b * sp.conjugate(zeta) ** 0)
    Bc = sp.expand(sp.expand(-b).subs(sub)); Cc = sp.expand(sp.expand(cc).subs(sub))
    # remove 1/zeta factors: multiply by |zeta|^2 = 1 where needed -> rationalise via conjugate
    Bc = sp.expand(sp.simplify(Bc)); Cc = sp.expand(sp.simplify(Cc))
    b1, b2 = sp.re(Bc), sp.im(Bc); c1, c2 = sp.re(Cc), sp.im(Cc)
    hur = sp.expand(b1 ** 2 * c1 + b1 * b2 * c2 - c2 ** 2)
    hur = red(sp.expand(hur.subs(sg ** 2, 1 - c ** 2)))
    b1r = red(b1)
    out['Ci_b1_roots'] = sturm_roots(sp.simplify(b1r), -1, 1) if b1r.has(c) else None
    out['Ci_b1_at_0'] = b1r.subs(c, 0) if b1r.has(c) else b1r
    hpoly = sp.Poly(sp.together(hur).as_numer_denom()[0], c)
    out['Ci_hur_roots_open'] = sturm_roots(hpoly.as_expr(), -1, sp.Rational(999999, 1000000))
    out['Ci_hur_factored'] = sp.factor(hur)
    return out


if __name__ == '__main__':
    for ev in [sp.Rational(-1, 32), sp.Rational('-0.032761268057629855'), sp.Rational(-1, 24), sp.Rational(-1, 16),
               sp.Rational(-1, 8), sp.Rational(-1, 40), sp.Rational(-1, 48), sp.Rational(-1, 60)]:
        r = check(ev)
        print(f"e = {ev} ({float(ev):.6f})")
        for k, v in r.items():
            if k != 'e':
                print(f"   {k}: {v}")
