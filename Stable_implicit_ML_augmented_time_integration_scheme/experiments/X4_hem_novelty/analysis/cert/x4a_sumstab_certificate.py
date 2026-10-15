"""X4A Theorem D certificate (sum-stability), exact rational arithmetic.

Claim: for z_L = x in the closed wedge W_K = {x = -y(1 + i k): y >= 0, |k| <= K}, every root zeta of the rHEM2
characteristic equation satisfies |zeta| <= 1 whenever Re(x + z_N) <= 0 (z_N complex).

Method: put nu = x + z_N.  For zeta = e^{i theta} the characteristic equation is a quadratic in nu; with w = -nu and
omega_d = -Wd(x):  w^2 + S w + Pc = 0,
   omega_d S  = (W1 - x Wd) + W0 conj(zeta) + Wm conj(zeta)^2,
   omega_d Pc = (E + x W1) - (P - x W0) conj(zeta) + x Wm conj(zeta)^2.
Complex Hurwitz (degree 2): both roots in Re w <= 0 if a1 > 0 and Delta = a1^2 a2 + a1 b1 b2 - b2^2 >= 0
(closure of the strict criterion), where a1 + i b1 = S, a2 + i b2 = Pc.  Denominators are cleared by conj(omega_d)
and F = (1+tau^2)^2 (conj(zeta) = (1 - i tau)^2/(1 + tau^2), tau = tan(theta/2)); D = |omega_d|^2 F.
Delta carries a factor tau^m (contact at theta = 0, where nu = 0 is a root by exactness on constants); R = Delta/tau^m.

Certificate: a1 > 0 and R >= 0 for y in [0, inf), k in [0, K], tau in R (k < 0 follows by conjugation:
x -> conj(x), tau -> -tau).  Bernstein expansion with exact rationals on the compactified box (y = u/(1-u);
tau = +-sv on [-1,1], tau = +-1/sv outside), with de Casteljau subdivision.

Continuation: roots -> 0 as nu -> -inf (Wd != 0); the half-plane Re nu <= 0 is connected; so no root can leave the
closed unit disk while Re nu <= 0.

Usage: python -I x4a_sumstab_certificate.py [locked|deg3] [K]
   K = tan of the wedge half-angle; default 1143/100 (about 85 deg); K = 0 is the real axis.
"""
import sys
import time
from fractions import Fraction as Fr
from math import comb

import numpy as np
import sympy as sp

x, s_ = sp.symbols('x s')
y, k, tau, u, w, sv = sp.symbols('y k tau u w sv', real=True)
I = sp.I


def strict_numerators(E, d, free_E=None):
    """Exact strict accuracy (u = t^j, j=0..3, all x) + order 4 at x = 0.
    Degree pattern: P d-1, W1 d-1, W0 d-2, Wm d-3, Wd d-2.
    E: list (or dict index->value).  free_E: indices of E coefficients treated as unknowns."""
    degs = dict(P=d - 1, W1=d - 1, W0=d - 2, Wm=d - 3, Wd=d - 2)
    unk = {q: [sp.Symbol(f'{q}{i}') for i in range(dg + 1)] for q, dg in degs.items()}
    poly = {q: sum(a * x ** i for i, a in enumerate(v)) for q, v in unk.items()}
    Es = [sp.Symbol(f'E{i}') if (free_E and i in free_E) else E[i] for i in range(d + 1)]
    Ep = sum(c * x ** i for i, c in enumerate(Es))

    def resid(uu):
        N = sp.diff(uu, s_) - x * uu
        Nd = sp.diff(uu, s_, 2) - x * sp.diff(uu, s_)
        return sp.expand(Ep * uu.subs(s_, 1) - poly['W1'] * N.subs(s_, 1) - poly['Wd'] * Nd.subs(s_, 1)
                         - poly['P'] * uu.subs(s_, 0) - poly['W0'] * N.subs(s_, 0) - poly['Wm'] * N.subs(s_, -1))
    eqs = []
    for j in range(4):
        eqs += sp.Poly(resid(s_ ** j), x).all_coeffs()
    eqs.append(resid(s_ ** 4).subs(x, 0))
    vars_ = sum(unk.values(), []) + [e for e in Es if isinstance(e, sp.Symbol)]
    sol = sp.solve(eqs, vars_, dict=True)
    assert len(sol) == 1 and not any(sp.sympify(q).free_symbols for q in sol[0].values()), "not unique"
    num = {q: sp.expand(poly[q].subs(sol[0])) for q in poly}
    return sp.expand(Ep.subs(sol[0])), num


def build(E, num):
    xs = -y * (1 + I * k)
    ev = lambda p: sp.expand(p.subs(x, xs))
    W1, W0, Wm, Wd, P = [ev(num[q]) for q in ('W1', 'W0', 'Wm', 'Wd', 'P')]
    EE = ev(E)
    wd = -Wd
    zb = (1 - I * tau) ** 2
    F = 1 + tau ** 2
    Snum = sp.expand((W1 - xs * Wd) * F ** 2 + W0 * zb * F + Wm * zb ** 2)
    Pnum = sp.expand((EE + xs * W1) * F ** 2 - (P - xs * W0) * zb * F + xs * Wm * zb ** 2)
    wdc = sp.expand(sp.conjugate(wd))
    SA, PA = sp.expand(Snum * wdc), sp.expand(Pnum * wdc)
    a1, b1, a2, b2 = [sp.expand(q) for q in (sp.re(SA), sp.im(SA), sp.re(PA), sp.im(PA))]
    D = sp.expand(sp.expand(wd * wdc) * F ** 2)
    Delta = sp.expand(a1 ** 2 * a2 + a1 * b1 * b2 - D * b2 ** 2)
    m = min(mo[0] for mo in sp.Poly(Delta, tau).monoms())
    R = sp.expand(sp.cancel(Delta / tau ** m))
    return a1, R, m


def to_bernstein(expr, K, region):
    """Map to the unit box (u, w, sv) in [0,1]^3; return the exact Bernstein tensor (object array of Fractions)."""
    dy = sp.Poly(expr, y).degree()
    dt = sp.Poly(expr, tau).degree()
    e = expr.subs(k, K * w)
    if region == '+in':
        e = e.subs(tau, sv)
    elif region == '-in':
        e = e.subs(tau, -sv)
    elif region == '+out':
        e = sp.expand(e.subs(tau, 1 / sv) * sv ** dt)
    elif region == '-out':
        e = sp.expand(e.subs(tau, -1 / sv) * sv ** dt)
    e = sp.expand(sp.cancel(e.subs(y, u / (1 - u)) * (1 - u) ** dy))
    p = sp.Poly(e, u, w, sv)
    n = [p.degree(u), p.degree(w), p.degree(sv)]
    A = np.empty([q + 1 for q in n], dtype=object)
    A[...] = Fr(0)
    for (i, j, l), c in p.terms():
        A[i, j, l] = Fr(int(c.p), int(c.q))
    B = A
    for ax in range(3):
        nn = n[ax]
        Bm = np.moveaxis(B, ax, 0).copy()
        out = np.empty_like(Bm)
        for i in range(nn + 1):
            acc = Bm[0] * 0
            for j in range(i + 1):
                acc = acc + Bm[j] * Fr(comb(i, j), comb(nn, j))
            out[i] = acc
        B = np.moveaxis(out, 0, ax)
    return B


def split(B, ax):
    Bm = np.moveaxis(B, ax, 0)
    n = Bm.shape[0] - 1
    cur = [Bm[i] for i in range(n + 1)]
    L, Rr = [cur[0]], [cur[n]]
    for _ in range(n):
        cur = [(cur[i] + cur[i + 1]) * Fr(1, 2) for i in range(len(cur) - 1)]
        L.append(cur[0])
        Rr.append(cur[-1])
    Lb = np.moveaxis(np.array(L, dtype=object), 0, ax)
    Rb = np.moveaxis(np.array(Rr[::-1], dtype=object), 0, ax)
    return Lb, Rb


def corners_min(B):
    return min(B[i, j, l] for i in (0, -1) for j in (0, -1) for l in (0, -1))


def certify(B0, strict, maxboxes=6000):
    stack = [(B0, 0)]
    done = nb = 0
    while stack:
        B, depth = stack.pop()
        nb += 1
        mn = min(B.flat)
        if mn > 0 or (mn >= 0 and not strict):
            done += 1
            continue
        cm = corners_min(B)
        if cm < 0 or (strict and cm <= 0):
            return False, f"corner value {float(cm):.3e} at depth {depth} (claim fails or degenerates there)", nb
        if nb > maxboxes:
            return False, "box budget exhausted", nb
        Lb, Rb = split(B, depth % 3)
        stack += [(Lb, depth + 1), (Rb, depth + 1)]
    return True, f"certified, {done} leaf boxes", nb


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'locked'
    K = sp.Rational(sys.argv[2]) if len(sys.argv) > 2 else sp.Rational(1143, 100)
    t0 = time.time()
    if which == 'locked':
        Edec = ['1', '-0.70061', '0.232401', '-0.047439', '0.0063571', '-0.00047864']
        E, num = strict_numerators([sp.Rational(q) for q in Edec], 5)
    else:
        # degree-3 denominators form a one-parameter family; fix E3 at the hem_coefficients.py value
        E3 = sp.Rational('-0.032761268057629855')
        E, num = strict_numerators({0: sp.Integer(1), 3: E3}, 3, free_E=[1, 2])
    print("E =", [float(c) for c in sp.Poly(E, x).all_coeffs()[::-1]],
          " roots:", [complex(r) for r in sp.Poly(E, x).nroots()])
    for q in ('P', 'W1', 'W0', 'Wm', 'Wd'):
        print(f"  {q}: {[float(c) for c in sp.Poly(num[q], x).all_coeffs()[::-1]]}")
    a1, R, m = build(E, num)
    print(f"Delta = tau^{m} R; R has {len(sp.Poly(R, y, k, tau).terms())} terms; built in {time.time() - t0:.0f}s; "
          f"K = {float(K)} (half-angle {float(sp.atan(K) * 180 / sp.pi):.4f} deg)", flush=True)
    allok = True
    regions = ('+in', '+out') if K == 0 else ('+in', '-in', '+out', '-out')
    for name, f, strict in [('a1', a1, True), ('R', R, False)]:
        for region in regions:
            t1 = time.time()
            B = to_bernstein(f, K, region)
            ok, msg, nb = certify(B, strict)
            allok &= ok
            print(f"  {name:2s} tau {region:4s}: {'OK  ' if ok else 'FAIL'} {msg} (boxes {nb}, {time.time() - t1:.0f}s)",
                  flush=True)
    print("THEOREM D CERTIFIED on this wedge" if allok else "NOT CERTIFIED on this wedge")


if __name__ == '__main__':
    main()
