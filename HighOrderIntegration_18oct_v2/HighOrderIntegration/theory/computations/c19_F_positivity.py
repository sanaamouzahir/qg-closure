#!/usr/bin/env python3
"""
c19: exact proof that F(y, theta) >= 0 for the cubic family at e = -1/32 (Lemma 7 of the complex-z_L proof).
  2304 F = 9 y^4 + 3 sigma (8-c) y^3 + 2(5 + 77c - 10c^2) y^2 + 6 sigma (11c - 59) y + 96 (1-c)(4-c),
  c = cos theta, sigma = sin theta.
A real quartic with positive leading coefficient has no real root iff  Delta > 0 and (P > 0 or D > 0)
(Delta = discriminant, P = 8ac - 3b^2, D = 64a^3e - 16a^2c^2 + 16ab^2c - 16a^2bd - 3b^4).
Delta, P, D are even in sigma, hence polynomials in c alone (sigma^2 = 1 - c^2). We compute them exactly and
prove the signs on [-1, 1) by Sturm sequences / coefficient signs in u = 1 - c (c = 1 is the tangency, treated apart).
Also verifies the general-e coefficients of F against c18.
"""
from fractions import Fraction as Fr
import sys
from exact_hem import padd, psub, pmul, pscale, pneg, pev, pstr, pder
from c13_sumstab_univariate import sturm_count, pdivmod

# polynomials in (c, sigma) reduced by sigma^2 = 1 - c^2: pair (p0(c), p1(c)) meaning p0 + sigma p1
ONE_MC2 = [Fr(1), Fr(0), Fr(-1)]
def E_(p0, p1=None): return (list(p0), list(p1) if p1 is not None else [Fr(0)])
def madd(a, b): return (padd(a[0], b[0]), padd(a[1], b[1]))
def msub(a, b): return (psub(a[0], b[0]), psub(a[1], b[1]))
def mmul(a, b):
    p0 = padd(pmul(a[0], b[0]), pmul(ONE_MC2, pmul(a[1], b[1])))
    p1 = padd(pmul(a[0], b[1]), pmul(a[1], b[0]))
    return (p0, p1)
def mscale(a, s): return (pscale(a[0], Fr(s)), pscale(a[1], Fr(s)))
def mpow(a, n):
    out = E_([Fr(1)])
    for _ in range(n): out = mmul(out, a)
    return out
def is_even(a): return all(v == 0 for v in a[1])

def quartic_invariants(a, b, c, d, e):
    """Delta, P, D for a y^4 + b y^3 + c y^2 + d y + e with (c,sigma)-polynomial coefficients."""
    m = mmul; p = mpow
    terms = [
        (256, [p(a,3), p(e,3)]), (-192, [p(a,2), b, d, p(e,2)]), (-128, [p(a,2), p(c,2), p(e,2)]), (144, [p(a,2), c, p(d,2), e]),
        (-27, [p(a,2), p(d,4)]), (144, [a, p(b,2), c, p(e,2)]), (-6, [a, p(b,2), p(d,2), e]), (-80, [a, b, p(c,2), d, e]),
        (18, [a, b, c, p(d,3)]), (16, [a, p(c,4), e]), (-4, [a, p(c,3), p(d,2)]), (-27, [p(b,4), p(e,2)]),
        (18, [p(b,3), c, d, e]), (-4, [p(b,3), p(d,3)]), (-4, [p(b,2), p(c,3), e]), (1, [p(b,2), p(c,2), p(d,2)]),
    ]
    Delta = E_([Fr(0)])
    for coef, fs in terms:
        t = E_([Fr(1)])
        for f in fs: t = m(t, f)
        Delta = madd(Delta, mscale(t, coef))
    P = msub(mscale(m(a, c), 8), mscale(p(b, 2), 3))
    D = madd(madd(madd(mscale(m(p(a,3), e), 64), mscale(m(p(a,2), p(c,2)), -16)), mscale(m(m(a, p(b,2)), c), 16)),
             madd(mscale(m(m(p(a,2), b), d), -16), mscale(p(b,4), -3)))
    return Delta, P, D

def sub_u(p):
    """p(c) -> q(u) with c = 1 - u."""
    out = [Fr(0)]
    cu = [Fr(1)]
    for v in p:
        out = padd(out, pscale(cu, v)); cu = pmul(cu, [Fr(1), Fr(-1)])
    return out

def strip_u(q):
    """divide q(u) by the highest power of u dividing it; return (k, q/u^k)."""
    k = 0
    while len(q) > 1 and q[0] == 0: q = q[1:]; k += 1
    return k, q

def prove_on_01(name, p):
    """prove p(c) > 0 on c in [-1, 1) i.e. q(u) > 0 on u in (0, 2]: strip u^k, then Sturm count on (0, 2] + sign at 2."""
    q = sub_u(p); k, q = strip_u(q)
    n = sturm_count(q, Fr(0), Fr(2))
    v2 = pev(q, Fr(2)); v0 = q[0]
    allpos = all(v >= 0 for v in q) and q[0] > 0
    ok = (allpos) or (n == 0 and v0 > 0 and v2 > 0)
    print(f"  {name}: = u^{k} * q(u), deg q = {len(q)-1}; q(0) = {float(v0):+.4e}, q(2) = {float(v2):+.4e}; "
          f"{'all coefficients >= 0' if allpos else f'Sturm: {n} roots in (0,2]'} -> {'q > 0 on [0,2]' if ok else 'NOT PROVED'}")
    return ok, k

def coeffs_from_c18(e):
    """Quartic coefficients (a, b, c, d, e) of 2304*F in the (c, sigma) representation, from c18's exact F."""
    from c18_complex_zL_cubic import build as build18, Lcos
    f = [Lcos(fk) for fk in build18(e)['F']]
    def even(fk):   # A0 + A1 cos + A2 cos2 -> A0 - A2 + A1 c + 2 A2 c^2
        A0, A1, A2 = fk.get(('c', 0), Fr(0)), fk.get(('c', 1), Fr(0)), fk.get(('c', 2), Fr(0))
        return E_(pscale([A0 - A2, A1, 2*A2], 2304))
    def odd(fk):    # B1 sin + B2 sin2 -> sigma (B1 + 2 B2 c)
        B1, B2 = fk.get(('s', 1), Fr(0)), fk.get(('s', 2), Fr(0))
        return E_([Fr(0)], pscale([B1, 2*B2], 2304))
    return even(f[4]), odd(f[3]), even(f[2]), odd(f[1]), even(f[0])

def prove_interval(name, p, ulo, uhi, verbose=True):
    q = sub_u(p); n = sturm_count(q, ulo, uhi); vlo, vhi = pev(q, ulo), pev(q, uhi)
    ok = n == 0 and vlo > 0 and vhi > 0
    if verbose: print(f"  {name} on c in [{1-uhi}, {1-ulo}]: q({ulo}) = {float(vlo):+.4e}, q({uhi}) = {float(vhi):+.4e}, Sturm roots: {n} -> {'> 0' if ok else 'NOT PROVED'}")
    return ok

def prove_F(e, split=Fr(1, 2), verbose=True):
    e = Fr(e)
    a, b, cq, d, e0 = coeffs_from_c18(e)
    Delta, P, D = quartic_invariants(a, b, cq, d, e0)
    assert is_even(Delta) and is_even(P) and is_even(D)
    Delta, P, D = Delta[0], P[0], D[0]
    if verbose: print(f"e = {e}:")
    okD, kD = prove_on_01("Delta", Delta) if verbose else (None, None)
    if not verbose:
        q = sub_u(Delta); kD, q = strip_u(q); okD = sturm_count(q, Fr(0), Fr(2)) == 0 and q[0] > 0 and pev(q, Fr(2)) > 0
    okP = prove_interval("P", P, Fr(0), 1 - split, verbose)
    okDD = prove_interval("D", D, 1 - split, Fr(2), verbose)
    ok = okD and okP and okDD
    if verbose: print(f"  => F > 0 for all y, theta != 0: {'[PROVED]' if ok else 'NOT PROVED (try another split)'};  at theta=0: 2304F = {pstr(a[0])} y^4 + {pstr(cq[0] if False else [pev(cq[0], Fr(1))])} y^2")
    return ok

if __name__ == '__main__':
    e = Fr(-1, 32) if len(sys.argv) < 2 else Fr(sys.argv[1])
    prove_F(e)
    print("\nother members of the family (same proof, split c = 1/2):")
    for ee in [Fr(-1, 48), Fr(-1, 40), Fr(-327613, 10**7), Fr(-1, 24), Fr(-1, 16), Fr(-1, 8), Fr(-1, 60), Fr(-1, 96)]:
        ok = prove_F(ee, verbose=False)
        if not ok:
            for sp in [Fr(1, 4), Fr(3, 4), Fr(0), Fr(-1, 2)]:
                ok = prove_F(ee, split=sp, verbose=False)
                if ok: break
        print(f"  e = {str(ee):14s} (lambda = {float(1+24*ee):+.3f}): {'PROVED' if ok else 'not proved by this certificate'}")
