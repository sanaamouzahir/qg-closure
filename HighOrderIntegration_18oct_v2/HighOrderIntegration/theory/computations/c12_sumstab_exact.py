#!/usr/bin/env python3
"""
c12: exact reduction of Theorem D (sum-stability, real x = z_L <= 0) to polynomial inequalities, and
     the structural facts (factorisations) that follow from the strict-accuracy identities.

Notation (see c11): boundary locus zeta = e^{i theta}, w = e^{-i theta}, c = cos theta, M = -EWd > 0,
    b = B/M,  B = x M + EW1 + EW0 w + EWm w^2
    c = C/M,  C = (1 - w) (A - D w),  A = E + x EW1,  D = x EWm
p = -s solves p^2 + b p + c = 0.  Both roots in the closed left half-plane  <=>  Re b >= 0 and
    G := B1^2 C1 + B1 B2 C2 - M C2^2 >= 0        (Routh-Hurwitz for complex quadratics, scaled by M^3)
G is a polynomial in c alone (sin^2 = 1 - c^2) and
    G = (1 - c) H(c, x),   H = B1^2 [A - D(1+2c)] - (1+c)(A + D - 2Dc) [ (EW0 + 2c EWm) B1 + M (A + D - 2Dc) ],
    B1 = x M + EW1 + EW0 c + EWm (2c^2 - 1).
Claim to verify exactly: (1-c)^2 | H  (order-4 consequence), K := H/(1-c)^2 > 0 on [-1,1] x (-inf, 0].
"""
from fractions import Fraction as Fr
import itertools, sys, time
from exact_hem import two_step_exact, to_fr, padd, psub, pmul, pscale, pneg, pev, pstr
from hem_coefficients import E_LOCKED, E_DEG3

# ---------- bivariate polynomials in (c, x): dict {(i,j): Fraction} for c^i x^j ----------
def bp_from_x(px):            # polynomial in x only
    return {(0, j): v for j, v in enumerate(px) if v != 0}
def bp_const(v): return {(0, 0): Fr(v)} if v != 0 else {}
C_ = {(1, 0): Fr(1)}
def bp_add(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, Fr(0)) + v
        if out[k] == 0: del out[k]
    return out
def bp_neg(a): return {k: -v for k, v in a.items()}
def bp_sub(a, b): return bp_add(a, bp_neg(b))
def bp_mul(a, b):
    out = {}
    for (i1, j1), v1 in a.items():
        for (i2, j2), v2 in b.items():
            k = (i1+i2, j1+j2); out[k] = out.get(k, Fr(0)) + v1*v2
    return {k: v for k, v in out.items() if v != 0}
def bp_scale(a, s): return {k: v*s for k, v in a.items()} if s != 0 else {}
def bp_eval(a, c, x):
    return sum(v * c**i * x**j for (i, j), v in a.items())
def bp_deg(a):
    return (max(i for i, j in a) if a else 0, max(j for i, j in a) if a else 0)
def bp_coeff_c(a, i):         # coefficient of c^i: polynomial in x (list)
    d = max([j for (ii, j) in a if ii == i], default=-1)
    out = [Fr(0)]*(d+1)
    for (ii, j), v in a.items():
        if ii == i: out[j] = v
    return out if out else [Fr(0)]
def bp_div_1mc(a):
    """Exact division by (1 - c). Returns (quotient, remainder as polynomial in x)."""
    dc, dx = bp_deg(a)
    # write a = sum_i c^i a_i(x); divide by (1 - c) = -(c - 1): synthetic division at c = 1
    coeffs = [bp_coeff_c(a, i) for i in range(dc+1)]
    # a(c) = (c - 1) q(c) + r ; q_{dc-1} = a_dc, q_{i-1} = a_i + q_i
    q = [None]*dc
    acc = coeffs[dc]
    for i in range(dc, 0, -1):
        q[i-1] = acc
        acc = padd(coeffs[i-1], acc)
    r = acc
    # a = (c-1) q + r = (1-c)(-q) + r
    quot = {}
    for i, qi in enumerate(q):
        for j, v in enumerate(qi):
            if v != 0: quot[(i, j)] = -v
    return quot, r

def build(E):
    E = to_fr(E); num = two_step_exact(E)
    EW1, EW0, EWm, EWd, P = num['EW1'], num['EW0'], num['EWm'], num['EWd'], num['P']
    M = pneg(EWd)
    X = [Fr(0), Fr(1)]
    A = padd(E, pmul(X, EW1)); D = pmul(X, EWm)
    bA, bD, bM = bp_from_x(A), bp_from_x(D), bp_from_x(M)
    B1 = bp_add(bp_add(bp_from_x(pmul(X, M)), bp_from_x(EW1)),
                bp_add(bp_mul(C_, bp_from_x(EW0)), bp_mul(bp_sub(bp_scale(bp_mul(C_, C_), 2), bp_const(1)), bp_from_x(EWm))))
    T1 = bp_sub(bA, bp_mul(bD, bp_add(bp_const(1), bp_scale(C_, 2))))            # A - D(1+2c)
    T2 = bp_sub(bp_add(bA, bD), bp_scale(bp_mul(bD, C_), 2))                      # A + D - 2Dc
    T3 = bp_add(bp_from_x(EW0), bp_scale(bp_mul(C_, bp_from_x(EWm)), 2))          # EW0 + 2c EWm
    H = bp_sub(bp_mul(bp_mul(B1, B1), T1),
               bp_mul(bp_mul(bp_add(bp_const(1), C_), T2), bp_add(bp_mul(T3, B1), bp_mul(bM, T2))))
    return dict(E=E, num=num, M=M, A=A, D=D, B1=B1, H=H, T1=T1, T2=T2, T3=T3)

if __name__ == '__main__':
    d = build(E_LOCKED)
    E, num, M, A, D, B1, H = d['E'], d['num'], d['M'], d['A'], d['D'], d['B1'], d['H']
    print("A = E + x EW1 =", pstr(A))
    print("D = x EWm      =", pstr(D))
    print("M = -EWd       =", pstr(M))
    print("EW1 + xM       =", pstr(padd(num['EW1'], pmul([Fr(0), Fr(1)], M))))
    S = padd(padd(num['EW1'], num['EW0']), num['EWm'])
    Lam = psub(S, pmul([Fr(0), Fr(1)], M))
    print("Lambda = S - xM =", pstr(Lam), " ; A - D =", pstr(psub(A, D)), " (must be equal: u=t identity)")
    print("B1(c=1) = Lambda + 2xM =", pstr(bp_coeff_c({(0, j): v for (i, j), v in B1.items()}, 0) if False else padd(Lam, pscale(pmul([Fr(0), Fr(1)], M), 2))))
    print("B1(c=-1) = xM + EW1 - EW0 + EWm =", pstr(padd(padd(pmul([Fr(0), Fr(1)], M), num['EW1']), psub(num['EWm'], num['EW0']))))
    print("deg H (c, x):", bp_deg(H))
    q1, r1 = bp_div_1mc(H); print("H mod (1-c):", r1)
    q2, r2 = bp_div_1mc(q1); print("H/(1-c) mod (1-c):", r2)
    q3, r3 = bp_div_1mc(q2); print("H/(1-c)^2 mod (1-c):", r3, "(nonzero expected: K(1,x))")
    K = q2
    print("deg K (c, x):", bp_deg(K))
    for i in range(bp_deg(K)[0]+1):
        print(f"  K coefficient of c^{i}:", pstr(bp_coeff_c(K, i), 10))
    # quick numeric sanity: K > 0 on a grid
    import numpy as np
    worst = (1e9, None)
    for c in np.linspace(-1, 1, 201):
        for x in [0, -1e-3, -1e-2, -0.1, -0.5, -1, -2, -5, -10, -20, -50, -100, -300, -1000, -1e4]:
            v = float(bp_eval(K, Fr(repr(float(c))), Fr(x)))
            if v < worst[0]: worst = (v, (c, x))
    print("min K on grid:", worst)
    import pickle
    pickle.dump({'K': K, 'H': H, 'B1': B1, 'A': A, 'D': D, 'M': M, 'num': num, 'E': E}, open('c12_K.pkl', 'wb'))
