#!/usr/bin/env python3
"""
c13: the univariate inequalities that finish Theorem D for real x <= 0 (locked degree-5 E).
  (C0) EW1 + xM > 0, A > 0           -> leading coefficient a(s) has no zero in Re s <= 0
  (C1) B1(1,x) > 0, B1(-1,x) > 0, EWm < 0 -> Re(s1 + s2) > 0 on the whole locus
  (C2) K(1,x) > 0, K(-1,x) > 0       -> Re s1 * Re s2 > 0 on the locus (theta != 0)
Each is a polynomial in t = -x >= 0.  Proof technique: all coefficients >= 0 (then trivially > 0 for t >= 0),
else Sturm's theorem on [0, inf) in exact rational arithmetic (no real root) + value at t = 0.
Also: numerical identity check  G = M^3 Re(s1) Re(s2) |s1 + conj(s2)|^2.
"""
from fractions import Fraction as Fr
import pickle, numpy as np
from exact_hem import padd, psub, pmul, pscale, pneg, pev, pstr, pder
from c12_sumstab_exact import bp_eval, bp_coeff_c, bp_deg, build
from c11_sumstab_setup import locus_roots
from hem_coefficients import E_LOCKED, two_step

def sub_neg(p):           # p(x) -> p(-t)
    return [v * (-1)**i for i, v in enumerate(p)]

def pdivmod(a, b):
    a = a[:];
    while len(a) > 1 and a[-1] == 0: a.pop()
    b = b[:]
    while len(b) > 1 and b[-1] == 0: b.pop()
    if len(a) < len(b): return [Fr(0)], a
    q = [Fr(0)]*(len(a)-len(b)+1)
    for i in range(len(a)-len(b), -1, -1):
        q[i] = a[i+len(b)-1] / b[-1]
        for j, bj in enumerate(b): a[i+j] -= q[i]*bj
    r = a[:len(b)-1] or [Fr(0)]
    while len(r) > 1 and r[-1] == 0: r.pop()
    return q, r

def sturm_count(p, lo, hi):
    """Number of distinct real roots of p in (lo, hi]; hi may be the string 'inf'."""
    seq = [p, pder(p)]
    while True:
        q, r = pdivmod(seq[-2], seq[-1])
        if all(v == 0 for v in r): break
        seq.append(pneg(r))
    def signs_at(z):
        out = []
        for s in seq:
            if z == 'inf':
                v = s[-1]
            else:
                v = pev(s, z)
            if v != 0: out.append(1 if v > 0 else -1)
        return sum(1 for a, b in zip(out, out[1:]) if a != b)
    return signs_at(lo) - signs_at(hi)

def prove_positive(name, p):
    """p(x) given in x; prove p(x) > 0 for all x <= 0."""
    q = sub_neg(p)
    while len(q) > 1 and q[-1] == 0: q.pop()
    print(f"  {name}(-t) = {pstr(q, 6)}")
    if all(v >= 0 for v in q) and q[0] > 0:
        print(f"    -> all coefficients >= 0 and constant term > 0: positive for every t >= 0.  [sign argument]")
        return True
    n = sturm_count(q, Fr(0), 'inf')
    v0 = q[0]
    print(f"    -> Sturm: {n} real roots in (0, inf); value at t=0: {float(v0):.6g}; "
          f"{'positive on [0,inf)' if n == 0 and v0 > 0 else 'NOT proved'}  [Sturm argument]")
    return n == 0 and v0 > 0

if __name__ == '__main__':
    d = build(E_LOCKED)
    E, num, M, A, D, B1 = d['E'], d['num'], d['M'], d['A'], d['D'], d['B1']
    H = d['H']
    from c12_sumstab_exact import bp_div_1mc
    # G = (1-c) H and H = (1-c) K exactly (K quadratic in c); the earlier version of this file divided once more,
    # which is NOT exact for x != 0 (only at x = 0). The complete certificate is c15_sumstab_proof.py; this file keeps
    # the univariate provers and an identity check with a proper scale.
    K, rem = bp_div_1mc(H)
    assert all(v == 0 for v in rem), "H must be divisible by (1-c)"
    X = [Fr(0), Fr(1)]
    k = [bp_coeff_c(K, i) for i in range(3)]
    checks = {
        'EW1 + xM': padd(num['EW1'], pmul(X, M)),
        'A = E + x EW1': A,
        'M = -EWd': M,
        '-EWm': pneg(num['EWm']),
        'B1(1,x) = A - D': psub(A, D),
        'B1(-1,x)': padd(padd(pmul(X, M), num['EW1']), psub(num['EWm'], num['EW0'])),
        'K(-1,x)': padd(psub(k[0], k[1]), k[2]),
        'k0 - k2 (Bernstein middle coefficient of K)': psub(k[0], k[2]),
    }
    ok = True
    for name, p in checks.items():
        print(name)
        ok &= prove_positive(name, p)
    # identity check: G := M^3 Re s1 Re s2 |s1 + conj(s2)|^2 = (1-c)^2 K(c,x)  (scaled absolute error; the tangency at
    # theta = 0 makes a relative error meaningless there)
    numf = {kk: [float(v) for v in vv] for kk, vv in num.items()}
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(3000):
        x = -rng.exponential(30) * rng.choice([0.01, 1.0, 10.0]); th = rng.uniform(0.05, 2*np.pi-0.05)
        s1, s2 = locus_roots([float(v) for v in E], numf, x, th)
        Mv = float(pev(M, Fr(x)))
        lhs = Mv**3 * s1.real * s2.real * abs(s1 + np.conj(s2))**2
        c = np.cos(th)
        rhs = (1-c)**2 * float(bp_eval(K, Fr(repr(float(c))), Fr(x)))
        scale = Mv**3 * abs(s1) * abs(s2) * abs(s1 + np.conj(s2))**2 + 1e-300
        worst = max(worst, abs(lhs-rhs)/scale)
    ident_ok = worst < 1e-8
    print(f"identity  M^3 Re s1 Re s2 |s1+conj(s2)|^2 = (1-c)^2 K(c,x):  max scaled error {worst:.2e}  -> {'PASS' if ident_ok else 'FAIL'}")
    print("K(1,x) = -x EW_omega (A-D)^2/6 >= 0 for x <= 0 (exact identity, see c15); K(c,0) = (1-c)(3-c)/576.")
    print("ALL PROVED (univariate inequalities AND identity check):", ok and ident_ok)
    # second root at theta = 0 and the second characteristic root at s = 0
    for x in [0, -1, -10, -100, -1000]:
        xr = Fr(x)
        s2 = float(pev(checks['B1(1,x) = A - D'], xr) / pev(M, xr))
        zeta2 = float(pev(D, xr) / pev(A, xr))     # product of zeta-roots at s=0: c/a = x EWm / A
        print(f"x={x}: second locus root at theta=0: s2 = {s2:.4f};  second zeta-root at s=0: {zeta2:+.4f}")
    pickle.dump({'k0': k[0], 'k1': k[1], 'k2': k[2]}, open('c13_K012.pkl', 'wb'))
