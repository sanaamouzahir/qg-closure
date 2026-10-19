#!/usr/bin/env python3
"""
c15: complete certificate for Theorem D (sum-stability for real x = z_L <= 0), for a given rational E.

Reduction (all exact):
  locus zeta = e^{i theta}:  alpha s^2 + beta s + gamma = 0,  s = z_L + z_N,
  gamma = (zeta-1)[(E + x EW1) zeta - x EWm]                       [exactness on constants]
  Re(s1 + s2) = B1(c,x)/M,   B1 = xM + EW1 + EW0 c + EWm(2c^2-1),  M = -EWd      [sum of roots]
  M^3 Re s1 Re s2 |s1 + conj(s2)|^2 = (1-c)^2 K(c,x),  K quadratic in c            [Routh-Hurwitz identity]
  K(1,x) = rho4(x) (A-D)^2 / 6,  rho4 = -x EW_omega  (residual on t^4)             [tangency = stiff error constant]
Univariate inequalities (t = -x >= 0), each proved by coefficient signs or by Sturm's theorem:
  (a) M > 0 ; (b) EW1 + xM > 0, A > 0 ; (c) -EWm > 0, B1(1,x) = A - D > 0, B1(-1,x) > 0 ;
  (d) EW_omega > 0, K(-1,x) > 0, k0 - k2 > 0 (Bernstein middle coefficient of K on [-1,1]) ; (e) D >= 0.
"""
from fractions import Fraction as Fr
import sys, pickle
import numpy as np
from exact_hem import to_fr, padd, psub, pmul, pscale, pneg, pev, pstr
from c12_sumstab_exact import build, bp_div_1mc, bp_coeff_c, bp_eval, bp_deg
from c13_sumstab_univariate import prove_positive, sturm_count, sub_neg
from c11_sumstab_setup import locus_roots, amp_roots

def certificate(E, label):
    d = build(E); E = d['E']; num = d['num']; M = d['M']; A = d['A']; D = d['D']; H = d['H']
    X = [Fr(0), Fr(1)]
    K, r = bp_div_1mc(H)
    assert all(v == 0 for v in r), "H must vanish at c = 1"
    assert bp_deg(K)[0] == 2
    k = [bp_coeff_c(K, i) for i in range(3)]
    K1 = padd(padd(k[0], k[1]), k[2]); Km1 = padd(psub(k[0], k[1]), k[2]); b1 = psub(k[0], k[2])
    # rho4 and EW_omega
    rho4 = padd(E, pneg(padd(padd(pmul(num['EW1'], [Fr(4), Fr(-1)]), pmul(num['EWd'], [Fr(12), Fr(-4)])), pmul(num['EWm'], [Fr(-4), Fr(-1)]))))
    assert rho4[0] == 0
    EWom = [-v for v in rho4[1:]]
    AmD = psub(A, D)
    ident = psub(K1, pscale(pmul(rho4, pmul(AmD, AmD)), Fr(1, 6)))
    print(f"\n==================== {label} ====================")
    print("E =", pstr(E, 10))
    print("exact identities:")
    print("   B1(1,x) - (A - D) =", psub(padd(pmul(X, M), padd(padd(num['EW1'], num['EW0']), num['EWm'])), AmD))
    print("   K(1,x) - rho4 (A-D)^2/6 =", ident)
    print("   EW_omega =", pstr(EWom, 10))
    print("   K(c, 0) =", [str(pev(ki, Fr(0))) for ki in k], " i.e. ", f"{k[0][0]} + ({k[1][0]}) c + ({k[2][0]}) c^2")
    checks = [
        ('(a) M = -EWd', M),
        ('(b1) EW1 + xM', padd(num['EW1'], pmul(X, M))),
        ('(b2) A = E + xEW1', A),
        ('(c1) -EWm', pneg(num['EWm'])),
        ('(c2) B1(1,x) = A - D', AmD),
        ('(c3) B1(-1,x) = xM + EW1 - EW0 + EWm', padd(padd(pmul(X, M), num['EW1']), psub(num['EWm'], num['EW0']))),
        ('(d1) EW_omega', EWom),
        ('(d2) K(-1,x)', Km1),
        ('(d3) k0 - k2 (Bernstein middle coefficient)', b1),
        ('(e) D/x = EWm (so D = x EWm >= 0 for x <= 0)', pneg(num['EWm'])),
    ]
    ok = True
    for name, p in checks:
        print(name); ok &= prove_positive(name, p)
    print("K(1,x) = -x EW_omega (A-D)^2/6: > 0 for x < 0 by (d1),(c2); = 0 at x = 0 (Enright point, K(c,0) has the factor (1-c)).")
    print(f"ALL UNIVARIATE INEQUALITIES PROVED: {ok}")
    # independent numerical confirmation
    numf = {kk: [float(v) for v in vv] for kk, vv in num.items()}
    Ef = [float(v) for v in E]
    th = np.linspace(1e-3, 2*np.pi-1e-3, 4001); worst = 1e9
    for x in [0.0, -0.05, -0.3, -1, -3, -10, -30, -100, -1000, -1e4]:
        for t in th:
            worst = min(worst, locus_roots(Ef, numf, x, t).real.min())
    rng = np.random.default_rng(3); bad = 0; mx = 0
    for x in [0.0, -0.3, -3, -30, -300, -3000]:
        for _ in range(3000):
            s = -rng.exponential(5.0)*rng.choice([0.01, 1, 100]) + 1j*rng.normal(0, 20)
            r = np.abs(amp_roots(Ef, numf, x, s - x)).max(); mx = max(mx, r); bad += r > 1 + 1e-9
    print(f"numerical confirmation: min Re s on locus = {worst:+.2e}; random Re s<0 points: {bad} violations, max|zeta| = {mx:.10f}")
    return ok, dict(K=K, k=k, K1=K1, Km1=Km1, b1=b1, EWom=EWom, rho4=rho4, A=A, D=D, M=M, num=num, E=E)

if __name__ == '__main__':
    from hem_coefficients import E_LOCKED
    E3 = pickle.load(open('c14_E3_exact.pkl', 'rb'))['E']
    res = {}
    for label, E in [('degree-5 locked E', E_LOCKED), ('degree-3 exact E (lane point on the affine line)', E3)]:
        ok, out = certificate(E, label); res[label] = (ok, out)
    pickle.dump(res, open('c15_certificates.pkl', 'wb'))
