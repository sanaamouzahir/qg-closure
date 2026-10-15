#!/usr/bin/env python3
"""
c16: the one-parameter degree-3 family  E_e(x) = 1 - x/2 + x^2/12 + e (6x - 4x^2 + x^3)
     (= Pade(2,2) denominator + e * x(x^2 - 4x + 6)), the only cubic denominators admitting a strictly
     accurate order-4 realisation.  Scan e: poles, A-stability of P/E, transient fit, sum-stability conditions.
Also: exact dependence on e of the univariate certificate polynomials (they are polynomials in e of degree <= 3),
so the sign conditions give an explicit admissible interval in e.
"""
from fractions import Fraction as Fr
import numpy as np, pickle
from exact_hem import strict_numerators, padd, psub, pmul, pscale, pneg, pev, pstr
from c12_sumstab_exact import build, bp_div_1mc, bp_coeff_c
from hem_coefficients import DEG_PATTERNS

def E_of(e):
    e = Fr(e)
    return [Fr(1), Fr(-1, 2) + 6*e, Fr(1, 12) - 4*e, e]

def cert_polys(e):
    """The univariate certificate polynomials (in x) for E_e, as in c15."""
    d = build(E_of(e)); E, num, M, A, D, H = d['E'], d['num'], d['M'], d['A'], d['D'], d['H']
    X = [Fr(0), Fr(1)]
    K, r = bp_div_1mc(H); assert all(v == 0 for v in r)
    k = [bp_coeff_c(K, i) for i in range(3)]
    rho4 = padd(E, pneg(padd(padd(pmul(num['EW1'], [Fr(4), Fr(-1)]), pmul(num['EWd'], [Fr(12), Fr(-4)])), pmul(num['EWm'], [Fr(-4), Fr(-1)]))))
    EWom = [-v for v in rho4[1:]]
    return {
        'M': M, 'EW1+xM': padd(num['EW1'], pmul(X, M)), 'A': A, '-EWm': pneg(num['EWm']), 'A-D': psub(A, D),
        'B1(-1)': padd(padd(pmul(X, M), num['EW1']), psub(num['EWm'], num['EW0'])),
        'EW_omega': EWom, 'K(-1)': padd(psub(k[0], k[1]), k[2]), 'k0-k2': psub(k[0], k[2]),
    }, num, E

def neg_t(p):  # p(x) -> p(-t) coefficients
    return [v*(-1)**i for i, v in enumerate(p)]

def stability_numbers(E, num):
    Ef = [float(v) for v in E]; Pf = [float(v) for v in num['P']]
    poles = np.roots(Ef[::-1])
    xs = -np.logspace(-3, 4, 3000)
    ratio_neg = np.max(np.abs(np.polyval(Pf[::-1], xs)/np.polyval(Ef[::-1], xs)))
    ys = np.logspace(-3, 4, 3000)*1j
    ratio_imag = np.max(np.abs(np.polyval(Pf[::-1], ys)/np.polyval(Ef[::-1], ys)))
    xs2 = -np.linspace(0, 2000, 40001)
    fit = np.max(np.abs(np.polyval(Pf[::-1], xs2)/np.polyval(Ef[::-1], xs2) - np.exp(xs2)))
    return poles, ratio_neg, ratio_imag, fit

if __name__ == '__main__':
    # exact dependence on e by interpolation at 4 rational nodes
    nodes = [Fr(0), Fr(-1, 40), Fr(-1, 20), Fr(-1, 10)]
    data = [cert_polys(e)[0] for e in nodes]
    names = list(data[0].keys())
    # Lagrange interpolation in e for each (name, coefficient index)
    def lagrange(vals):
        # returns polynomial in e (ascending) through (nodes, vals), exact
        n = len(nodes); poly = [Fr(0)]*n
        for i in range(n):
            li = [Fr(1)]
            denom = Fr(1)
            for j in range(n):
                if j != i:
                    li = pmul(li, [-nodes[j], Fr(1)]); denom *= (nodes[i] - nodes[j])
            poly = padd(poly, pscale(li, vals[i]/denom))
        while len(poly) > 1 and poly[-1] == 0: poly.pop()
        return poly
    print("Certificate polynomials for the degree-3 family, written as p(-t) = sum_i c_i(e) t^i with c_i(e) polynomials in e:")
    cond_polys = []   # all c_i(e) that must be >= 0
    for name in names:
        maxdeg = max(len(dd[name]) for dd in data)
        print(f"  {name}:")
        for i in range(maxdeg):
            vals = [neg_t(dd[name])[i] if i < len(dd[name]) else Fr(0) for dd in data]
            ce = lagrange(vals)
            print(f"     t^{i}: {pstr(ce, 8) if any(v != 0 for v in ce) else '0'}")
            if any(v != 0 for v in ce): cond_polys.append((f"{name} t^{i}", ce))
    # admissible interval in e: all c_i(e) >= 0 (sufficient condition); find by scanning + exact root isolation
    es = np.linspace(-0.2, 0.05, 2501)
    ok = np.ones_like(es, dtype=bool)
    for nm, ce in cond_polys:
        vals = np.array([float(pev(ce, Fr(repr(float(e))))) for e in es])
        ok &= vals >= -1e-15
    good = es[ok]
    print(f"\nsign-certificate holds for e in [{good.min():.5f}, {good.max():.5f}] (grid), lane point e = -0.0327613")
    # which conditions bind at the ends
    for nm, ce in cond_polys:
        v_lo = float(pev(ce, Fr(repr(float(good.min()-1e-3))))); v_hi = float(pev(ce, Fr(repr(float(good.max()+1e-3)))))
        if v_lo < 0 or v_hi < 0: print(f"   binding: {nm}  (below: {v_lo:+.2e}, above: {v_hi:+.2e})")
    # scan of the other properties
    print("\n   e        poles (Re)                 max|P/E| x<0   max|P/E| iR   sup|P/E-e^x|   sum-stab(sign cert)")
    for e in [-0.12, -0.10, -0.08, -0.06, -0.05, -0.04, -0.0327613, -0.03, -0.025, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02]:
        polys, num, E = cert_polys(Fr(repr(e)))
        poles, rn, ri, fit = stability_numbers(E, num)
        cert = all(all(v >= 0 for v in neg_t(p)) for p in polys.values())
        print(f"  {e:+.4f}  {np.array2string(np.sort_complex(poles).real, precision=3):28s} {rn:10.4f} {ri:12.4f} {fit:14.3e}   {cert}")
