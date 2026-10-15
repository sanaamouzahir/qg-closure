"""X4A Theorem 1 checks (independent of the proofs; consistency gate L003).
 (i)  weight functions: F(x) = |x| W_om(x)/(1-e^x) <= min(max_om, 4/x^2), F_A(x) = |x||W_omA(x)|/(1-e^x) <= 6/|x|
      (proved analytically in X4A_REPORT; here sampled in 50-digit arithmetic);
 (ii) Prothero-Robinson: closed-form error predictions vs c2_pr_scaling.run (stiffness in N: lamL=0; stiffness in L: lamN=0);
 (iii) stiff-limit (SOSA) defect of rHEM2 (exact numerators) on the slow manifold of u' = lam u + cos t, including R(x) u_n.
Usage (cwd outside inputs/): python -I x4a_thm1_checks.py"""
import os, sys
import mpmath as mp
HERE = os.path.dirname(os.path.abspath(__file__))
NOV = os.path.normpath(os.path.join(HERE, '..', '..', 'inputs', 'novelty'))
sys.path.insert(0, NOV)
sys.path.insert(0, HERE)
mp.mp.dps = 50
OM, OMA = [0, 1, -1, -1, 1], [0, -2, -1, 2, 1]        # (s+1)s(s-1)^2 and (s+2)(s+1)s(s-1), ascending


def Wpoly(cf, x):
    """int_0^1 e^{x(1-s)} p(s) ds = sum_m (e^x p^(m)(0) - p^(m)(1))/x^(m+1)  (exact, by parts)."""
    x = mp.mpf(x)
    if x == 0:
        return sum(mp.mpf(q) / (k + 1) for k, q in enumerate(cf))
    d0, d1, cc = [], [], [mp.mpf(q) for q in cf]
    while cc:
        d0.append(cc[0]); d1.append(sum(cc)); cc = [k * cc[k] for k in range(1, len(cc))]
    return sum((mp.e ** x * d0[m] - d1[m]) / x ** (m + 1) for m in range(len(d0)))


def part_i():
    print("(i) weight-function bounds")
    omax = mp.findroot(lambda s: 4 * s ** 3 - 3 * s ** 2 - 2 * s + 1, 0.4)
    omax_v = omax * (omax + 1) * (omax - 1) ** 2
    print("  max_[0,1] om = %s at s = %s" % (mp.nstr(omax_v, 8), mp.nstr(omax, 8)))
    worst1 = worst2 = worst3 = 0
    for k in range(0, 1401):
        yv = mp.mpf(10) ** (-4 + k * mp.mpf(9) / 1400)
        xv = -yv
        F = yv * Wpoly(OM, xv) / (1 - mp.e ** xv)
        FA = yv * abs(Wpoly(OMA, xv)) / (1 - mp.e ** xv)
        worst1 = max(worst1, F * yv * yv / 4); worst2 = max(worst2, FA * yv / 6); worst3 = max(worst3, F / mp.mpf(7) * 60)
    print("  sup x^2 F/4 = %s   sup |x| F_A/6 = %s   sup F/(7/60) = %s   (all must be <= 1)"
          % (mp.nstr(worst1, 8), mp.nstr(worst2, 8), mp.nstr(worst3, 8)))


def part_ii():
    from c2_pr_scaling import run
    g4 = lambda t: mp.cos(t) + mp.mpf('4.8') * mp.sin(2 * t)
    g5 = lambda t: -mp.sin(t) + mp.mpf('9.6') * mp.cos(2 * t)
    T = 2
    print("(ii-a) stiffness in N (lamL=0, h=0.05): e = -(8 eps^2/(1+8 eps)) (7/1440) h^5 g5(T - 5h/7)")
    h = mp.mpf('0.05')
    for lam in [-1e2, -1e3, -1e4, -1e5]:
        z = h * lam
        pred = abs((mp.mpf(7) / 1440) * h ** 5 * g5(T - 5 * h / 7) / (z * z / 8 - z))
        meas = run('HER', 0.0, lam, 0.05)
        print("  lamN=%-7g eps=%.0e  pred %.4e  meas %.4e  meas/pred %.4f" % (lam, 1 / abs(float(z)), pred, meas, meas / pred))
    print("(ii-b) stiffness in L (lamL=-1e3, lamN=0): HEM e = -(h^4/24)|x|W_om/(1-e^x) g4(T-3h/5); "
          "EAM4 e = +(h^4/24)|x||W_omA|/(1-e^x) g4(T-6h/5)")
    for hh in [0.2, 0.1, 0.05, 0.025, 0.0125]:
        h = mp.mpf(hh); x = -1000 * h
        ph = h ** 4 / 24 * abs(x) * Wpoly(OM, x) / (1 - mp.e ** x) * abs(g4(T - 3 * h / 5))
        pa = h ** 4 / 24 * abs(x) * abs(Wpoly(OMA, x)) / (1 - mp.e ** x) * abs(g4(T - 6 * h / 5))
        mh, ma, mr = run('HER', -1e3, 0.0, hh), run('EAM4', -1e3, 0.0, hh), run('RAT', -1e3, 0.0, hh)
        print("  h=%-7g eps=%-6.4f HEM %.4e/%.4e (%.4f)  EAM4 %.4e/%.4e (%.4f)  RAT/HEM %.4f  EAM4/HEM meas %.2f pred %.2f lead 3/(2eps) %.1f"
              % (hh, 1 / abs(float(x)), mh, ph, mh / ph, ma, pa, ma / pa, mr / mh, ma / mh, pa / ph, 1.5 * abs(float(x))))


def part_iii():
    import sympy as sp
    import x4a_thm3_certificate as C
    num = C.strict_numerators(); xs = C.x
    F = {k: sp.lambdify(xs, num[k], 'mpmath') for k in num}; FE = sp.lambdify(xs, C.E, 'mpmath')
    print("(iii) rHEM2 (exact numerators) slow-manifold defect for u' = lam u + cos t, u_n on the manifold (R(x)u_n included)")
    man = lambda t, lam: -sum(mp.cos(t + m * mp.pi / 2) / lam ** (m + 1) for m in range(14))
    tn = mp.mpf('0.3')
    for hh in ['0.2', '0.1', '0.05']:
        for lam in [mp.mpf(-1e4), mp.mpf(-1e6), mp.mpf(-1e8)]:
            h = mp.mpf(hh); X = h * lam
            u1 = (F['P'](X) * man(tn, lam) + h * (F['Wm'](X) * mp.cos(tn - h) + F['W0'](X) * mp.cos(tn) + F['W1'](X) * mp.cos(tn + h))
                  - h * h * F['Wd'](X) * mp.sin(tn + h)) / FE(X)
            err = u1 - man(tn + h, lam)
            print("  h=%s lam=%s  err*lam^2 = %s   err*lam^3/h^2 = %s   [prediction -(4.0354/24) N''''(xi) ~ %s]"
                  % (hh, mp.nstr(lam, 2), mp.nstr(err * lam ** 2, 4), mp.nstr(err * lam ** 3 / h ** 2, 5),
                     mp.nstr(mp.mpf('4.035378') / 24 * mp.cos(tn + 2 * h / 5) , 4)))


if __name__ == '__main__':
    part_i(); part_ii(); part_iii()
