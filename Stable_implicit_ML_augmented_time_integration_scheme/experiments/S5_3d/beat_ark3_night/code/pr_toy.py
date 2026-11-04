"""Prothero-Robinson toy: y' = lam (y - phi) + phi', exact y = phi.  The rhem3 three-step formula and the one-step
member, scalar, L = ell (ell = lam: exact L; ell = s*lam: W-form with a wrong L), exact history, solved exactly
(the formula is linear in y for this problem)."""
import sys, math
sys.path.insert(0, sys.argv[1])
from integrators.scheme import rhem3 as R
C, O = R.C3, R.ONE1D
def pv(c, z): return sum(ck * z ** k for k, ck in enumerate(c))
phi = lambda t: math.sin(t) + math.cos(2 * t)
dphi = lambda t: math.cos(t) - 2 * math.sin(2 * t)
ddphi = lambda t: -math.sin(t) - 4 * math.cos(2 * t)
def run(lam, ell, N, T=1.0, member=False):
    h = T / N
    X = h * ell
    E = pv(C["E"], X)
    f = lambda y, t: lam * (y - phi(t)) + dphi(t)
    Nf = lambda y, t: f(y, t) - ell * y
    Nd = lambda y, t: (lam - ell) * f(y, t) + (-lam * dphi(t) + ddphi(t))   # J f + f_t - L f
    # N(y) = a y + b ; Nd(y) = c y + d  (linear in y)
    def coef(t):
        a = lam - ell; b = -lam * phi(t) + dphi(t)
        c = (lam - ell) * lam; d = (lam - ell) * (-lam * phi(t) + dphi(t)) - lam * dphi(t) + ddphi(t)
        return a, b, c, d
    if member:
        y, t = phi(0.0), 0.0
        for _ in range(N):
            t1 = t + h
            r = pv(O["P"], X) * y + h * pv(O["EW0"], X) * Nf(y, t) + h * h * pv(O["EWd0"], X) * Nd(y, t)
            a, b, c, d = coef(t1)
            w1, wd = h * pv(O["EW1"], X), h * h * pv(O["EWd1"], X)
            y = (r + w1 * b + wd * d) / (E - w1 * a - wd * c)
            t = t1
        return abs(y - phi(T))
    ys = [phi(0.0), phi(h), phi(2 * h)]
    for n in range(2, N):
        tn, t1 = n * h, (n + 1) * h
        uq, um, un = ys[-3], ys[-2], ys[-1]
        r = (pv(C["P"], X) * un + h * pv(C["EW0"], X) * Nf(un, tn) + h * pv(C["EWm1"], X) * Nf(um, tn - h)
             + h * pv(C["EWm2"], X) * Nf(uq, tn - 2 * h))
        a, b, c, d = coef(t1)
        w1, wd = h * pv(C["EW1"], X), h * h * pv(C["EWd"], X)
        ys.append((r + w1 * b + wd * d) / (E - w1 * a - wd * c))
    return abs(ys[-1] - phi(T))
for member in (False, True):
    print("== %s" % ("one-step member" if member else "three-step formula"))
    for lam in (-1.0, -1e2, -1e4, -1e6):
        for s in (1.0, 0.5, 0.0):
            Ns = [10, 20, 40, 80, 160, 320]
            e = [run(lam, s * lam, n, member=member) for n in Ns]
            p = [math.log(e[i] / e[i + 1]) / math.log(2) if e[i + 1] > 0 and e[i] > 0 else float('nan') for i in range(len(Ns) - 1)]
            print("lam %8.0e  L=%.1f*lam  err %s  orders %s" % (lam, s, " ".join("%.2e" % x for x in e), " ".join("%.2f" % x for x in p)))
