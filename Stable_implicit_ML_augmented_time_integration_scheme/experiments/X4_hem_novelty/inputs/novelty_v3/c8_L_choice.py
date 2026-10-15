"""C8: on the 1-D nonlinear mirror, vary the choice of L in the Hermite scheme (exact phi weights):
   'n'    : L = J(u_n)                         (locked scheme)
   'mid'  : L = J((u_n + u_pred)/2), u_pred = 2u_n - u_{n-1}   (one extra Jacobian evaluation, no extra solve)
   'pred' : L = J(u_pred)
   'half' : L = 0.5 J(u_n)                     (deliberately wrong: tests order-independence of L)
   'zero' : L = 0                              (Enright's method with all stiffness in N)
Also the acoustic max-root table for the paper."""
import numpy as np, math
from scipy.integrate import solve_ivp
from common import *
import c6_nonlinear_1d as m

def run_L(mode, h, T, uref_fn):
    n = int(round(T / h))
    us = [uref_fn(0.0), uref_fn(h)]
    for i in range(1, n):
        un = us[-1]; um = us[-2]
        if mode == 'n': Lm = m.Lmat(un)
        elif mode == 'pred': Lm = m.Lmat(2 * un - um)
        elif mode == 'mid': Lm = m.Lmat(0.5 * (un + 2 * un - um))
        elif mode == 'half': Lm = 0.5 * m.Lmat(un)
        elif mode == 'zero': Lm = np.zeros((m.M, m.M))
        X = h * Lm
        Nf = lambda v: m.f(v) - Lm @ v
        Ndf = lambda v: m.jac(v) @ m.f(v) - Lm @ m.f(v)
        W = m.weights_exact(X)
        rhs = W['exp'] @ un + h * (W['W_0'] @ Nf(un) + W['W_m1'] @ Nf(um))
        G = lambda v: v - h * (W['W_1'] @ Nf(v)) - h * h * (W['W_d'] @ Ndf(v)) - rhs
        unew, its = m.newton(G, un)
        us.append(unew)
    return us[-1]

if __name__ == '__main__':
    u0 = 1.0 + 0.5 * np.sin(m.xg); T = 0.4
    sol = solve_ivp(lambda t, u: m.f(u), (0, T), u0, method='Radau', rtol=1e-11, atol=1e-13, dense_output=True)
    uref = lambda t: sol.sol(t); uT = uref(T)
    lam = np.abs(np.linalg.eigvals(m.Lmat(u0))).max()
    modes = ['n', 'mid', 'pred', 'half', 'zero']
    print(" h       h|lam|   " + "   ".join("%-18s" % md for md in modes))
    prev = None
    for h in [0.1, 0.05, 0.025, 0.0125]:
        errs = []
        for md in modes:
            try: e = np.linalg.norm(run_L(md, h, T, uref) - uT) / np.linalg.norm(uT)
            except Exception: e = float('nan')
            errs.append(e)
        if prev:
            print(" %-7.4f %-7.1f  " % (h, h * lam) + "   ".join("%.3e (%5.2f)" % (e, math.log2(p / e) if e > 0 else float('nan')) for p, e in zip(prev, errs)))
        else:
            print(" %-7.4f %-7.1f  " % (h, h * lam) + "   ".join("%.3e (     )" % e for e in errs))
        prev = errs

    print("\nAcoustic axis z_N = i y, z_L = 0: max |zeta| over both roots (two-step scheme) vs BDF2 and trapezoidal:")
    num = numerators()
    def maxroot(zL, zN):
        E = pev(E_C, zL); P = pev(num['P'], zL); W1 = pev(num['W1'], zL); W0 = pev(num['W0'], zL); Wm = pev(num['Wm'], zL); Wd = pev(num['Wd'], zL)
        a = E - zN * W1 - zN * (zL + zN) * Wd; b = -(P + zN * W0); c = -zN * Wm
        d = np.sqrt(b * b - 4 * a * c + 0j); return max(abs((-b + d) / (2 * a)), abs((-b - d) / (2 * a)))
    ys = [0.1, 0.5, 1, 2, 3, 5, 10, 20, 50, 100]
    print("  y        : " + " ".join("%7.3g" % y for y in ys))
    for zL in [0.0, -1.0, -10.0]:
        print("  HEM z_L=%-4.0f: " % zL + " ".join("%7.3f" % maxroot(zL, 1j * y) for y in ys))
    print("  BDF2        : " + " ".join("%7.3f" % abs(np.roots([1 - 2j * y / 3, -4 / 3, 1 / 3])).max() for y in ys))
    print("  trapezoidal : " + " ".join("%7.3f" % 1.0 for y in ys))
    print("  SDIRK2(L-st): " + " ".join("%7.3f" % abs((1 + (1 - 2 * g) * 1j * y) / (1 - g * 1j * y) ** 2) for y in ys for g in [1 - 1 / math.sqrt(2)]))
