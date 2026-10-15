#!/usr/bin/env python3
"""
c11: sum-stability (Theorem D) — set-up and numerical re-verification in the s = z_L + z_N formulation.

Test problem: u' = lam_L u + lam_N u,  N(u) = lam_N u,  Ndot = lam_N (lam_L + lam_N) u.
x = z_L = h lam_L,  z_N = h lam_N,  s = x + z_N.
Characteristic polynomial (two-step member):
    [E - z_N EW1 - z_N s EWd] zeta^2 - [P + z_N EW0] zeta - z_N EWm = 0.
Boundary locus zeta = e^{i theta}: quadratic in s,
    alpha s^2 + beta s + gamma = 0,
    alpha = -EWd zeta^2, beta = x EWd zeta^2 - EW1 zeta^2 - EW0 zeta - EWm,
    gamma = (zeta - 1) [ (E + x EW1) zeta - x EWm ]       (uses exactness on constants).
Claim: every root s has Re s >= 0, with equality only at theta = 0 (s = 0).
"""
import numpy as np
from hem_coefficients import two_step, E_LOCKED, E_DEG3

def pev(c, x):
    return sum(ci * x**i for i, ci in enumerate(c))

def locus_roots(E, num, x, theta):
    z = np.exp(1j*theta)
    Ev, P, W1, W0, Wm, Wd = (pev(E, x), pev(num['P'], x), pev(num['EW1'], x), pev(num['EW0'], x),
                             pev(num['EWm'], x), pev(num['EWd'], x))
    alpha = -Wd*z**2
    beta = x*Wd*z**2 - W1*z**2 - W0*z - Wm
    gamma = (z-1)*((Ev + x*W1)*z - x*Wm)
    # check gamma against the direct form
    gamma2 = Ev*z**2 - P*z + x*(W1*z**2 + W0*z + Wm)
    assert abs(gamma-gamma2) < 1e-7*(1+abs(gamma2)+abs(Ev)+abs(P)), (gamma, gamma2)
    return np.roots([alpha, beta, gamma])

def amp_roots(E, num, x, zN):
    s = x + zN
    Ev, P, W1, W0, Wm, Wd = (pev(E, x), pev(num['P'], x), pev(num['EW1'], x), pev(num['EW0'], x),
                             pev(num['EWm'], x), pev(num['EWd'], x))
    a = Ev - zN*W1 - zN*s*Wd
    b = -(P + zN*W0)
    c = -zN*Wm
    return np.roots([a, b, c])

if __name__ == '__main__':
    for name, E in [('deg5 locked', E_LOCKED), ('deg3', E_DEG3)]:
        num = two_step(E)
        print(f"=== {name} ===")
        th = np.linspace(0, 2*np.pi, 20001)[1:-1]
        worst = []
        for x in [0.0, -0.01, -0.1, -0.5, -1, -2, -5, -10, -30, -100, -300, -1000, -1e4]:
            mins = []
            for t in th:
                r = locus_roots(E, num, x, t)
                mins.append(r.real.min())
            mins = np.array(mins)
            i = mins.argmin()
            print(f"x={x:9.3g}: min Re s on locus = {mins.min():+.3e} at theta={th[i]:.4f};  Re s at theta=1e-3: {locus_roots(E,num,x,1e-3).real}")
        # direct check of the amplification roots in the half-plane Re s <= 0
        bad = 0; maxabs = 0
        rng = np.random.default_rng(0)
        for x in [0.0, -0.3, -3, -30, -300, -3000]:
            for _ in range(4000):
                s = -rng.exponential(5.0) * rng.choice([0.01, 1, 100]) + 1j*rng.normal(0, 20)
                r = amp_roots(E, num, x, s - x)
                m = np.abs(r).max(); maxabs = max(maxabs, m)
                if m > 1 + 1e-9: bad += 1
        print(f"random check Re s<0: violations {bad}, max |zeta| = {maxabs:.12f}")
