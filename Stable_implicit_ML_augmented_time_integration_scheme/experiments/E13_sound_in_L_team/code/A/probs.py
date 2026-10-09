"""E13 PART_A: smooth 1D test problems for the order study, and their reference solutions.

Problems (periodic, unit domain, gas gamma = 5/3, rho0 = 1, p0 = 0.6, c0 = 1):
  wave    : right-going sound wave, amplitude 1e-2, 2 wavelengths on N = 64 (32 cells/lambda), base h = 0.5 dx/c
            (as E9 part G)
  wave6   : the same at 6 cells/lambda: 10 wavelengths on N = 60, amplitude 1e-2, base h = 0.5 dx/c
  spot    : entropy spot rho = 1 + 0.2 exp(-(d/0.05)^2), Mach 0.3, N = 128, base h = 0.125 dx/U (as E9 part G)
  spot03  : the same, width 0.03
  spot02  : the same, width 0.02
  ppulse  : pressure pulse at rest, p = 0.6 (1 + 0.1 exp(-(d/0.03)^2)), rho isentropic, N = 128, base h = 0.5 dx/c
dt = M h, end time T = 64 h for every M.
Reference: SSP-RK3 with full WENO5-Z at acoustic-or-convective CFL 0.02 and 0.01 (and 0.005), Richardson-combined
(8 u_{c/2} - u_c)/7 (4th order in the RK3 step); its own error is estimated by the difference of the two Richardson
values (0.02/0.01 vs 0.01/0.005).  An independent check (DOP853, rtol 1e-13) is in refcheck.py."""
import numpy as np

import remedies as R

EU = R.EU
GAMG = EU.GAM


def setup(prob):
    if prob in ("wave", "wave6"):
        N, nw = (64, 2) if prob == "wave" else (60, 10)
        dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        a = 1e-2
        ph = np.cos(2 * np.pi * nw * x)
        u0 = EU.cons(1 + a * ph, a * ph, 0.6 + a * ph)
        ubg = EU.cons(np.ones(N), 0 * x, 0.6 * np.ones(N))
        smax, h = 1.0 + 2 * a, 0.5 * dx
    elif prob.startswith("spot"):
        wid = {"spot": 0.05, "spot03": 0.03, "spot02": 0.02}[prob]
        N = 128; dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        dd = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
        u0 = EU.cons(1 + 0.2 * np.exp(-(dd / wid) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N))
        ubg = EU.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
        smax, h = 1.3 * 1.2, 0.125 * dx / 0.3
    elif prob == "ppulse":
        N = 128; dx = 1.0 / N
        x = (np.arange(N) + 0.5) * dx
        dd = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
        p = 0.6 * (1 + 0.1 * np.exp(-(dd / 0.03) ** 2))
        rho = (p / 0.6) ** (1.0 / GAMG)
        u0 = EU.cons(rho, 0 * x, p)
        ubg = EU.cons(np.ones(N), 0 * x, 0.6 * np.ones(N))
        smax, h = 1.1, 0.5 * dx
    else:
        raise ValueError(prob)
    return dict(N=N, dx=dx, u0=u0, ubg=ubg, smax=smax, h=h, T=64 * h)


def rk3_to(u, T, dx, smax, cfl):
    n = int(np.ceil(T / (cfl * dx / smax)))
    hh = T / n
    for _ in range(n):
        u = EU.rk3(u, hh, dx)
    return u


def ref_to(u, T, dx, smax, cfls=(0.02, 0.01, 0.005)):
    """Richardson RK3 reference from u over T; returns (best, self-error estimate (abs, 2-norm))."""
    if T == 0:
        return u.copy(), 0.0
    us = [rk3_to(u.copy(), T, dx, smax, c) for c in cfls]
    r1 = (8 * us[1] - us[0]) / 7.0
    r2 = (8 * us[2] - us[1]) / 7.0
    return r2, float(np.linalg.norm(r2 - r1))
