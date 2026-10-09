"""E13 PART_E test problems (1D periodic [0, 1), N cells, gamma = 5/3, R = 0.6, kappa = kap0 T^3).
h_RK3 = min(h_ac, h_heat):  h_ac = 0.9 dx / max(|u| + c)  (the synthetic-wave convention of E11 0.4);
                            h_heat = 0.9 * 2.51 / |lambda_heat|max  (E11 hot-conduction-bump convention), lambda_heat =
                            the largest-modulus eigenvalue of the exact energy-row heat block L_EE at the initial state.
  wave   : sound wave at rest with uniform heat: rho = 1, p = 0.6 (c = 1, T = 1), right-going acoustic eigenvector,
           amplitude 1e-4, 16 cells per wavelength; kap0 chosen so that h_ac / h_heat = HEAT_RATIO (30).
  heater : T = 1e-3 + 0.5 exp(-((x-0.5)/0.08)^2), p = 6e-4, u = 0, kap0 = 0.216 (digest A2), plus a small right-going
           acoustic perturbation dp = 1e-3 p0 cos(2 pi 4 x) (local simple-wave eigenvector).
  spot   : entropy spot rho = 1 + 0.2 exp(-((x-0.5)/0.05)^2), u = 0.3, p = 0.6 (Mach 0.3 at rho = 1), kap0 such that
           h_ac / h_heat = HEAT_RATIO.
  pulse  : smooth pressure pulse rho = 1, u = 0, p = 0.6 (1 + 0.5 exp(-((x-0.5)/0.05)^2)), kap0 such that
           h_ac / h_heat = HEAT_RATIO."""
import numpy as np

import wE_euler1dh as EH

import os
HEAT_RATIO = float(os.environ.get("E13_HEAT_RATIO", "30"))
GAM, R, CV = EH.GAM, EH.RGAS, EH.CV


def heat_lmax(U, dx, kap0):
    hj = EH.HeatJac(U, dx, kap0)
    N = U.shape[1]
    Mx = np.zeros((N, N))
    for j in range(N):
        e = np.zeros(N); e[j] = 1.0
        Mx[:, j] = hj.LEE(e)
    return float(np.max(np.abs(np.linalg.eigvals(Mx))))


def smax(U):
    rho, u, p = EH.prim(U)
    return float(np.max(np.abs(u) + np.sqrt(GAM * p / rho)))


def steps(U, dx, kap0):
    h_ac = 0.9 * dx / smax(U)
    lm = heat_lmax(U, dx, kap0) if kap0 > 0 else 0.0
    h_heat = 0.9 * 2.51 / lm if lm > 0 else np.inf
    return h_ac, h_heat, min(h_ac, h_heat), lm


def _base(name, N):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    d = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
    if name == "wave":
        k = 2 * np.pi * (N // 16)
        ph = np.cos(k * x)
        a, c0 = 1e-4, 1.0
        U = EH.cons(1.0 + a * ph, a * c0 * ph, 0.6 + a * c0 * c0 * ph)
        Ubg = EH.cons(np.ones(N), 0 * x, 0.6 * np.ones(N))
        kap0 = None
    elif name == "heater":
        T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
        p0 = 6e-4
        rho = p0 / (R * T)
        c = np.sqrt(GAM * p0 / rho)
        dp = 1e-3 * p0 * np.cos(2 * np.pi * 4 * x)
        U = EH.cons(rho + dp / c ** 2, dp / (rho * c), p0 + dp)
        Ubg = EH.cons(rho, 0 * x, p0 * np.ones(N))
        kap0 = 0.216
    elif name == "spot":
        U = EH.cons(1 + 0.2 * np.exp(-(d / 0.05) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N))
        Ubg = EH.cons(np.ones(N), 0.3 * np.ones(N), 0.6 * np.ones(N))
        kap0 = None
    elif name == "pulse":
        U = EH.cons(np.ones(N), 0 * x, 0.6 * (1 + 0.5 * np.exp(-(d / 0.05) ** 2)))
        Ubg = EH.cons(np.ones(N), 0 * x, 0.6 * np.ones(N))
        kap0 = None
    else:
        raise ValueError(name)
    return U, Ubg, kap0, dx


def build(name, N=128):
    U, Ubg, kap0, dx = _base(name, N)
    if kap0 is None:                              # choose kap0 so that h_ac / h_heat = HEAT_RATIO (lambda linear in kap0)
        lm1 = heat_lmax(U, dx, 1.0)
        h_ac = 0.9 * dx / smax(U)
        kap0 = 0.9 * 2.51 * HEAT_RATIO / (h_ac * lm1)
    h_ac, h_heat, h_rk3, lm = steps(U, dx, kap0)
    return {"name": name, "N": N, "dx": dx, "U0": U, "Ubg": Ubg, "kap0": float(kap0), "h_ac": h_ac, "h_heat": h_heat,
            "h_rk3": h_rk3, "lambda_heat_max": lm, "smax": smax(U)}


def rel_err(u, uref):
    """sqrt(mean over the 3 fields of |u_f - uref_f|^2 / |uref_f - mean(uref_f)|^2); population: all N cells."""
    num = np.sum((u - uref) ** 2, axis=1)
    den = np.sum((uref - uref.mean(axis=1, keepdims=True)) ** 2, axis=1)
    den = np.where(den > 0, den, 1.0)
    return float(np.sqrt(np.mean(num / den)))
