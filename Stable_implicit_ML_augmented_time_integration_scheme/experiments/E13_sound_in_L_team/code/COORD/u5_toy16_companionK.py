"""E13 COORD: is PART_D's 16^3-toy counter-flow gap (measured 0.964413 vs prediction 0.958895, y = 2, Mach 0.3) the
same missing L(u_n)U term that PART_C found in 1D (U5)?

Builds the exact linear-weight Fourier symbols of the 16^3 toy's x-flux for an x-wave (1D reduction):
  Lax-Friedrichs split F+- = (F +- alpha u)/2, alpha = 1.3 (1 + Mach), componentwise upwind-5 (WENO5-Z linear weights),
  conservative difference; gamma 1.4, rho0 = 1, p0 = 1/1.4 (c = 1), 16 cells per wavelength, dt = y / s6 / N.
L = at-rest acoustic operator with the 6th-order central D (lac1d form, gamma 1.4, h from the background).
K = d/d eps [L(U + eps d) U] (L rebuilt at the state, applied to the moving background): only the energy row,
   -D (m_bg dh), dh = grad_U h . d.
Companion without K = the prediction PART_D used (it used the toy's own FD symbol at amplitude 1e-4 through WENO5-Z);
companion with K = PART_C's extension. Relaxed weights (installed in memory through code/C/c_common.set_weights).
No march; runs in < 2 s.  Output: results/COORD/u5_toy16_companionK.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "C"))
import c_common as C  # noqa: E402  (installs nothing on disk; weights switched in memory)

C.set_weights("relaxed")
W, pm = C.W, C.pm

GAM = 1.4
N, NPER = 16, 16
th = 2 * np.pi / NPER
s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0


def symbols(Mach, dx):
    rho, u, p = 1.0, Mach * 1.0, 1.0 / GAM
    E = p / (GAM - 1) + 0.5 * rho * u * u
    H = (E + p) / rho
    A = np.array([[0, 1, 0],
                  [0.5 * (GAM - 3) * u * u, (3 - GAM) * u, GAM - 1],
                  [u * (0.5 * (GAM - 1) * u * u - H), H - (GAM - 1) * u * u, GAM * u]])
    alpha = 1.3 * (1 + Mach)
    cp = np.array([2, -13, 47, 27, -3]) / 60.0          # v_{i-2..i+2} -> face i+1/2 (left-biased)
    cm = np.array([-3, 27, 47, -13, 2]) / 60.0          # v_{i-1..i+3} -> face i+1/2 (right-biased)
    sp = sum(c * np.exp(1j * j * th) for c, j in zip(cp, range(-2, 3)))
    sm = sum(c * np.exp(1j * j * th) for c, j in zip(cm, range(-1, 4)))
    J = -(1 - np.exp(-1j * th)) / dx * (sp * 0.5 * (A + alpha * np.eye(3)) + sm * 0.5 * (A - alpha * np.eye(3)))
    h = GAM * p / ((GAM - 1) * rho)
    Dk = 1j * s6 / dx
    Lh = -Dk * np.array([[0, 1, 0], [0, 0, GAM - 1], [0, h, 0]], complex)
    m = rho * u
    dh = GAM * np.array([-E / rho ** 2 + m * m / rho ** 3, -m / rho ** 2, 1.0 / rho])
    K = np.zeros((3, 3), complex)
    K[2, :] = -Dk * m * dh
    return J, Lh, K, A


def companion(J, Lh, dt, K=None):
    X, ZN, ZJ = dt * Lh, dt * (J - Lh), dt * J
    lhs = pm(W.ECO, X) - pm(W.WNP1, X) @ ZN - pm(W.WD, X) @ ZN @ ZJ
    rhs = pm(W.PCO, X) + pm(W.WN, X) @ ZN
    if K is not None:
        rhs = rhs - pm(list(C.q_poly()), X) @ (dt * K)
    A1 = np.linalg.solve(lhs, rhs)
    A2 = np.linalg.solve(lhs, pm(W.WNM1, X) @ ZN)
    return np.block([[A1, A2], [np.eye(3), np.zeros((3, 3))]])


def wave_mode(Cm, Mach, direction):
    """eigenvalue whose eigenvector best matches the exact linear wave [d_n; d_{n-1}] of the given family"""
    xi, V = np.linalg.eig(Cm)
    rho, u, c = 1.0, Mach, 1.0
    s = u + direction * c
    d = np.array([1.0, s, (1.0 / (GAM - 1) * c * c + 0.5 * u * u) + u * direction * c])  # cons. eigenvector (rho' = 1)
    best, bi = -1, -1
    for i in range(6):
        v = V[:3, i]
        a = abs(np.vdot(v, d)) / (np.linalg.norm(v) * np.linalg.norm(d))
        if a > best:
            best, bi = a, i
    return xi[bi], best, xi


out = {"doc": __doc__, "q_poly": [float(x) for x in C.q_poly()], "cells": {}}
for name, y, Mach, d, measured, pred_D in (("cf_y2", 2.0, 0.3, -1, 0.964413, 0.958895),
                                           ("rest_y2", 2.0, 0.0, 1, None, None)):
    dx = 1.0 / N
    dt = y / s6 / N
    J, Lh, K, A = symbols(Mach, dx)
    xi0, al0, _ = wave_mode(companion(J, Lh, dt), Mach, d)
    xiK, alK, allK = wave_mode(companion(J, Lh, dt, K), Mach, d)
    out["cells"][name] = {"y": y, "Mach": Mach, "dt": dt, "acoustic_CFL": y / s6, "M_hRK3": dt / (0.3 / N / (1 + Mach)),
                          "abs_xi_noK": abs(xi0), "abs_xi_K": abs(xiK), "align_noK": al0, "align_K": alK,
                          "measured_mean_ratio_PART_D": measured, "PART_D_prediction_own_symbol": pred_D,
                          "all_abs_xi_K": sorted([abs(z) for z in allK], reverse=True)}
    print(name, json.dumps(out["cells"][name], indent=None))
os.makedirs(os.path.join(HERE, "..", "..", "results", "COORD"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "..", "..", "results", "COORD", "u5_toy16_companionK.json"), "w"), indent=1)
