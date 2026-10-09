"""E7b scalar model of the steps compared (dt = 1; z_L = dt lambda_L real <= 0, z_N = dt lambda_N complex).

Test problem u' = lambda_L u + lambda_N u, f(u) = (lambda_L + lambda_N) u, L u = lambda_L u, so N(u) = z_N u and
Ndot(u) = (J - L) f(u) = z_N (z_L + z_N) u (the FD product is exact for linear f).

Checked scheme (spec E7b): slope at the converged u_{n+1}, no top rung, chord loop converged:
  [E - (EW_{n+1}) z_N - (EW_d) z_N (z_L + z_N)] u_{n+1} = [P + (EW_n) z_N] u_n + (EW_{n-1}) z_N u_{n-1}
  (polynomial numerators EW of E6b's e6_weights.json; only EW_d is swapped between variants).
Exact-weight row: E -> 1, P/E -> e^{z_L}, each EW/E -> the exact psi-weight (e6_weights.exact_weights, 80 digits).
Running version (J9 config a/b = E6b step): SBDF2 predictor, slope Ndot and top rung N4 at u^P, constant top-rung
weight 7/1440 -- imported from E6b's production code e6b_cpu.step (lesson L011: the baseline is the production code).
Also the E6 baseline (AB2 predictor, polynomial top-rung weight) through the same function.
rho = max |xi| over the roots of xi^2 - a xi - b, with u_{n+1} = a u_n + b u_{n-1}.
"""
import os
import sys
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E6B_CODE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E6b_stabilised_step", "code")
sys.path.insert(0, E6B_CODE)
import e6_weights as W      # noqa: E402  (E6b copy; reads/validates e6_weights.json at import)
import e6b_cpu as C         # noqa: E402  (production W3b step; pure numpy)

pv = W.pv
GAMMA = W.GAMMA


def numerators(json_weights):
    """Wd numerator variants from results/e7b_weights.json."""
    return {"refitA": tuple(float(c) for c in json_weights["refit_A_numerator"]),
            "optB": tuple(float(c) for c in json_weights["option_B_numerator"]),
            "runWd": tuple(W.WD)}


@lru_cache(maxsize=None)
def _exact(zL):
    e = W.exact_weights(float(zL))
    return e["Wnp1"], e["Wn"], e["Wnm1"], e["Wd"], e["PE"]


def exact_arrays(zL):
    zL = np.atleast_1d(np.asarray(zL, dtype=float))
    v = np.array([_exact(float(z)) for z in zL.ravel()]).reshape(zL.shape + (5,))
    return [v[..., k] for k in range(5)]


def ab_implicit(zL, zN, wd):
    """a, b of the checked scheme; wd = numerator tuple, or 'exact'."""
    zL = np.asarray(zL, dtype=complex)
    zN = np.asarray(zN, dtype=complex)
    if isinstance(wd, str):
        w1, wn, wm, wdd, pe = exact_arrays(np.real(zL))
        D = 1.0 - w1 * zN - wdd * zN * (zL + zN)
        return (pe + wn * zN) / D, wm * zN / D
    D = pv(W.ECO, zL) - pv(W.WNP1, zL) * zN - pv(wd, zL) * zN * (zL + zN)
    return (pv(W.PCO, zL) + pv(W.WN, zL) * zN) / D, pv(W.WNM1, zL) * zN / D


def ab_running(zL, zN, pred="sbdf2", w4="const"):
    zL = np.asarray(zL, dtype=complex)
    zN = np.asarray(zN, dtype=complex)
    return C.step(zL, zN, 1.0, 0.0, pred, w4), C.step(zL, zN, 0.0, 1.0, pred, w4)


def roots(a, b):
    d = np.sqrt(a * a + 4 * b)
    return 0.5 * (a + d), 0.5 * (a - d)


def rho_ab(a, b):
    r1, r2 = roots(a, b)
    return np.maximum(np.abs(r1), np.abs(r2))


SCHEMES = ("refitA", "optB", "exact", "runWd", "running", "e6base")
LABEL = {"refitA": "checked scheme, refit A (degree-4 W_d numerator)",
         "optB": "checked scheme, option B (degree-3 numerator, x^3 coefficient = gamma^5)",
         "exact": "checked scheme, exact psi-weights",
         "runWd": "checked scheme with today's W_d numerator (no refit)",
         "running": "running version (SBDF2 predictor, slope + top rung at u^P, top-rung weight 7/1440 over E)",
         "e6base": "E6 baseline (AB2 predictor, slope + top rung at u^P, polynomial top-rung weight)"}


def ab(scheme, zL, zN, nums):
    if scheme == "running":
        return ab_running(zL, zN, "sbdf2", "const")
    if scheme == "e6base":
        return ab_running(zL, zN, "ab2", "poly")
    if scheme == "exact":
        return ab_implicit(zL, zN, "exact")
    return ab_implicit(zL, zN, nums[scheme])


def rho(scheme, zL, zN, nums):
    return rho_ab(*ab(scheme, zL, zN, nums))


def weights_over_E(scheme, zL, nums):
    """(W_{n+1}, W_d) as functions of z_L for the inner-operator eigenvalue."""
    zL = np.asarray(zL, dtype=float)
    if scheme == "exact":
        w1, _, _, wd, _ = exact_arrays(zL)
        return w1, wd
    E = pv(W.ECO, zL)
    return pv(W.WNP1, zL) / E, pv(nums[scheme], zL) / E
