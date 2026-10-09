"""E8 step formulas, backend-agnostic (numpy or jax arrays; no jax import), so the algebra is tested on the laptop
(e8_localcheck.py) with exactly the code the GPU step runs.  x = dt L; polynomial numerators applied by Horner, never
divided by E.  Weights: e8_weights (E, P, EW_{n+1}, EW_n, EW_{n-1} today's; EW_d option B).

Scheme (spec/SPEC.md):
  E u_{n+1} - dt (EW_{n+1}) N(u_{n+1}) - dt^2 (EW_d) Ndot(u_{n+1}) = P u_n + dt (EW_n) N_n + dt (EW_{n-1}) N_{n-1}
  N(u) = f(u) - L u,  Ndot(u) = (f(u + e f(u)) - f(u))/e - L f(u),  e = 1e-7 (1 + |u|_2) / |f(u)|_2,  NO top rung.
Code sign convention (as E6/E7): Gc(u) = F - Lhs(u) = -(left side - right side) = -G_spec; |Gc| = |G_spec|; the chord
step solves A d = Gc and sets u <- u + d (Newton direction for G_spec = 0).
"""
import e8_weights as W

C1440 = 7.0 / 1440.0


def horner(L, vecs, dt):
    """sum_k X^k vecs[k], X = dt L (len(vecs) - 1 applications of L)."""
    acc = vecs[-1]
    for v in vecs[-2::-1]:
        acc = v + dt * L(acc)
    return acc


def _c(cs, k):
    return cs[k] if k < len(cs) else 0.0


def F8(L, dt, un, Nn, Nn1):
    """Right side F = P u_n + dt (EW_n) N_n + dt (EW_{n-1}) N_{n-1}; one Horner pass (deg P = 4: 4 L)."""
    return horner(L, [_c(W.PCO, k) * un + dt * _c(W.WN, k) * Nn + dt * _c(W.WNM1, k) * Nn1 for k in range(5)], dt)


def Lhs8(L, dt, u, Nu, Ndu):
    """Left side E u - dt (EW_{n+1}) N(u) - dt^2 (EW_d) Ndot(u); one Horner pass (deg E = 5: 5 L)."""
    return horner(L, [_c(W.ECO, k) * u - dt * _c(W.WNP1, k) * Nu - dt ** 2 * _c(W.WD, k) * Ndu for k in range(6)], dt)


def NNd(L, u, fu, Jfu):
    """N(u) = f(u) - L u and Ndot(u) = (J f)(u) - L f(u), with Jfu = the FD product (f(u + e f(u)) - f(u))/e."""
    return fu - L(u), Jfu - L(fu)


def A8(L, dt, v, Jv, JJv):
    """Chord matrix frozen at u_n (spec): A v = E v - dt (EW_{n+1})(J_n v - L v) - dt^2 (EW_d)(J_n - L) J_n v,
    f'' dropped; Jv = J_n v, JJv = J_n (J_n v) (both FD products at u_n).  One Horner pass (5 L) + L v + L (J_n v)."""
    h1 = Jv - L(v)
    h2 = JJv - L(Jv)
    return horner(L, [_c(W.ECO, k) * v - dt * _c(W.WNP1, k) * h1 - dt ** 2 * _c(W.WD, k) * h2 for k in range(6)], dt)


def eest2_vec(dt, N1, Nd1, Nn, Nn1, Nn2=None, Ndn=None):
    """Arm S2 error estimate vector e = (7/1440) dt^5 N^(4), the dropped Hermite-cubic quadrature term, with dt^4 N^(4)
    = 24 x the 4th (confluent) divided difference in s = (t - t_{n+1})/dt of the stored data (all N with the step's L):
      steps >= 2 (nodes s = 0, 0, -1, -2, -3; data N_{n+1}, dt Ndot_{n+1}, N_n, N_{n-1}, N_{n-2}):
        dt^4 N^(4) = 4 dt Ndot_{n+1} - (22/3) N_{n+1} + 12 N_n - 6 N_{n-1} + (4/3) N_{n-2}
      step 1 (no N_{n-2} in the start history; nodes s = 0, 0, -1, -1, -2; data N_{n+1}, dt Ndot_{n+1}, N_n,
              dt Ndot_n, N_{n-1}; Ndot_n from the start history):
        dt^4 N^(4) = 12 dt Ndot_{n+1} - 30 N_{n+1} + 24 N_n + 24 dt Ndot_n + 6 N_{n-1}
    Both are exact on quartics in t (e8_localcheck.py).  Returns (vector, kind)."""
    if Nn2 is not None:
        d4 = 4.0 * dt * Nd1 - (22.0 / 3.0) * N1 + 12.0 * Nn - 6.0 * Nn1 + (4.0 / 3.0) * Nn2
        kind = "S2: nodes 0,0,-1,-2,-3 (N_{n+1}, Ndot_{n+1}, N_n, N_{n-1}, N_{n-2})"
    else:
        assert Ndn is not None, "step-1 estimate needs Ndot_n"
        d4 = 12.0 * dt * Nd1 - 30.0 * N1 + 24.0 * Nn + 24.0 * dt * Ndn + 6.0 * Nn1
        kind = "S2-step1: nodes 0,0,-1,-1,-2 (N_{n+1}, Ndot_{n+1}, N_n, Ndot_n, N_{n-1})"
    return (C1440 * dt) * d4, kind


def _pv(cs, z):
    acc = 0.0 * z + cs[-1]
    for c in cs[-2::-1]:
        acc = acc * z + c
    return acc


def scalar_roots(zL, zN):
    """Scalar model of the E8 step (E7b report section 0, chord converged): u' = (lamL + lamN) u, z = dt lam;
    u_{n+1} = a u_n + b u_{n-1}, a = (P + (EW_n) zN)/D, b = (EW_{n-1}) zN / D, D = E - (EW_{n+1}) zN - (EW_d) zN (zL + zN).
    Returns the two roots of xi^2 - a xi - b (numpy, vectorised); rho = max |root|."""
    import numpy as np
    zL = np.asarray(zL, dtype=complex)
    zN = np.asarray(zN, dtype=complex)
    D = _pv(W.ECO, zL) - _pv(W.WNP1, zL) * zN - _pv(W.WD, zL) * zN * (zL + zN)
    a = (_pv(W.PCO, zL) + _pv(W.WN, zL) * zN) / D
    b = _pv(W.WNM1, zL) * zN / D
    disc = np.sqrt(a * a + 4.0 * b)
    return 0.5 * (a + disc), 0.5 * (a - disc)
