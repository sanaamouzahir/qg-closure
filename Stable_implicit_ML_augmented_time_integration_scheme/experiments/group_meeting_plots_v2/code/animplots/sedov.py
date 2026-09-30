"""Exact Sedov–Taylor point-explosion solution (spherical, strong shock, ideal gas), by integrating the similarity ODEs.

Similarity ansatz, with r_s(t) = xi0 (E0 t^2/rho0)^{1/5} and xi = r/r_s(t):
    u = (r/t) U(xi),        rho = rho0 G(xi),        p = rho0 (r/t)^2 P(xi).
Inserting into the Euler equations (mass, momentum, entropy advection) with d xi/dr = xi/r, d xi/dt = -(2/5) xi/t gives
    xi (U - 2/5) G' + xi G U'                      = -3 G U                     (mass)
    xi (U - 2/5) U' + (xi/G) P'                    = U - U^2 - 2P/G              (momentum)
    xi (U - 2/5) (P'/P - gamma G'/G)               = -2 (U - 1)                  (entropy, p/rho^gamma advected)
Strong-shock Rankine–Hugoniot values at xi = 1, with shock speed D = dr_s/dt = (2/5) r_s/t:
    U(1) = 4/(5(gamma+1)),   G(1) = (gamma+1)/(gamma-1),   P(1) = 8/(25(gamma+1)).
The energy integral fixes xi0:  E0 = 4 pi rho0 (r_s^5/t^2) I,  I = int_0^1 (G U^2/2 + P/(gamma-1)) xi^4 dxi,
hence xi0 = (4 pi I)^{-1/5}; the self-test checks xi0 = 1.1517 for gamma = 5/3 and 1.033 for gamma = 7/5.
Normalised profiles used in the collapse figure:
    rho/rho1 = G/G(1),   v/v1 = xi U/U(1),   p/p1 = xi^2 P/P(1),   T/T1 = (p/p1)/(rho/rho1).
"""
import numpy as np


def _rhs(s, y, gamma):
    xi = np.exp(s)
    U, G, P = y
    a = xi * (U - 0.4)
    A = np.array([[xi * G, a, 0.0],
                  [a, 0.0, xi / G],
                  [0.0, -gamma * a / G, a / P]])
    b = np.array([-3.0 * G * U, U - U * U - 2.0 * P / G, -2.0 * (U - 1.0)])
    dy_dxi = np.linalg.solve(A, b)
    return xi * dy_dxi          # d/ds = xi d/dxi


def solve(gamma=5.0 / 3.0, xi_min=1e-3, ds=1e-3):
    """returns xi (ascending), G, U, P on [xi_min, 1] and xi0; fixed-step RK4 in s = ln xi from the shock inward."""
    y = np.array([4.0 / (5.0 * (gamma + 1.0)), (gamma + 1.0) / (gamma - 1.0), 8.0 / (25.0 * (gamma + 1.0))])
    y1 = y.copy()
    n = int(np.ceil(-np.log(xi_min) / ds))
    ds = -(-np.log(xi_min)) / n
    S, Y = [0.0], [y.copy()]
    s = 0.0
    for _ in range(n):
        k1 = _rhs(s, y, gamma); k2 = _rhs(s + ds / 2, y + ds / 2 * k1, gamma)
        k3 = _rhs(s + ds / 2, y + ds / 2 * k2, gamma); k4 = _rhs(s + ds, y + ds * k3, gamma)
        y = y + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4); s += ds
        S.append(s); Y.append(y.copy())
    Y = np.array(Y)[::-1]; xi = np.exp(np.array(S))[::-1]
    U, G, P = Y[:, 0], Y[:, 1], Y[:, 2]
    integrand = (0.5 * G * U ** 2 + P / (gamma - 1.0)) * xi ** 4
    I = np.trapezoid(integrand, xi) if hasattr(np, "trapezoid") else np.trapz(integrand, xi)
    xi0 = (4.0 * np.pi * I) ** (-0.2)
    return dict(xi=xi, G=G, U=U, P=P, xi0=xi0, gamma=gamma, G1=y1[1], U1=y1[0], P1=y1[2])


def normalised_profiles(S, xi_out):
    """rho/rho1, v/v1, p/p1, T/T1 on xi_out (values outside the shock: rho0/rho1, 0, ~0, ~0)."""
    xi, G, U, P = S["xi"], S["G"], S["U"], S["P"]
    rho = np.interp(xi_out, xi, G / S["G1"], left=G[0] / S["G1"], right=(S["gamma"] - 1) / (S["gamma"] + 1))
    v = np.interp(xi_out, xi, xi * U / S["U1"], left=0.0, right=0.0)
    p = np.interp(xi_out, xi, xi ** 2 * P / S["P1"], left=(xi[0] ** 2 * P[0] / S["P1"]), right=np.nan)
    T = p / rho
    out = xi_out > 1
    p[out] = np.nan; T[out] = np.nan
    return rho, v, p, T


def self_test():
    S53 = solve(5.0 / 3.0); S14 = solve(1.4)
    ok = abs(S53["xi0"] - 1.1517) < 2e-3 and abs(S14["xi0"] - 1.033) < 2e-3
    print("xi0(gamma=5/3) = %.4f (1.1517),  xi0(gamma=1.4) = %.4f (1.033)  ->  %s" % (S53["xi0"], S14["xi0"], "ok" if ok else "MISMATCH"))
    return ok


if __name__ == "__main__":
    self_test()
