"""1D Euler right-hand side f(U) for the E9 part-C prototype (numpy, float64).

DEVIATION (declared): the lane's f is JAX-Fluids (WENO5-Z, CHAR-PRIMITIVE reconstruction, HLLC with EINFELDT signal
speeds, NASA positivity limiter, CENTRAL4 dissipative fluxes; setup/*/numerical_setup.json).  JAX is not installed on
the laptop, so that f cannot be imported.  This module is a numpy mirror of the convective part:
  - WENO5-Z (Borges et al. 2008, q = 1, eps = 1e-40) on characteristic variables of the PRIMITIVE state (rho, u, p),
    eigenvectors at each face from the arithmetic mean of the two neighbouring cells' primitives;
  - HLLC (Toro) with Einfeldt signal speeds (Roe averages + eta_2 correction);
  - no positivity limiter (all tests are smooth, small amplitude), no viscosity, no heat flux in f (kappa = 0 in C4).
Conserved U = (rho, m, E), periodic, f = -(F_{i+1/2} - F_{i-1/2})/dx.
Gas: gamma = 5/3, R = 0.6 (the lane's heater gas)."""
import numpy as np

GAM = 1.6666666666666667
RGAS = 0.6
CV = RGAS / (GAM - 1.0)
EPS_W = 1e-40


def prim(U):
    rho = U[0]
    u = U[1] / rho
    p = (GAM - 1.0) * (U[2] - 0.5 * rho * u * u)
    return rho, u, p


def cons(rho, u, p):
    return np.stack([rho, rho * u, p / (GAM - 1.0) + 0.5 * rho * u * u])


def weno5z_left(v0, v1, v2, v3, v4):
    """Left-biased value at i+1/2 from v_{i-2..i+2} = (v0..v4)."""
    q0 = (2 * v0 - 7 * v1 + 11 * v2) / 6.0
    q1 = (-v1 + 5 * v2 + 2 * v3) / 6.0
    q2 = (2 * v2 + 5 * v3 - v4) / 6.0
    b0 = 13.0 / 12.0 * (v0 - 2 * v1 + v2) ** 2 + 0.25 * (v0 - 4 * v1 + 3 * v2) ** 2
    b1 = 13.0 / 12.0 * (v1 - 2 * v2 + v3) ** 2 + 0.25 * (v1 - v3) ** 2
    b2 = 13.0 / 12.0 * (v2 - 2 * v3 + v4) ** 2 + 0.25 * (3 * v2 - 4 * v3 + v4) ** 2
    t5 = np.abs(b0 - b2)
    a0 = 0.1 * (1.0 + t5 / (b0 + EPS_W))
    a1 = 0.6 * (1.0 + t5 / (b1 + EPS_W))
    a2 = 0.3 * (1.0 + t5 / (b2 + EPS_W))
    s = a0 + a1 + a2
    return (a0 * q0 + a1 * q1 + a2 * q2) / s


def linear5_left(v0, v1, v2, v3, v4):
    """The linear (optimal-weight) limit of WENO5: 5th-order upwind-biased value at i+1/2."""
    return (2 * v0 - 13 * v1 + 47 * v2 + 27 * v3 - 3 * v4) / 60.0


def _eig(rho, u, p):
    c = np.sqrt(GAM * p / rho)
    # primitive (rho, u, p): A = [[u, rho, 0], [0, u, 1/rho], [0, rho c^2, u]], eigenvalues u - c, u, u + c
    Rm = np.array([[np.ones_like(c), np.ones_like(c), np.ones_like(c)],
                   [-c / rho, np.zeros_like(c), c / rho],
                   [c * c, np.zeros_like(c), c * c]])
    Lm = np.array([[np.zeros_like(c), -rho / (2 * c), 1.0 / (2 * c * c)],
                   [np.ones_like(c), np.zeros_like(c), -1.0 / (c * c)],
                   [np.zeros_like(c), rho / (2 * c), 1.0 / (2 * c * c)]])
    return Lm, Rm


def reconstruct(U, recon=weno5z_left):
    """Left/right primitive states at faces i+1/2 (index i), characteristic-primitive reconstruction."""
    W = np.stack(prim(U))                                     # (3, N)
    Wf = 0.5 * (W + np.roll(W, -1, axis=1))                   # face average state
    Lm, Rm = _eig(Wf[0], Wf[1], Wf[2])                        # (3, 3, N)
    sh = {k: np.roll(W, -k, axis=1) for k in range(-2, 4)}    # sh[k][:, i] = W[:, i + k]
    ch = {k: np.einsum("abn,bn->an", Lm, sh[k]) for k in sh}
    cl = recon(ch[-2], ch[-1], ch[0], ch[1], ch[2])
    cr = recon(ch[3], ch[2], ch[1], ch[0], ch[-1])
    WL = np.einsum("abn,bn->an", Rm, cl)
    WR = np.einsum("abn,bn->an", Rm, cr)
    return WL, WR


def flux_phys(rho, u, p):
    E = p / (GAM - 1.0) + 0.5 * rho * u * u
    return np.stack([rho * u, rho * u * u + p, u * (E + p)]), E


def hllc(WL, WR):
    rL, uL, pL = WL
    rR, uR, pR = WR
    cL = np.sqrt(GAM * pL / rL)
    cR = np.sqrt(GAM * pR / rR)
    sL, sR = np.sqrt(rL), np.sqrt(rR)
    ub = (sL * uL + sR * uR) / (sL + sR)
    eta2 = 0.5 * sL * sR / (sL + sR) ** 2
    db = np.sqrt((sL * cL * cL + sR * cR * cR) / (sL + sR) + eta2 * (uR - uL) ** 2)
    SL = np.minimum(uL - cL, ub - db)
    SR = np.maximum(uR + cR, ub + db)
    FL, EL = flux_phys(rL, uL, pL)
    FR, ER = flux_phys(rR, uR, pR)
    Ss = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))

    def ustar(r, u, p, E, S):
        f = r * (S - u) / (S - Ss)
        return np.stack([f, f * Ss, f * (E / r + (Ss - u) * (Ss + p / (r * (S - u))))])
    UL = cons(rL, uL, pL)
    UR = cons(rR, uR, pR)
    FsL = FL + SL * (ustar(rL, uL, pL, EL, SL) - UL)
    FsR = FR + SR * (ustar(rR, uR, pR, ER, SR) - UR)
    return np.where(SL >= 0, FL, np.where(Ss >= 0, FsL, np.where(SR > 0, FsR, FR)))


def f_euler(U, dx, recon=weno5z_left):
    WL, WR = reconstruct(U, recon)
    F = hllc(WL, WR)
    return -(F - np.roll(F, 1, axis=1)) / dx


def rk3(U, dt, dx):
    """SSP-RK3 (the lane's integrator) for reference solutions."""
    u1 = U + dt * f_euler(U, dx)
    u2 = 0.75 * U + 0.25 * (u1 + dt * f_euler(u1, dx))
    return U / 3.0 + 2.0 / 3.0 * (u2 + dt * f_euler(u2, dx))
