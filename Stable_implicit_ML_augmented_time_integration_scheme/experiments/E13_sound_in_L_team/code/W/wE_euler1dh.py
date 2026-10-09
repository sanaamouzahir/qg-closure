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


# =====================================================================================================================
# E13 PART_E extension (added to the copy; base/euler1d.py untouched): energy-row heat conduction d/dt E += div(kappa grad T)
#   kappa = kap0 T^3 at faces, face T by CENTRAL4 interpolation (lac1d.face_T), clamp face T <= 0 -> CLAMP (JAX-Fluids
#   precision eps, as e6_core.ScalarAny), 4th-order face gradient (lac1d.grad4), FV difference:
#   H(T)_i = [F_{i+1/2} - F_{i-1/2}]/dx,  F = kf * grad4(T)  ==  lac1d.Lk(kf, T, dx)   (the production heat stencil)
#   T = p/(rho R) = (E - m^2/(2 rho)) / (rho c_v).
# Exact heat Jacobian (3 fields -> E row only):
#   dT = [dE - (m/rho) dm + (m^2/(2 rho^2)) drho]/(rho c_v) - T drho/rho
#   dH = Lk(kf, dT) + D_face[ dkf * grad4(T) ],  dkf = kappa'(Tf) face_T(dT)   (0 where the clamp is active)
CLAMP = 2.220446049250313e-16


def face_T(T):
    return (-np.roll(T, 1) + 9.0 * T + 9.0 * np.roll(T, -1) - np.roll(T, -2)) / 16.0


def grad4(v, dx):
    return (np.roll(v, 1) - 27.0 * v + 27.0 * np.roll(v, -1) - np.roll(v, -2)) / (24.0 * dx)


def Lk(kf, v, dx):
    fl = kf * grad4(v, dx)
    return (fl - np.roll(fl, 1)) / dx


def temperature(U):
    rho = U[0]
    return (U[2] - 0.5 * U[1] * U[1] / rho) / (rho * CV)


def kfaces(T, kap0):
    tf = face_T(T)
    act = tf > 0.0
    tf = np.where(act, tf, CLAMP)
    return kap0 * tf ** 3, act, tf


def heat_term(U, dx, kap0):
    if kap0 == 0.0:
        return np.zeros_like(U[0])
    T = temperature(U)
    kf, _, _ = kfaces(T, kap0)
    return Lk(kf, T, dx)


def f_full(U, dx, kap0, recon=weno5z_left):
    out = f_euler(U, dx, recon)
    if kap0 != 0.0:
        out[2] = out[2] + heat_term(U, dx, kap0)
    return out


def f_euler_noheat(U, dx, recon=weno5z_left):
    return f_euler(U, dx, recon)


def dT_of(U, v):
    rho, m, E = U
    T = temperature(U)
    return (v[2] - (m / rho) * v[1] + 0.5 * (m / rho) ** 2 * v[0]) / (rho * CV) - T * v[0] / rho


class HeatJac:
    """Exact heat Jacobian at the state U (rebuilt per step).  apply(v) -> (3, N) with only the E row nonzero.
    LEE(w) = (J_heat [0, 0, w])_E (exact energy-row block, incl. the kappa' part).  Counters n, nEE."""

    def __init__(self, U, dx, kap0):
        self.U, self.dx, self.kap0 = U, dx, kap0
        self.rho = U[0]
        self.T = temperature(U)
        self.kf, self.act, self.tf = kfaces(self.T, kap0)
        self.dkf = np.where(self.act, 3.0 * kap0 * self.tf ** 2, 0.0)
        self.gT = grad4(self.T, dx)
        self.Dcv = self.rho * CV
        self.n = 0
        self.nEE = 0

    def dH(self, dT):
        fl = self.kf * grad4(dT, self.dx) + self.dkf * face_T(dT) * self.gT
        return (fl - np.roll(fl, 1)) / self.dx

    def apply(self, v):
        self.n += 1
        out = np.zeros_like(v)
        if self.kap0 != 0.0:
            out[2] = self.dH(dT_of(self.U, v))
        return out

    def LEE(self, w):
        self.nEE += 1
        if self.kap0 == 0.0:
            return np.zeros_like(w)
        return self.dH(w / self.Dcv)

    def coupling(self, b):
        """(L [b_rho, b_m, 0])_E (the right side of the energy-row reduction, exact family)."""
        self.nEE += 1
        v = b.copy(); v[2] = 0.0
        if self.kap0 == 0.0:
            return np.zeros_like(b[0])
        return self.dH(dT_of(self.U, v))


def rk3_full(U, dt, dx, kap0):
    """SSP-RK3 on the full f (flow + heat)."""
    u1 = U + dt * f_full(U, dx, kap0)
    u2 = 0.75 * U + 0.25 * (u1 + dt * f_full(u1, dx, kap0))
    return U / 3.0 + 2.0 / 3.0 * (u2 + dt * f_full(u2, dx, kap0))
