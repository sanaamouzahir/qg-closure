"""E9 part C: the linearised acoustic operator L_ac (1D, periodic) and the factor solve by elimination.

State perturbation v = (drho, m, dE), background frozen at u_n, velocity set to zero in the Jacobian:
    d/dt drho = -D m,   d/dt m = -(gamma - 1) D dE,   d/dt dE = -D (h m)
    h = (E_int + p)/rho = gamma p / ((gamma - 1) rho),  c^2 = gamma p / rho = (gamma - 1) h   (E_int: internal energy,
    so the at-rest identity c^2 = (gamma - 1) h holds exactly even when the background moves; see the report)
D = 6th-order central difference (periodic, skew-symmetric):
    (D v)_i = [45 (v_{i+1} - v_{i-1}) - 9 (v_{i+2} - v_{i-2}) + (v_{i+3} - v_{i-3})] / (60 dx)
Heat (energy row only, frozen kappa, the production 'picard' operator mirrored in 1D, cf. e6_core.ScalarAny):
    K y = [F_{i+1/2} - F_{i-1/2}]/dx,  F = kf * grad4(y),  kf = kappa(face_T(T)) with face_T = CENTRAL4 interpolation,
    grad4 = 4th-order face gradient;  production L_EE w = K(w / D_cv), D_cv = rho c_v.
Factor (I - g L) v = r, g = theta dt, L = L_ac + L_heat(E row):
    m  = r_m - g (gamma - 1) D dE
    S dE = r_E - g D (h r_m),   S = I - g^2 (gamma - 1) D h D - g Kterm
    drho = r_rho - g D m
Kterm options:  'sym'  = D_cv^{-1/2} K D_cv^{-1/2}  (coded choice: same spectrum as the production K D_cv^{-1}, equal to
                         it when rho is uniform; S symmetric up to K's own asymmetry)
                'prod' = K D_cv^{-1}             (the production energy-row form; S not symmetric when rho varies)
                None   = no heat."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from euler1d import GAM, RGAS, CV

C6 = (45.0 / 60.0, -9.0 / 60.0, 1.0 / 60.0)


def D6(v, dx):
    out = np.zeros_like(v)
    for k, c in enumerate(C6, start=1):
        out = out + c * (np.roll(v, -k) - np.roll(v, k))
    return out / dx


def D6mat(N, dx):
    rows = []
    M = sp.lil_matrix((N, N))
    for i in range(N):
        for k, c in enumerate(C6, start=1):
            M[i, (i + k) % N] += c / dx
            M[i, (i - k) % N] -= c / dx
    return M.tocsr()


def face_T(T):
    return (-np.roll(T, 1) + 9.0 * T + 9.0 * np.roll(T, -1) - np.roll(T, -2)) / 16.0


def grad4(v, dx):
    return (np.roll(v, 1) - 27.0 * v + 27.0 * np.roll(v, -1) - np.roll(v, -2)) / (24.0 * dx)


def Lk(kf, v, dx):
    fl = kf * grad4(v, dx)
    return (fl - np.roll(fl, 1)) / dx


def Lkmat(kf, N, dx):
    M = np.zeros((N, N))
    for j in range(N):
        e = np.zeros(N)
        e[j] = 1.0
        M[:, j] = Lk(kf, e, dx)
    return sp.csr_matrix(M)


def diagLk(kf, dx):
    return -(27.0 / 24.0) * (kf + np.roll(kf, 1)) / dx ** 2


class Background:
    def __init__(self, rho, u, p, dx, kappa=None):
        self.rho, self.u, self.p, self.dx = rho, u, p, dx
        self.N = rho.size
        self.T = p / (rho * RGAS)
        self.h = GAM * p / ((GAM - 1.0) * rho)
        self.c2 = (GAM - 1.0) * self.h
        self.Dcv = rho * CV
        self.kappa = kappa
        self.kf = None if kappa is None else kappa(np.where(face_T(self.T) <= 0, 2.2e-16, face_T(self.T)))


class Acoustic:
    def __init__(self, bg, heat=None):
        assert heat in (None, "sym", "prod")
        if heat is not None:
            assert bg.kf is not None
        self.bg, self.heat = bg, heat
        dx = bg.dx
        self.dx = dx
        # Jacobi diagonal of S: 1 + g^2 (gamma-1) sum_j D_ij^2 h_j  - g diag(Kterm)
        s = np.zeros(bg.N)
        for k, c in enumerate(C6, start=1):
            s = s + (c / dx) ** 2 * (np.roll(bg.h, -k) + np.roll(bg.h, k))
        self.dAc = (GAM - 1.0) * s                 # diag(-(gamma-1) D h D) >= 0
        if heat is not None:
            self.dK = diagLk(bg.kf, dx) / bg.Dcv   # same for 'sym' and 'prod'
        self.n_D6 = 0
        self.n_Lk = 0

    # ---- operators
    def d6(self, v):
        self.n_D6 += 1
        return D6(v, self.dx)

    def lk(self, v):
        self.n_Lk += 1
        return Lk(self.bg.kf, v, self.dx)

    def kterm(self, e):
        bg = self.bg
        if self.heat == "sym":
            s = np.sqrt(bg.Dcv)
            return self.lk(e / s) / s
        if self.heat == "prod":
            return self.lk(e / bg.Dcv)
        return 0.0 * e

    def L(self, v):
        """L_tot v = L_ac v + heat on the E row (the Kterm in use).  v shape (3, N)."""
        bg = self.bg
        out = np.stack([-self.d6(v[1]), -(GAM - 1.0) * self.d6(v[2]), -self.d6(bg.h * v[1])])
        if self.heat is not None:
            out[2] = out[2] + self.kterm(v[2])
        return out

    def S(self, e, g):
        return e - g * g * (GAM - 1.0) * self.d6(self.bg.h * self.d6(e)) - g * self.kterm(e)

    def Sdiag(self, g):
        d = 1.0 + g * g * self.dAc
        if self.heat is not None:
            d = d - g * self.dK
        return d

    # ---- factor solve
    def cg(self, b, g, tol, maxit=20000, x0=None):
        d = self.Sdiag(g)
        x = np.zeros_like(b) if x0 is None else x0.copy()
        r = b - self.S(x, g) if x0 is not None else b.copy()
        z = r / d
        p = z.copy()
        rz = r @ z
        bn = np.linalg.norm(b)
        its = 0
        hist = []
        if bn == 0:
            return x, 0, 0.0, hist
        while its < maxit and np.linalg.norm(r) > tol * bn:
            q = self.S(p, g)
            al = rz / (p @ q)
            x = x + al * p
            r = r - al * q
            z = r / d
            rz2 = r @ z
            p = z + (rz2 / rz) * p
            rz = rz2
            its += 1
            hist.append(np.linalg.norm(r) / bn)
        return x, its, np.linalg.norm(r) / bn, hist

    def factor_solve(self, r, g, tol=1e-3, scalar="cg"):
        bg = self.bg
        rhsE = r[2] - g * self.d6(bg.h * r[1])
        if scalar == "cg":
            e, its, rel, _ = self.cg(rhsE, g, tol)
        else:   # direct on the scalar (for the 'prod' variant, which is not symmetric)
            e = spla.spsolve(self.Smat(g), rhsE)
            its, rel = None, None
        m = r[1] - g * (GAM - 1.0) * self.d6(e)
        rho = r[0] - g * self.d6(m)
        return np.stack([rho, m, e]), {"cg_its": its, "cg_rel": rel}

    # ---- matrices (verification only)
    def Kmat(self):
        bg = self.bg
        K = Lkmat(bg.kf, bg.N, self.dx)
        if self.heat == "sym":
            s = sp.diags(1.0 / np.sqrt(bg.Dcv))
            return s @ K @ s
        return K @ sp.diags(1.0 / bg.Dcv)

    def Smat(self, g):
        bg = self.bg
        Dm = D6mat(bg.N, self.dx)
        S = sp.identity(bg.N) - g * g * (GAM - 1.0) * (Dm @ sp.diags(bg.h) @ Dm)
        if self.heat is not None:
            S = S - g * self.Kmat()
        return S.tocsr()

    def full_matrix(self, g):
        """(I - g L_tot) as a 3N x 3N sparse block matrix."""
        bg = self.bg
        N = bg.N
        Dm = D6mat(N, self.dx)
        Z = sp.csr_matrix((N, N))
        I = sp.identity(N)
        L = sp.bmat([[Z, -Dm, Z], [Z, Z, -(GAM - 1.0) * Dm], [Z, -Dm @ sp.diags(bg.h),
                                                             self.Kmat() if self.heat is not None else Z]])
        return (sp.identity(3 * N) - g * L).tocsc()
