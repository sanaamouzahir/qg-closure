"""PART_C C6: 3D-portable solvers for the velocity-in-L factor  (I - g L_euler) v = r,  in d = 1 or 2 dimensions
(periodic unit box, N^d cells).  Built to judge 3D portability: everything here is written for general d with
directional operators only (no 1D-only eigen-structure except in the declared directional characteristic solve).

Operator.  Conserved v = (drho, m_1..m_d, dE).  L_euler v = -sum_k D_k (A_k(x) v) + heat on the E row, A_k = the Euler
flux Jacobian in direction k at the local background state, D_k = 6th-order central difference along axis k
(the 1D lac1d stencil).  Heat (optional): the E9 symmetrised frozen-kappa term K_sym e = s^-1 K (s^-1 e),
s = sqrt(rho c_v), K y = sum_k Div_k(kappa(T_face) Grad4_k y) (lac1d stencils per direction); optional kappa' term
K'_sym e = s^-1 sum_k Div_k( kappa'(T_face) Face4_k(e/s) Grad4_k T )  ('heat_kp' backgrounds).

Cost units (one unit = one scalar field, one direction, N^d points):  D6 = 1, heat stencil = 1 per direction,
banded line solve = 2, FFT = 3 per direction.  Pointwise operations are free.  L_euler application = (2+d) d units
(+ d with heat); L_ac application at rest = 3d units (+ d with heat).  Reference = one at-rest elimination factor
(Jacobi-CG to 1e-3) at the same g.  'nL' counts full L_euler applications separately.

Solvers (outer stop ||r - M v|| <= 1e-3 ||r||, Euclidean, conserved variables):
  a20 / afull     FGMRES(20) / FGMRES(no restart, cap 400) + at-rest elimination as preconditioner (E9 option 1)
  adiac           FGMRES(20) + [at-rest acoustic factor (primitive form) after a directional ADI advection solve
                  prod_k (I + g u_k D_k)^-1 per primitive component, banded line solves] (Beam-Warming-type
                  approximate factorisation as a preconditioner; 2D/3D form of PART_C's 1D 'c_af')
  charadi         FGMRES(20) + directional characteristic approximate factorisation prod_k C_k^-1, C_k = I + g A_k^p D_k
                  solved exactly along lines by its local characteristic decomposition (1D-exact; error = cross terms)
  schur_<adv>     FGMRES(30) + physics-based Schur preconditioner (new composition, see part file): primitive
                  variables; pressure from  S_hat p = A (A - g K) p - g^2 sum_k D_k(c^2 D_k p) = A y_p - g div(rho c^2 y_u),
                  A = I + g u.grad (advection kept in the scalar pressure equation), solved by FGMRES(30) to tau_s
                  preconditioned by the at-rest S0 = I - g K - g^2 sum D_k c^2 D_k (Jacobi-CG to tau_0);
                  then u' = A^-1 (y_u - (g/rho) grad p'), (A + g div u) rho' = y_rho - g div(rho u'), each by FGMRES(30) to
                  tau_a preconditioned by <adv> = none | adi (directional line solves) | fft (exact inverse of the
                  mean-velocity advection, FFT).  Exact for uniform flow (all three A's commute) and at rest.
  sne             symmetrised normal-equations CG (PART_C C3, here in d dims): CGLS in the acoustic-energy norm H.
  sneR_lu / sneR_chebM   sne right-preconditioned by a FIXED LINEAR heat factor R = (I - g K)^-1 on the E row:
                  exact sparse LU (stand-in for a fixed number of multigrid V-cycles) / Jacobi-scaled Chebyshev of
                  fixed degree M.  (C3's failed variant used an inner CG = not a linear operator.)
  fftmean         FGMRES(20) + exact inverse of the constant-coefficient factor at the domain-mean state (FFT)."""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import c_common as C

LA, EU, CS = C.LA, C.EU, C.CS
GAM, RGAS, CV = EU.GAM, EU.RGAS, EU.CV
CNT = {"D6": 0, "heat": 0, "band": 0, "fft": 0, "nL": 0}


def reset():
    for k in CNT:
        CNT[k] = 0


def cost():
    return CNT["D6"] + CNT["heat"] + 2 * CNT["band"] + 3 * CNT["fft"]


def s6(theta):
    return (45.0 * np.sin(theta) - 9.0 * np.sin(2 * theta) + np.sin(3 * theta)) / 30.0


def fg(apply, prec, b, restart, tol, maxit):
    sh = b.shape
    x, rec = CS.fgmres(lambda y: apply(y.reshape(sh)).ravel(), lambda y: prec(y.reshape(sh)).ravel(), b.ravel(),
                       restart, tol, maxit)
    return x.reshape(sh), rec


# ------------------------------------------------------------------------------------------------ grid operators
class Grid:
    def __init__(self, d, N):
        self.d, self.N = d, N
        self.shape = (N,) * d
        self.n = N ** d
        self.dx = 1.0 / N
        D1 = LA.D6mat(N, self.dx).tocsr()
        I1 = sp.identity(N, format="csr")
        # 1D face operators (face i+1/2): Grad4, Face4 interpolation, and Div (face -> cell)
        G4 = sp.lil_matrix((N, N)); F4 = sp.lil_matrix((N, N)); Dv = sp.lil_matrix((N, N))
        for i in range(N):
            for off, cg, cf in ((-1, 1.0, -1.0), (0, -27.0, 9.0), (1, 27.0, 9.0), (2, -1.0, -1.0)):
                G4[i, (i + off) % N] += cg / (24.0 * self.dx)
                F4[i, (i + off) % N] += cf / 16.0
            Dv[i, i] += 1.0 / self.dx
            Dv[i, (i - 1) % N] -= 1.0 / self.dx
        self.D, self.G4, self.F4, self.Dv = [], [], [], []
        for k in range(d):
            def kr(M):
                mats = [M if j == k else I1 for j in range(d)]
                out = mats[0]
                for m in mats[1:]:
                    out = sp.kron(out, m, format="csr")
                return out.tocsr()
            self.D.append(kr(D1)); self.G4.append(kr(G4.tocsr())); self.F4.append(kr(F4.tocsr())); self.Dv.append(kr(Dv.tocsr()))
        th = 2 * np.pi * np.fft.fftfreq(N)
        self.sig = s6(th) / self.dx           # D6 symbol / i  (per axis)

    def Dk(self, k, v):
        CNT["D6"] += 1
        return (self.D[k] @ v.ravel()).reshape(self.shape)


class Background:
    """kind: uniform | heater | vortex; Mach; angle (radians, flow direction for uniform/heater); heat: None|'sym'|'kp'."""

    def __init__(self, grid, kind, Mach, heat=None, angle=np.pi / 6):
        self.grid, self.kind, self.Mach, self.heat = grid, kind, Mach, heat
        d, N = grid.d, grid.N
        xs = [(np.arange(N) + 0.5) / N for _ in range(d)]
        X = np.meshgrid(*xs, indexing="ij")
        if kind in ("uniform", "vortex"):
            rho = np.ones(grid.shape); p = 0.6 * np.ones(grid.shape)
        elif kind == "heater":
            r2 = sum((Xk - 0.5) ** 2 for Xk in X)
            T = 1e-3 + 0.5 * np.exp(-r2 / 0.08 ** 2)
            p = 6e-4 * np.ones(grid.shape); rho = p / (RGAS * T)
        else:
            raise ValueError(kind)
        c = np.sqrt(GAM * p / rho)
        U = Mach * c.min()
        if kind == "vortex":
            assert d == 2
            vel = [U * np.sin(2 * np.pi * X[0]) * np.cos(2 * np.pi * X[1]),
                   -U * np.cos(2 * np.pi * X[0]) * np.sin(2 * np.pi * X[1])]
        else:
            dirs = [np.cos(angle), np.sin(angle)] if d == 2 else [1.0]
            vel = [U * dk * np.ones(grid.shape) for dk in dirs]
        self.rho, self.p, self.vel = rho, p, np.array(vel)
        self.c2 = GAM * p / rho
        self.cmax = float(np.sqrt(self.c2).max())
        self.h = GAM * p / ((GAM - 1.0) * rho)
        self.T = p / (rho * RGAS)
        self.Dcv = rho * CV
        self.s = np.sqrt(self.Dcv)
        u2 = (self.vel ** 2).sum(0)
        self.Hent = (p / (GAM - 1.0) + 0.5 * rho * u2 + p) / rho
        nf = 2 + d
        self.nf = nf
        # flux Jacobians A_k (nf, nf, *shape)
        A = np.zeros((d, nf, nf) + grid.shape)
        for k in range(d):
            uk = self.vel[k]
            A[k, 0, 1 + k] = 1.0
            for i in range(d):
                ui = self.vel[i]
                A[k, 1 + i, 0] = -ui * uk + (0.5 * (GAM - 1.0) * u2 if i == k else 0.0)
                for j in range(d):
                    A[k, 1 + i, 1 + j] = (uk if i == j else 0.0) + (ui if j == k else 0.0) - (
                        (GAM - 1.0) * self.vel[j] if i == k else 0.0)
                A[k, 1 + i, nf - 1] = (GAM - 1.0) if i == k else 0.0
            A[k, nf - 1, 0] = uk * (0.5 * (GAM - 1.0) * u2 - self.Hent)
            for j in range(d):
                A[k, nf - 1, 1 + j] = (self.Hent if j == k else 0.0) - (GAM - 1.0) * self.vel[j] * uk
            A[k, nf - 1, nf - 1] = GAM * uk
        self.A = A
        # heat operator (sparse, on the E row), K_sym (+ kappa' term)
        self.K = None
        if heat is not None:
            kap = lambda T: 0.216 * T ** 3
            dkap = lambda T: 3 * 0.216 * T ** 2
            Tv = self.T.ravel()
            Si = sp.diags(1.0 / self.s.ravel())
            K = sp.csr_matrix((grid.n, grid.n))
            for k in range(d):
                Tf = grid.F4[k] @ Tv
                Tf = np.where(Tf <= 0, 2.2e-16, Tf)
                K = K + grid.Dv[k] @ sp.diags(kap(Tf)) @ grid.G4[k]
                if heat == "kp":
                    gT = grid.G4[k] @ Tv
                    K = K + grid.Dv[k] @ sp.diags(dkap(Tf) * gT) @ grid.F4[k]
            self.K = (Si @ K @ Si).tocsr()
            self.Kdiag = self.K.diagonal().reshape(grid.shape)
        self.H, self.Hinv = self._symmetriser()

    def Kmul(self, e):
        CNT["heat"] += self.grid.d
        return (self.K @ e.ravel()).reshape(e.shape)

    def KTmul(self, e):
        CNT["heat"] += self.grid.d
        return (self.K.T @ e.ravel()).reshape(e.shape)

    # ---- L and L^T
    def L(self, v):
        CNT["nL"] += 1
        g, d = self.grid, self.grid.d
        out = np.zeros_like(v)
        for k in range(d):
            Av = np.einsum("ab...,b...->a...", self.A[k], v)
            for a in range(self.nf):
                out[a] -= g.Dk(k, Av[a])
        if self.K is not None:
            out[-1] += self.Kmul(v[-1])
        return out

    def LT(self, w):
        g, d = self.grid, self.grid.d
        out = np.zeros_like(w)
        for k in range(d):
            Dw = np.stack([g.Dk(k, w[a]) for a in range(self.nf)])
            out += np.einsum("ab...,a...->b...", self.A[k], Dw)        # (-D A)^T = A^T D
        if self.K is not None:
            out[-1] += self.KTmul(w[-1])
        return out

    def full_matrix(self, gg):
        g, d, nf = self.grid, self.grid.d, self.nf
        blocks = [[None] * nf for _ in range(nf)]
        for a in range(nf):
            for b in range(nf):
                M = sp.csr_matrix((g.n, g.n))
                for k in range(d):
                    M = M - g.D[k] @ sp.diags(self.A[k, a, b].ravel())
                if a == nf - 1 and b == nf - 1 and self.K is not None:
                    M = M + self.K
                blocks[a][b] = M
        return (sp.identity(nf * g.n) - gg * sp.bmat(blocks)).tocsc()

    # ---- primitive transform W = (rho', u', p')
    def T_(self, w):
        rho, vel = self.rho, self.vel
        d = self.grid.d
        out = np.zeros_like(w)
        out[0] = w[0]
        for i in range(d):
            out[1 + i] = vel[i] * w[0] + rho * w[1 + i]
        out[-1] = 0.5 * (vel ** 2).sum(0) * w[0] + rho * sum(vel[i] * w[1 + i] for i in range(d)) + w[-1] / (GAM - 1.0)
        return out

    def Tinv(self, v):
        rho, vel = self.rho, self.vel
        d = self.grid.d
        out = np.zeros_like(v)
        out[0] = v[0]
        for i in range(d):
            out[1 + i] = (v[1 + i] - vel[i] * v[0]) / rho
        out[-1] = (GAM - 1.0) * (v[-1] - sum(vel[i] * v[1 + i] for i in range(d)) + 0.5 * (vel ** 2).sum(0) * v[0])
        return out

    def _symmetriser(self):
        d, nf = self.grid.d, self.nf
        rho, vel, c2 = self.rho, self.vel, self.c2
        u2 = (vel ** 2).sum(0)
        Q = np.zeros((nf, nf) + self.grid.shape)
        dp = np.zeros((nf,) + self.grid.shape)
        dp[0] = 0.5 * (GAM - 1.0) * u2
        for i in range(d):
            dp[1 + i] = -(GAM - 1.0) * vel[i]
        dp[-1] = GAM - 1.0
        Q[0] = -dp / c2
        Q[0, 0] += 1.0
        for i in range(d):
            Q[1 + i, 0] = -vel[i] / rho
            Q[1 + i, 1 + i] = 1.0 / rho
        Q[-1] = dp
        Wd = np.stack([c2 / rho] + [rho] * d + [1.0 / (rho * c2)])
        H = np.einsum("ak...,a...,ab...->kb...", Q, Wd, Q)
        Hm = np.moveaxis(np.moveaxis(H, 0, -1), 0, -1)
        Hinv = np.moveaxis(np.moveaxis(np.linalg.inv(Hm), -1, 0), -1, 0)
        return H, Hinv


# ------------------------------------------------------------------------------------------------ factor + solvers
class Factor:
    def __init__(self, bg, g, gradu_coupling=True):
        self.bg, self.g, self.grid = bg, g, bg.grid
        self.gradu_coupling = gradu_coupling
        G, d = self.grid, self.grid.d
        # at-rest S (energy form): S e = e - g^2 (gam-1) sum D_k h D_k e - g K e ; Jacobi diagonal
        dg = np.zeros(G.n)
        for k in range(d):
            DD = G.D[k].multiply(G.D[k])
            dg += DD @ bg.h.ravel()
        self.Sdiag = 1.0 + g * g * (GAM - 1.0) * dg.reshape(G.shape)
        if bg.K is not None:
            self.Sdiag = self.Sdiag - g * bg.Kdiag
        self._lu = {}

    def M(self, v):
        return v - self.g * self.bg.L(v)

    def MT(self, w):
        return w - self.g * self.bg.LT(w)

    # ---- at-rest elimination (energy form; identical operator in pressure form when p is uniform)
    def S(self, e):
        G, g, bg = self.grid, self.g, self.bg
        out = e.copy()
        for k in range(G.d):
            out -= g * g * (GAM - 1.0) * G.Dk(k, bg.h * G.Dk(k, e))
        if bg.K is not None:
            out -= g * bg.Kmul(e)
        return out

    def cgS(self, b, tol, maxit=20000):
        if self.bg.heat == "kp":
            # kappa' makes S non-symmetric with an indefinite symmetric part (min eig -4.9 at N=32, theta CFL 1):
            # Jacobi-CG diverges there (2000 its, residual x21).  Use FGMRES(30) with the Jacobi diagonal instead.
            x, rec = fg(self.S, lambda y: y / self.Sdiag, b, 30, tol, 600)
            return x, rec["its"]
        x = np.zeros_like(b); r = b.copy(); z = r / self.Sdiag; p = z.copy(); rz = np.vdot(r, z); k = 0
        bn = np.linalg.norm(b)
        while np.linalg.norm(r) > tol * bn and k < maxit:
            q = self.S(p); al = rz / np.vdot(p, q); x += al * p; r -= al * q; z = r / self.Sdiag
            rz2 = np.vdot(r, z); p = z + rz2 / rz * p; rz = rz2; k += 1
        return x, k

    def atrest(self, r, tol=1e-3):
        G, g, bg, d = self.grid, self.g, self.bg, self.grid.d
        rhs = r[-1] - g * sum(G.Dk(k, bg.h * r[1 + k]) for k in range(d))
        e, its = self.cgS(rhs, tol)
        out = np.zeros_like(r)
        out[-1] = e
        for k in range(d):
            out[1 + k] = r[1 + k] - g * (GAM - 1.0) * G.Dk(k, e)
        out[0] = r[0] - g * sum(G.Dk(k, out[1 + k]) for k in range(d))
        return out

    # ---- banded line solves (I + g lam D_k)^-1 along axis k (one sparse LU per (k, lam) cached)
    def line(self, k, lam, y, key):
        kk = (k, key)
        if kk not in self._lu:
            G = self.grid
            self._lu[kk] = spla.splu((sp.identity(G.n) + self.g * sp.diags(lam.ravel()) @ G.D[k]).tocsc())
        CNT["band"] += 1
        return self._lu[kk].solve(y.ravel()).reshape(y.shape)

    def adi_adv(self, y, tag="adv"):
        """prod_k (I + g u_k D_k)^-1 applied to one scalar field (x first)."""
        for k in range(self.grid.d):
            y = self.line(k, self.bg.vel[k], y, tag)
        return y

    def fft_adv(self, y, shift=0.0):
        """exact inverse of (I + g ubar.grad) (constant mean velocity) on one scalar field."""
        G, g = self.grid, self.g
        ub = [float(self.bg.vel[k].mean()) for k in range(G.d)]
        sym = 1.0 + 0j
        grids = np.meshgrid(*[G.sig] * G.d, indexing="ij")
        for k in range(G.d):
            sym = sym + 1j * g * ub[k] * grids[k]
        CNT["fft"] += 2 * G.d
        return np.fft.ifftn(np.fft.fftn(y) / sym).real

    # ---- preconditioner: AF (ADI advection, then primitive acoustic factor)
    def prec_adiac(self, y, ptol=1e-3):
        bg, G, g, d = self.bg, self.grid, self.g, self.grid.d
        w = bg.Tinv(y)
        w = np.stack([self.adi_adv(w[a], "adv") for a in range(bg.nf)])
        # primitive acoustic: rho' + g rho div u' = y_rho; u' + (g/rho) grad p' = y_u; p' + g rho c^2 div u' = y_p
        # -> p' - g^2 rho c^2 div(rho^-1 grad p') = y_p - g rho c^2 div y_u ; with uniform p this is the at-rest S (pressure form)
        rc2 = bg.rho * bg.c2
        rhs = (w[-1] - g * rc2 * sum(G.Dk(k, w[1 + k]) for k in range(d))) / (GAM - 1.0)     # energy units
        e, _ = self.cgS(rhs, ptol)
        pp = (GAM - 1.0) * e
        out = np.zeros_like(w)
        out[-1] = pp
        for k in range(d):
            out[1 + k] = w[1 + k] - g / bg.rho * G.Dk(k, pp)
        out[0] = w[0] - g * bg.rho * sum(G.Dk(k, out[1 + k]) for k in range(d))
        return bg.T_(out)

    # ---- preconditioner: directional characteristic AF
    def prec_charadi(self, y):
        bg, G, d = self.bg, self.grid, self.grid.d
        w = bg.Tinv(y)
        c = np.sqrt(bg.c2)
        rc = bg.rho * c
        for k in range(d):
            uk = bg.vel[k]
            wm = w[-1] - rc * w[1 + k]
            wp = w[-1] + rc * w[1 + k]
            ws = w[0] - w[-1] / bg.c2
            wm = self.line(k, uk - c, wm, "m")
            wp = self.line(k, uk + c, wp, "p")
            ws = self.line(k, uk, ws, "u")
            for j in range(d):
                if j != k:
                    w[1 + j] = self.line(k, uk, w[1 + j], "u")
            w[-1] = 0.5 * (wm + wp)
            w[1 + k] = (wp - wm) / (2 * rc)
            w[0] = ws + w[-1] / bg.c2
        return bg.T_(w)

    # ---- preconditioner: constant-coefficient factor at the domain-mean state (FFT)
    def prec_fftmean(self, y):
        bg, G, g, d, nf = self.bg, self.grid, self.g, self.grid.d, self.bg.nf
        if not hasattr(self, "_Mk"):
            Abar = self.bg.A.reshape(d, nf, nf, -1).mean(-1)
            grids = np.meshgrid(*[G.sig] * d, indexing="ij")
            Mk = np.broadcast_to(np.eye(nf), G.shape + (nf, nf)).astype(complex).copy()
            for k in range(d):
                Mk = Mk + 1j * g * grids[k][..., None, None] * Abar[k]
            self._Mk = np.linalg.inv(Mk)
        CNT["fft"] += 2 * nf * d
        axes = tuple(range(1, d + 1))
        yk = np.fft.fftn(y, axes=axes)
        zk = np.einsum("...ab,b...->a...", self._Mk, yk)
        return np.fft.ifftn(zk, axes=axes).real

    # ---- physics-based Schur preconditioner
    def Aop(self, p, extra=None):
        G, g, bg = self.grid, self.g, self.bg
        out = p + g * sum(bg.vel[k] * G.Dk(k, p) for k in range(G.d))
        if extra is not None:
            out = out + g * extra * p
        return out

    def Shat(self, p):
        """S_hat p = A (A - g K) p - g^2 sum_k D_k (c^2 D_k p)."""
        G, g, bg = self.grid, self.g, self.bg
        q = self.Aop(p)
        if bg.K is not None:
            q = q - g * bg.Kmul(p)
        out = self.Aop(q)
        for k in range(G.d):
            out = out - g * g * G.Dk(k, bg.c2 * G.Dk(k, p))
        return out

    @property
    def gradu(self):
        """background velocity gradient du_i/dx_j (one-off per factor, not counted per application)."""
        if not hasattr(self, "_gradu"):
            G = self.grid
            n0 = CNT["D6"]
            self._gradu = np.array([[G.Dk(j, self.bg.vel[i]) for j in range(G.d)] for i in range(G.d)])
            CNT["D6"] = n0
        return self._gradu

    @property
    def divu(self):
        return sum(self.gradu[k, k] for k in range(self.grid.d))

    def mom_solve(self, b, tol, advprec, maxit=400):
        """(A + g gradu) u' = b : A u'_i + g sum_j u'_j du_i/dx_j (linearised momentum advection incl. u'.grad u)."""
        d = self.grid.d
        P1 = {"none": (lambda y: y), "adi": (lambda y: self.adi_adv(y, "adv")), "fft": (lambda y: self.fft_adv(y))}[advprec]
        gu = self.gradu
        op = lambda U: np.stack([self.Aop(U[i]) + self.g * sum(gu[i, j] * U[j] for j in range(d)) for i in range(d)])
        P = lambda U: np.stack([P1(U[i]) for i in range(d)])
        x, rec = fg(op, P, b, 30, tol, maxit)
        self.inner_log.append(("mom", rec["its"], rec["status"]))
        return x

    def adv_solve(self, b, tol, advprec, extra=None, maxit=400):
        if advprec == "none":
            P = lambda y: y
        elif advprec == "adi":
            P = lambda y: self.adi_adv(y, "adv")
        elif advprec == "fft":
            P = lambda y: self.fft_adv(y)
        else:
            raise ValueError(advprec)
        x, rec = fg(lambda y: self.Aop(y, extra), P, b, 30, tol, maxit)
        self.inner_log.append(("adv", rec["its"], rec["status"]))
        return x

    def prec_schur(self, y, advprec="fft", tau_s=1e-2, tau_a=1e-2, tau_0=1e-2):
        bg, G, g, d = self.bg, self.grid, self.g, self.grid.d
        w = bg.Tinv(y)
        rc2 = bg.rho * bg.c2
        rhs = self.Aop(w[-1]) - g * sum(G.Dk(k, rc2 * w[1 + k]) for k in range(d))
        # (in uniform or divergence-free flow the gam p' div u term of the pressure row vanishes; kept out of S_hat)
        P0 = lambda r: self.cgS(r, tau_0)[0]      # S0 = the at-rest S (pressure and energy forms coincide for uniform p)
        pp, rec = fg(self.Shat, P0, rhs, 30, tau_s, 400)
        self.inner_log.append(("Shat", rec["its"], rec["status"]))
        out = np.zeros_like(w)
        out[-1] = pp
        bu = np.stack([w[1 + k] - g / bg.rho * G.Dk(k, pp) for k in range(d)])
        if self.gradu_coupling:
            out[1:1 + d] = self.mom_solve(bu, tau_a, advprec)
        else:
            for k in range(d):
                out[1 + k] = self.adv_solve(bu[k], tau_a, advprec)
        divu = self.divu
        out[0] = self.adv_solve(w[0] - g * sum(G.Dk(k, bg.rho * out[1 + k]) for k in range(d)), tau_a, advprec,
                                extra=divu)
        return bg.T_(out)

    # ---- SNE-CG (CGLS in the H norm), optional fixed-linear right preconditioner on the E row
    def Hmul(self, v):
        return np.einsum("ab...,b...->a...", self.bg.H, v)

    def Hinvmul(self, v):
        return np.einsum("ab...,b...->a...", self.bg.Hinv, v)

    def sne(self, r, tol=1e-3, maxit=6000, right=None):
        Rinv = right[0] if right is not None else (lambda y: y)
        RT = right[1] if right is not None else (lambda w: w)
        Mop = lambda y: self.M(Rinv(y))
        MTop = lambda w: RT(self.MT(w))
        rn = np.linalg.norm(r)
        y = np.zeros_like(r); res = r.copy()
        s = MTop(self.Hmul(res)); z = self.Hinvmul(s); pdir = z.copy(); gam = np.vdot(s, z)
        its = 0
        while its < maxit:
            q = Mop(pdir)
            al = gam / np.vdot(q, self.Hmul(q))
            y = y + al * pdir; res = res - al * q; its += 1
            if np.linalg.norm(res) <= tol * rn:
                break
            s = MTop(self.Hmul(res)); z = self.Hinvmul(s); g2 = np.vdot(s, z)
            pdir = z + (g2 / gam) * pdir; gam = g2
        v = Rinv(y)
        return v, {"its": its, "status": "ok" if np.linalg.norm(res) <= tol * rn else "not_converged"}

    def heat_R_lu(self):
        G, g, bg = self.grid, self.g, self.bg
        lu = spla.splu((sp.identity(G.n) - g * bg.K).tocsc())

        def R(y):
            out = y.copy(); CNT["band"] += G.d; out[-1] = lu.solve(y[-1].ravel()).reshape(G.shape); return out

        def RT(y):
            out = y.copy(); CNT["band"] += G.d; out[-1] = lu.solve(y[-1].ravel(), trans="T").reshape(G.shape); return out
        return R, RT

    def heat_R_cheb(self, m):
        """Fixed-degree Chebyshev on the Jacobi-scaled heat factor B = Dg^-1 (I - g K) (Gershgorin bounds): a fixed
        polynomial, hence a linear operator; transpose by the same recurrence with B^T."""
        G, g, bg = self.grid, self.g, self.bg
        Kd = bg.K
        dg = 1.0 - g * Kd.diagonal()
        Bm = sp.diags(1.0 / dg) @ (sp.identity(G.n) - g * Kd)
        absrow = np.abs(Bm).sum(1).A.ravel()
        lmax = float(absrow.max()); lmin = max(1.0 / float(dg.max()), 1e-12)
        th, de = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)

        def cheb(b, mul):
            # Saad Alg. 12.1 (Chebyshev acceleration), x0 = 0, m iterations: a fixed polynomial in the operator
            sig1 = th / de; rho0 = 1.0 / sig1
            x = np.zeros_like(b); r = b.copy(); dd = r / th
            for _ in range(m):
                x = x + dd
                r = r - mul(dd)
                rho1 = 1.0 / (2 * sig1 - rho0)
                dd = rho1 * rho0 * dd + 2 * rho1 / de * r
                rho0 = rho1
            return x

        Dinv = 1.0 / dg

        def R(y):   # (I - gK)^-1 y  ~  p(B) Dg^-1 y
            out = y.copy()
            b = Dinv * y[-1].ravel()
            CNT["heat"] += G.d * m
            out[-1] = cheb(b, lambda v: Bm @ v).reshape(G.shape)
            return out

        BmT = Bm.T.tocsr()

        def RT(y):  # (p(B) Dg^-1)^T = Dg^-1 p(B^T)
            out = y.copy()
            CNT["heat"] += G.d * m
            out[-1] = (Dinv * cheb(y[-1].ravel(), lambda v: BmT @ v)).reshape(G.shape)
            return out
        return R, RT


def solve(method, F, r, tol=1e-3):
    reset()
    F.inner_log = []
    t0 = time.time()
    if method == "a20":
        x, rec = fg(F.M, lambda y: F.atrest(y), r, 20, tol, 400)
    elif method == "afull":
        x, rec = fg(F.M, lambda y: F.atrest(y), r, 400, tol, 400)
    elif method == "adiac":
        x, rec = fg(F.M, F.prec_adiac, r, 20, tol, 400)
    elif method == "charadi":
        x, rec = fg(F.M, F.prec_charadi, r, 20, tol, 400)
    elif method == "fftmean":
        x, rec = fg(F.M, F.prec_fftmean, r, 20, tol, 400)
    elif method.startswith("schur"):
        parts = method.split("_")          # schur_<adv>[_<tau>]
        adv = parts[1] if len(parts) > 1 else "fft"
        tau = float(parts[2]) if len(parts) > 2 else 1e-2
        x, rec = fg(F.M, lambda y: F.prec_schur(y, adv, tau, tau, tau), r, 30, tol, 200)
    elif method == "sne":
        x, rec = F.sne(r, tol)
    elif method == "sneR_lu":
        x, rec = F.sne(r, tol, right=F.heat_R_lu() if F.bg.K is not None else None)
    elif method.startswith("sneR_cheb"):
        m = int(method[len("sneR_cheb"):])
        x, rec = F.sne(r, tol, right=F.heat_R_cheb(m) if F.bg.K is not None else None)
    else:
        raise ValueError(method)
    wall = time.time() - t0
    true = float(np.linalg.norm(r - F.M(x)) / np.linalg.norm(r))
    nL = CNT["nL"] - 1
    CNT["nL"] = nL
    CNT["D6"] -= (2 + F.grid.d) * F.grid.d          # the check M(x) above is not part of the solve
    if F.bg.K is not None:
        CNT["heat"] -= F.grid.d
    inner = {}
    for kind, its, st in F.inner_log:
        e = inner.setdefault(kind, {"calls": 0, "its": 0, "notconv": 0})
        e["calls"] += 1; e["its"] += its; e["notconv"] += (st != "ok")
    return x, {"its": rec["its"], "status": rec["status"], "true": true, "cost": cost(), "counts": dict(CNT),
               "wall_s": wall, "inner": inner}


def atrest_cost(F, r, tol=1e-3):
    reset()
    t0 = time.time()
    F.atrest(r, tol)
    return cost(), time.time() - t0
