"""E9 Part E-a: L_euler = the 1D Euler flux Jacobian about the local state INCLUDING the velocity, 6th-order central D:
    L_euler v = -D (A(x) v),   v = (drho, m, dE),
    A = [[0, 1, 0],
         [(gamma-3)/2 u^2, (3-gamma) u, gamma-1],
         [u((gamma-1)/2 u^2 - H), H - (gamma-1) u^2, gamma u]],   H = (E + p)/rho (total enthalpy)
(the exact linearisation of -d/dx F(U) in flux form; at u = 0 it is exactly L_ac of part C).  Optional heat on the
energy row (the symmetrised frozen-kappa term of part C).
Factor solve (I - g L_euler) v = r: FGMRES right-preconditioned by the part-C at-rest elimination (Jacobi-CG on the
SPD scalar equation) built on the same rho, p (velocity dropped).  Exact at u = 0 (one iteration).
Uniform-flow scalar route (verification of the derivation): in primitive variables (rho', u', p') with uniform
background the factor rows are
    (1 + g u D) rho' + g rho D u' = r_rho,  (1 + g u D) u' + (g/rho) D p' = r_u,  (1 + g u D) p' + g rho c^2 D u' = r_p
and eliminating u' gives the exact scalar equation
    S_p p' = [1 - g^2 (c^2 - u^2) D_2 ] p' + 2 g u D p' = (1 + g u D) r_p - g rho c^2 D r_u,   D_2 = D D
(D_2 symmetric negative semi-definite -> the first bracket is SPD for |u| < c; 2 g u D is skew).  u' and rho' then
need the advection inverse (1 + g u D)^{-1}: implicit advection is unavoidable once u is in L."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import ewlib  # noqa: F401  (path setup)
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "base"))  # E13 copy
import lac1d as LA  # noqa: E402
import euler1d as EU  # noqa: E402
from c4_step import fgmres  # noqa: E402

GAM = EU.GAM
_Acoustic = LA.Acoustic          # original class (kept for the preconditioner even if LA.Acoustic is patched)


class EulerLin:
    def __init__(self, bg, heat=None, prec_tol=1e-3, restart=20, maxit=400):
        self.bg, self.heat = bg, heat
        self.dx = bg.dx
        rho, u, p = bg.rho, bg.u, bg.p
        E = p / (GAM - 1.0) + 0.5 * rho * u * u
        H = (E + p) / rho
        Z = np.zeros_like(u)
        self.A = np.array([[Z, Z + 1.0, Z],
                           [(GAM - 3.0) / 2.0 * u * u, (3.0 - GAM) * u, Z + GAM - 1.0],
                           [u * ((GAM - 1.0) / 2.0 * u * u - H), H - (GAM - 1.0) * u * u, GAM * u]])
        self.pre = _Acoustic(LA.Background(rho, 0 * u, p, bg.dx, bg.kappa), heat)
        self.prec_tol, self.restart, self.maxit = prec_tol, restart, maxit
        self.n_L = 0
        self.log = []

    def L(self, v):
        self.n_L += 1
        Av = np.einsum("abn,bn->an", self.A, v)
        out = -np.stack([LA.D6(Av[k], self.dx) for k in range(3)])
        if self.heat is not None:
            out[2] = out[2] + self.pre.kterm(v[2])
        return out

    def factor_solve(self, r, g, tol=1e-3, scalar=None, prec_tol=None):
        pt = self.prec_tol if prec_tol is None else prec_tol
        cg = []

        def P(y):
            z, info = self.pre.factor_solve(y.reshape(3, -1), g, tol=pt)
            cg.append(info["cg_its"])
            return z.ravel()
        x, rec = fgmres(lambda y: (y.reshape(3, -1) - g * self.L(y.reshape(3, -1))).ravel(), P, r.ravel(),
                        self.restart, tol, self.maxit)
        self.log.append((rec["its"], sum(cg)))
        return x.reshape(3, -1), {"cg_its": rec["its"], "gmres_its": rec["its"], "gmres_status": rec["status"],
                                  "pc_cg_its_total": int(sum(cg)), "n_pc": len(cg)}

    def full_matrix(self, g):
        N = self.bg.N
        Dm = LA.D6mat(N, self.dx)
        blocks = [[None] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                blocks[i][j] = -(Dm @ sp.diags(self.A[i, j]))
        if self.heat is not None:
            blocks[2][2] = blocks[2][2] + self.pre.Kmat()
        Lm = sp.bmat(blocks)
        return (sp.identity(3 * N) - g * Lm).tocsc()


class EulerLinFactory:
    """Drop-in for lac1d.Acoustic(bg, heat) in the part-C step/driver: returns EulerLin."""
    def __new__(cls, bg, heat=None):
        return EulerLin(bg, heat)


def scalar_p_route(N, Ma, theta_cfl, rng, tol=1e-12):
    """Uniform flow: solve S_p p' = rhs by GMRES preconditioned with CG on the SPD part; compare with a direct solve
    of S_p.  Returns iterations (GMRES, total CG) and the error."""
    dx = 1.0 / N
    rho0, p0 = 1.0, 0.6
    c = np.sqrt(GAM * p0 / rho0)
    u = Ma * c
    g = theta_cfl * dx / c
    Dm = LA.D6mat(N, dx)
    D2 = Dm @ Dm
    Ssym = (sp.identity(N) - g * g * (c * c - u * u) * D2).tocsc()
    Sp = (Ssym + 2 * g * u * Dm).tocsc()
    b = rng.standard_normal(N)
    xd = spla.spsolve(Sp, b)
    dS = Ssym.diagonal()
    cgits = []

    def cgsolve(rr):
        x = np.zeros(N); r = rr.copy(); z = r / dS; pp = z.copy(); rz = r @ z; k = 0
        bn = np.linalg.norm(rr)
        while np.linalg.norm(r) > 1e-3 * bn and k < 5000:
            q = Ssym @ pp; al = rz / (pp @ q); x += al * pp; r -= al * q; z = r / dS; rz2 = r @ z
            pp = z + rz2 / rz * pp; rz = rz2; k += 1
        cgits.append(k)
        return x
    x, rec = fgmres(lambda y: Sp @ y, cgsolve, b, 20, tol, 500)
    # advection inverse needed for u', rho': iterations of GMRES on (1 + g u D) (Jacobi = identity diagonal)
    adv = (sp.identity(N) + g * u * Dm).tocsc()
    ya, reca = fgmres(lambda y: adv @ y, lambda y: y, b, 20, tol, 2000)
    return {"N": N, "Mach": Ma, "theta_CFL_ac": theta_cfl, "gmres_its": rec["its"], "cg_its_total": int(sum(cgits)),
            "relerr_vs_direct": float(np.linalg.norm(x - xd) / np.linalg.norm(xd)),
            "advection_inverse_gmres_its": reca["its"], "advection_inverse_status": reca["status"],
            "skew_over_sym_bound Ma/sqrt(1-Ma^2)": Ma / np.sqrt(1 - Ma * Ma)}


class SplitPrec:
    """Galilean-split preconditioner for (I - g L_euler), primitive variables W = (rho, u, p) at the local state:
        P = T (I + g u D) (I + g A0p D) T^{-1},  A0p = [[0, rho, 0], [0, 0, 1/rho], [0, rho c^2, 0]]
    T = dU/dW (pointwise).  Advection factor: componentwise (I + g diag(u) D), solved by sparse LU (1D; in 3D this
    would be line/ADI solves).  Acoustic factor: eliminate u' ->
        p'/(rho c^2) - g^2 D((1/rho) D p') = y_p/(rho c^2) - g D y_u     (SPD, Jacobi-CG)
        u' = y_u - (g/rho) D p',  rho' = y_rho - g rho D u'.
    Error vs (I - g L_euler): O(g^2 u c D^2) (relative O(Ma)) plus the variable-coefficient commutators."""

    def __init__(self, bg, g, cg_tol=1e-3):
        self.bg, self.g, self.tol = bg, g, cg_tol
        N, dx = bg.N, bg.dx
        rho, u, p = bg.rho, bg.u, bg.p
        self.c2 = GAM * p / rho
        Dm = LA.D6mat(N, dx)
        self.Dm = Dm
        self.adv = spla.splu((sp.identity(N) + g * sp.diags(u) @ Dm).tocsc())
        self.S = (sp.diags(1.0 / (rho * self.c2)) - g * g * (Dm @ sp.diags(1.0 / rho) @ Dm)).tocsr()
        self.dS = self.S.diagonal()
        self.cg_its = []

    def T(self, w):          # primitive perturbation -> conserved
        rho, u = self.bg.rho, self.bg.u
        dr, du, dp = w
        return np.stack([dr, u * dr + rho * du, 0.5 * u * u * dr + rho * u * du + dp / (GAM - 1.0)])

    def Tinv(self, v):
        rho, u = self.bg.rho, self.bg.u
        dr, dm, dE = v
        du = (dm - u * dr) / rho
        dp = (GAM - 1.0) * (dE - u * dm + 0.5 * u * u * dr)
        return np.stack([dr, du, dp])

    def __call__(self, r):
        g, rho = self.g, self.bg.rho
        z = self.Tinv(r.reshape(3, -1))
        y = np.stack([self.adv.solve(z[k]) for k in range(3)])
        b = y[2] / (rho * self.c2) - g * (self.Dm @ y[1])
        x = np.zeros_like(b); rr = b.copy(); zz = rr / self.dS; pp = zz.copy(); rz = rr @ zz; k = 0
        bn = np.linalg.norm(b)
        while np.linalg.norm(rr) > self.tol * bn and k < 5000:
            q = self.S @ pp; al = rz / (pp @ q); x += al * pp; rr -= al * q; zz = rr / self.dS
            rz2 = rr @ zz; pp = zz + rz2 / rz * pp; rz = rz2; k += 1
        self.cg_its.append(k)
        dp = x
        du = y[1] - g / rho * (self.Dm @ dp)
        dr = y[0] - g * rho * (self.Dm @ du)
        return self.T(np.stack([dr, du, dp])).ravel()


def factor_solve_split(el, r, g, tol=1e-3, prec_tol=1e-3, cache={}):
    key = (id(el), g, prec_tol)
    if key not in cache:
        cache.clear()
        cache[key] = SplitPrec(el.bg, g, prec_tol)
    P = cache[key]
    n0 = len(P.cg_its)
    x, rec = fgmres(lambda y: (y.reshape(3, -1) - g * el.L(y.reshape(3, -1))).ravel(), P, r.ravel(), el.restart, tol,
                    el.maxit)
    cg = P.cg_its[n0:]
    return x.reshape(3, -1), {"cg_its": rec["its"], "gmres_its": rec["its"], "gmres_status": rec["status"],
                              "pc_cg_its_total": int(sum(cg)), "n_pc": len(cg)}


class EulerLinSplit(EulerLin):
    """EulerLin whose factor solve uses the split preconditioner (heat not supported in this variant)."""
    def factor_solve(self, r, g, tol=1e-3, scalar=None, prec_tol=None):
        return factor_solve_split(self, r, g, tol, self.prec_tol if prec_tol is None else prec_tol)


class EulerLinSplitFactory:
    def __new__(cls, bg, heat=None):
        assert heat is None
        return EulerLinSplit(bg, None)
