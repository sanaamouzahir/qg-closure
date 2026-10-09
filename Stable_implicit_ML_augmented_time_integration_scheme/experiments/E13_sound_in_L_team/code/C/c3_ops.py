"""PART_C C3: solvers for the velocity-in-L factor (I - g L_euler) v = r, g = theta dt, 1D periodic, conserved
v = (drho, m, dE), L_euler v = -D(A(x) v) (+ symmetrised frozen-kappa heat on the E row), D = 6th-order central.
(code/baseE/euler_lin.py EulerLin, imported read-only.)

Operation counter: every D6 application, every heat-stencil application (Lk), every banded solve and every FFT is
counted.  Cost units: D6 = 1, Lk = 1, banded LU solve (7 bands) = 2, one FFT (one scalar field, one direction) = 3.
Reference costs at the same g: one at-rest elimination factor (lac1d, Jacobi-CG to the same tol), and one L_ac
application (= 3 D6, +1 Lk with heat).

Solvers (all to ||r - M v|| <= tol ||r|| in the Euclidean norm on the conserved variables, except where noted):
  a_base     FGMRES(20) + the at-rest elimination as preconditioner (E9 option 1; prec CG tol 1e-3)
  a_full     same, no restart (FGMRES(400)) -- isolates the restart effect
  c_af       FGMRES(20) + approximate factorisation (I + g u D)(I + g A0p D) in primitive variables (E9 SplitPrec)
  d_lusgs    FGMRES(20) + LU-SGS (Jameson-Yoon): (D* + g L-)(D*)^-1 (D* + g U+), first-order upwind split of
             A with the local spectral radius r = |u| + c, D* = (1 + g r / dx) I (periodic wrap terms dropped)
  e1_fft     FGMRES(20) + exact inverse of the CONSTANT-coefficient factor at the domain-mean state (FFT, per-k 3x3)
  e2_char    FGMRES(20) + characteristic banded route: local eigen-decomposition of A, three scalar central
             advection inverses (I + g lambda_k(x) D)^-1, lambda = u - c, u, u + c, by banded LU (exact for uniform
             flow; 1D only)
  e4_sne     symmetrised normal-equations CG (new here, see the part file): CGLS on min ||M v - r||_H with
             H = pointwise acoustic-energy symmetriser (Q^T W Q, Q: conserved -> (s, u, p), s = rho - p/c^2,
             W = diag(c^2/rho, rho, 1/(rho c^2))), preconditioner H^-1.  In H-norm M = I + (nearly) skew, so
             cond(M* M) ~ 1 + (g (|u|+c) k_max)^2 and no inner solve is needed.  Matrix-free; needs L and L^T.
             Stop on the Euclidean residual like the others.
  e4_sne_h   e4_sne right-preconditioned by the heat-only factor (I - g K)^-1 (CG) when heat is on (squares only
             the hyperbolic part)
"""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import c_common as C
import euler_lin as EL

LA, EU = C.LA, C.EU
GAM = EU.GAM
CNT = {"D6": 0, "Lk": 0, "band": 0, "fft": 0}
_D6 = LA.D6
_Lk = LA.Lk


def _D6c(v, dx):
    CNT["D6"] += 1
    return _D6(v, dx)


def _Lkc(kf, v, dx):
    CNT["Lk"] += 1
    return _Lk(kf, v, dx)


LA.D6 = _D6c          # in-memory instrumentation only (lac1d on disk untouched)
LA.Lk = _Lkc


def reset():
    for k in CNT:
        CNT[k] = 0


def cost():
    return CNT["D6"] + CNT["Lk"] + 2 * CNT["band"] + 3 * CNT["fft"]


def D6T(v, dx):            # adjoint of the periodic central D6 = -D6
    return -LA.D6(v, dx)


# ----------------------------------------------------------------------------------------------- operator wrapper
class Factor:
    def __init__(self, bg, heat, g, el=None, u_sym=None):
        """el: an EulerLin-like operator (default: velocity in L); u_sym: velocity used in the symmetriser H
        (default bg.u; the hybrid L_ac + u_mean D uses 0, since A0 + u_mean I is symmetrised by the at-rest H)."""
        self.bg, self.heat, self.g, self.N, self.dx = bg, heat, g, bg.N, bg.dx
        self.el = EL.EulerLin(bg, heat) if el is None else el
        rho, u, p = bg.rho, (bg.u if u_sym is None else u_sym * np.ones_like(bg.u)), bg.p
        self.c2 = GAM * p / rho
        # Q: conserved -> (s, u', p'),  s = rho' - p'/c^2;  W weights
        Q = np.zeros((3, 3, self.N))
        dpdv = np.array([0.5 * (GAM - 1) * u * u, -(GAM - 1) * u, (GAM - 1) * np.ones_like(u)])   # dp/d(rho, m, E)
        Q[1] = np.array([-u / rho, 1.0 / rho, 0 * u])
        Q[2] = dpdv
        Q[0] = np.array([np.ones_like(u), 0 * u, 0 * u]) - dpdv / self.c2
        Wd = np.array([self.c2 / rho, rho, 1.0 / (rho * self.c2)])
        self.H = np.einsum("akn,an,abn->kbn", Q, Wd, Q)            # Q^T W Q, pointwise
        self.Hinv = np.moveaxis(np.linalg.inv(np.moveaxis(self.H, 2, 0)), 0, 2)

    def M(self, v):
        return v - self.g * self.el.L(v)

    def LT(self, w):
        A = self.el.A
        Dw = np.stack([LA.D6(w[k], self.dx) for k in range(3)])
        out = np.einsum("abn,an->bn", A, Dw)                       # (-D A)^T w = A^T D w   (D^T = -D)
        if self.heat is not None:
            pre = self.el.pre
            s = np.sqrt(self.bg.Dcv)
            out[2] = out[2] + self.LkT(w[2] / s) / s
        return out

    def LkT(self, w):
        kf, dx = self.bg.kf, self.dx
        CNT["Lk"] += 1
        divT = (w - np.roll(w, -1)) / dx
        y = kf * divT
        return (np.roll(y, -1) - 27.0 * y + 27.0 * np.roll(y, 1) - np.roll(y, 2)) / (24.0 * dx)

    def MT(self, w):
        return w - self.g * self.LT(w)

    def Hmul(self, v):
        return np.einsum("abn,bn->an", self.H, v)

    def Hinvmul(self, v):
        return np.einsum("abn,bn->an", self.Hinv, v)

    def full(self):
        return self.el.full_matrix(self.g)


def fg(apply, prec, r, restart, tol, maxit):
    x, rec = C.CS.fgmres(lambda y: apply(y.reshape(3, -1)).ravel(), lambda y: prec(y.reshape(3, -1)).ravel(),
                         r.ravel(), restart, tol, maxit)
    return x.reshape(3, -1), rec


# ----------------------------------------------------------------------------------------------- preconditioners
def prec_atrest(F, ptol=1e-3):
    def P(y):
        z, _ = F.el.pre.factor_solve(y, F.g, tol=ptol)
        return z
    return P


def prec_af(F, ptol=1e-3):
    sp_ = EL.SplitPrec(F.bg, F.g, ptol)
    D6orig = sp_.Dm

    def P(y):
        CNT["band"] += 3                               # three advection banded solves
        CNT["D6"] += 0
        z = sp_(y.ravel()).reshape(3, -1)
        CNT["D6"] += 3 + 2 * (sp_.cg_its[-1] + 1)      # sparse-matrix D applications inside SplitPrec
        return z
    return P


def _band_matrix(a, g, dx, N):
    """(I + g diag(a) D6) as a sparse periodic matrix."""
    return (sp.identity(N) + g * sp.diags(a) @ LA.D6mat(N, dx)).tocsc()


def prec_char(F):
    bg, g, dx, N = F.bg, F.g, F.dx, F.N
    rho, u, p = bg.rho, bg.u, bg.p
    c = np.sqrt(F.c2)
    lus = [spla.splu(_band_matrix(lam, g, dx, N)) for lam in (u - c, u, u + c)]
    T = EL.SplitPrec.__new__(EL.SplitPrec)
    T.bg = bg

    def P(y):
        w = EL.SplitPrec.Tinv(T, y)                    # primitive (rho', u', p')
        wm = w[2] - rho * c * w[1]                      # left-going  p' - rho c u'
        wp = w[2] + rho * c * w[1]                      # right-going p' + rho c u'
        ws = w[0] - w[2] / F.c2                         # entropy
        CNT["band"] += 3
        wm, ws, wp = lus[0].solve(wm), lus[1].solve(ws), lus[2].solve(wp)
        pp = 0.5 * (wm + wp)
        uu = (wp - wm) / (2 * rho * c)
        rr = ws + pp / F.c2
        return EL.SplitPrec.T(T, np.stack([rr, uu, pp]))
    return P


def prec_fft(F):
    bg, g, dx, N = F.bg, F.g, F.dx, F.N
    rho, u, p = bg.rho.mean(), bg.u.mean(), bg.p.mean()
    E = p / (GAM - 1) + 0.5 * rho * u * u
    H = (E + p) / rho
    A = np.array([[0, 1, 0], [(GAM - 3) / 2 * u * u, (3 - GAM) * u, GAM - 1],
                  [u * ((GAM - 1) / 2 * u * u - H), H - (GAM - 1) * u * u, GAM * u]])
    th = 2 * np.pi * np.fft.fftfreq(N)
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    Dk = 1j * s6 / dx
    Mk = np.eye(3)[None] + g * Dk[:, None, None] * A[None]       # I - g(-D A) = I + g D A
    Minv = np.linalg.inv(Mk)

    def P(y):
        CNT["fft"] += 6
        yk = np.fft.fft(y, axis=1)
        zk = np.einsum("kab,bk->ak", Minv, yk)
        return np.fft.ifft(zk, axis=1).real
    return P


def prec_lusgs(F):
    """Jameson-Yoon LU-SGS on the first-order upwind split of the flux Jacobian (local A(x), spectral radius r)."""
    bg, g, dx, N = F.bg, F.g, F.dx, F.N
    A = F.el.A
    r = np.abs(bg.u) + np.sqrt(F.c2)
    I3 = np.eye(3)[:, :, None]
    Ap = 0.5 * (A + r[None, None, :] * I3)        # A+ (pointwise)
    Am = 0.5 * (A - r[None, None, :] * I3)        # A-
    dstar = 1.0 + g * r / dx                       # diagonal (scalar per cell): 1 + g (A+ - A-)/dx = 1 + g r/dx

    def P(y):
        # (D* + g L-) y1 = y : L- couples i to i-1 via -A+_{i-1}/dx (first-order upwind of the flux A v)
        CNT["D6"] += 2                              # two sweeps ~ two stencil passes
        y1 = np.zeros_like(y)
        prev = np.zeros(3)
        for i in range(N):
            j = i - 1
            rhs = y[:, i] + (g / dx) * (Ap[:, :, j] @ (y1[:, j] if i > 0 else np.zeros(3)))
            y1[:, i] = rhs / dstar[i]
        y2 = y1 * dstar[None, :]
        z = np.zeros_like(y)
        for i in range(N - 1, -1, -1):
            j = (i + 1) % N
            rhs = y2[:, i] - (g / dx) * (Am[:, :, j] @ (z[:, j] if i < N - 1 else np.zeros(3)))
            z[:, i] = rhs / dstar[i]
        return z
    return P


# ----------------------------------------------------------------------------------------------- SNE-CG (CGLS in H-norm)
def sne_cg(F, r, tol=1e-3, maxit=20000, right=None):
    """min ||M R^-1 y - r||_H, v = R^-1 y; right = optional right preconditioner R^-1 (callable)."""
    Rinv = right if right is not None else (lambda y: y)
    Mop = (lambda y: F.M(Rinv(y)))
    RT = getattr(right, "T", None) if right is not None else (lambda w: w)
    MTop = (lambda w: RT(F.MT(w)))
    rn = np.linalg.norm(r)
    y = np.zeros_like(r)
    res = r.copy()
    s = MTop(F.Hmul(res))
    z = F.Hinvmul(s)
    pdir = z.copy()
    gam = np.vdot(s, z).real
    its = 0
    while its < maxit:
        q = Mop(pdir)
        al = gam / np.vdot(q, F.Hmul(q)).real
        y = y + al * pdir
        res = res - al * q
        its += 1
        if np.linalg.norm(res) <= tol * rn:
            break
        s = MTop(F.Hmul(res))
        z = F.Hinvmul(s)
        g2 = np.vdot(s, z).real
        pdir = z + (g2 / gam) * pdir
        gam = g2
    return Rinv(y), {"its": its, "status": "ok" if np.linalg.norm(res) <= tol * rn else "not_converged",
                     "true": float(np.linalg.norm(r - F.M(Rinv(y))) / rn)}


def heat_right(F, ptol=1e-3):
    """Right preconditioner R^-1 = (I - g K_E)^-1 on the energy row (K_E = the symmetrised heat term), and its
    transpose (K symmetric up to the 4th-order stencil asymmetry: transpose solve uses the same CG -- declared)."""
    pre = F.el.pre

    def solve_E(b):
        d = 1.0 - F.g * pre.dK
        x = np.zeros_like(b); rr = b.copy(); zz = rr / d; pp = zz.copy(); rz = rr @ zz; k = 0
        bn = np.linalg.norm(b)
        while np.linalg.norm(rr) > ptol * bn and k < 5000:
            q = pp - F.g * pre.kterm(pp); al = rz / (pp @ q); x += al * pp; rr -= al * q; zz = rr / d
            rz2 = rr @ zz; pp = zz + rz2 / rz * pp; rz = rz2; k += 1
        return x

    def R(y):
        out = y.copy(); out[2] = solve_E(y[2]); return out
    R.T = R
    return R


def solve(method, F, r, tol=1e-3):
    reset()
    if method == "a_base":
        x, rec = fg(F.M, prec_atrest(F), r, 20, tol, 400)
    elif method == "a_full":
        x, rec = fg(F.M, prec_atrest(F), r, 400, tol, 400)
    elif method == "c_af":
        x, rec = fg(F.M, prec_af(F), r, 20, tol, 400)
    elif method == "d_lusgs":
        x, rec = fg(F.M, prec_lusgs(F), r, 20, tol, 400)
    elif method == "e1_fft":
        x, rec = fg(F.M, prec_fft(F), r, 20, tol, 400)
    elif method == "e2_char":
        x, rec = fg(F.M, prec_char(F), r, 20, tol, 400)
    elif method == "e4_sne":
        x, rec = sne_cg(F, r, tol, maxit=4000)          # cap (N=64 with heat needed 16,000+ its)
    elif method == "e4_sne_h":
        x, rec = sne_cg(F, r, tol, maxit=4000, right=heat_right(F) if F.heat is not None else None)
    else:
        raise ValueError(method)
    return x, dict(rec, cost=cost(), counts=dict(CNT))


def atrest_cost(F, r, tol=1e-3):
    reset()
    F.el.pre.factor_solve(r, F.g, tol=tol)
    return cost()


def background(kind, Ma, N, heat):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    if kind == "uniform":
        rho_, p_ = np.ones(N), 0.6 * np.ones(N)
        kap = None
    else:
        T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
        p_ = 6e-4 * np.ones(N); rho_ = p_ / (EU.RGAS * T)
        kap = (lambda T: 0.216 * T ** 3) if heat else None
    cl = np.sqrt(GAM * p_ / rho_)
    u_ = Ma * cl.min() * np.ones(N)
    return LA.Background(rho_, u_, p_, dx, kap), float(cl.max())
