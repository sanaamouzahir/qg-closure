"""E28 T6: the acoustic factor operators F1 / F2 in 1D, the complex-shifted solve by elimination, and mu(B)^-1 by
partial fractions.  IMPORTED by the T0 / T1 / T2 / T4 streams (single source of the L_ac definition).

Definitions (1D periodic, conserved perturbation x = (drho, m, dE), background frozen at the state U, gas of the 1D
mirror: gamma = 5/3, R = 0.6, c_v = R/(gamma-1), read from E13 euler1dh):
  cT^2 = p/rho, e = p/((gamma-1) rho), h = gamma p/((gamma-1) rho),
  w = s/(1+s), s = dt |diag L_EE| = dt (27/24)(kf_{i+1/2} + kf_{i-1/2}) / (dx^2 rho c_v)   (lac1d.diagLk / D_cv: the
      diagonal of the code's energy-row heat stencil; w = 0 when kappa = 0),
  alpha = w cT^2, beta = (1-w)(gamma-1), eta = (1-w) h + w e,
  Ahat0 = [[0, 1, 0], [alpha, 0, beta], [0, eta, 0]]                  (the at-rest heat-consistent matrix, spec 3.2)
  F1: Ahat = Ahat0                                                      (product at rest)
  F2: Ahat = T(u)^-1 (Ahat0 + u I) T(u), T(u) = Galilean boost to the local rest frame
          (drho' = drho, m' = m - u drho, dE' = dE - u m + u^2/2 drho), i.e. cellwise
      Ahat = [[0, 1, 0],
              [alpha + (beta/2 - 1) u^2,           (2 - beta) u,        beta     ],
              [u (alpha + beta u^2/2 - eta) - u^3/2, eta + (1/2 - beta) u^2, (1 + beta) u]]
      F2 reduces to F1 at u = 0 EXACTLY and, at w = 0, to the exact Euler flux Jacobian at the local velocity (checked in
      self_test).  (E18's 'dop' operator is NOT this: its isothermal energy row uses e + cT^2 = h instead of e, so at
      u = 0 it does not reduce to F1; see report/T0.md.)
  L_ac x = -D6( Ahat x )   (flux form, coefficients inside the derivative, as spec 3.2), D6 = 6th-order central
  (lac1d.C6), B = dt L_ac.

Shifted solve (B - r I) x = q, r complex.  Row 0 of Ahat is (0, 1, 0) for F1 and F2, so drho is slaved to m:
      drho = -(q0 + dt D m)/r.
  F1: the energy row has no dE entry (a22 = 0), so dE is slaved too; one scalar equation on m remains (E18 mu_shift1d).
  F2: a22 = (1 + beta) u != 0: the energy row is an ADVECTION-SHIFT equation for dE,
      P dE = -q2 - dt D(a20 drho + a21 m),   P = r I + dt D(a22 .)
      so the elimination is NOT a pure scalar elimination: the reduced operator on m is the Schur complement
      S m = m + (dt/r) D( a10 rho_m(m) + a11 m + a12 P^-1[-dt D(a20 rho_m(m) + a21 m)] ),  rho_m(m) = -(dt/r) D m,
      rhs  = -(1/r) [ q1 + dt D( a10 (-q0/r) + a12 P^-1[-q2 + (dt/r) D(a20 q0)] ) ],
      with ONE nested scalar advection-shift inverse P^-1 per S application (well conditioned: |symbol of P| >= Re r
      = 2.42 for constant u).  At u = 0, P = r I and S = I - g^2 D(alpha D + beta D eta), g = dt/r (E18 form).
  Back-substitution: dE = P^-1[...], drho as above.
mu(B)^-1 by partial fractions over the WeightSet's roots r1, r2 (mu(z) = a2 (z - r1)(z - r2)):
      mu(B)^-1 q = [ (B - r1)^-1 q - (B - r2)^-1 q ] / (a2 (r1 - r2))         (mode 'two': two shifted solves)
  For REAL B and real q, (B - r2)^-1 q = conj((B - r1)^-1 q) (r2 = conj r1), so
      mu(B)^-1 q = Im[(B - r1)^-1 q] / (a2 Im r1)                             (mode 'conj': ONE shifted solve)
  Both are provided; 'two' is the default (COMMON_RULES 6), 'conj' is verified equal and costed separately.

API: build_lac(U, dt, dx, kind, ws, kap0=0.0, w=None, w_scale=1.0) -> Lac;  B_matvec(co, v);  B_sparse(co);
     solve_shifted(co, r, q, inner='direct'|'krylov', tol=1e-10, method='gmres'|'cocg', cond=None, restart=30,
     maxit=3000) -> (x, info);  mu_inv(co, q, ws, inner=..., tol=..., mode='two'|'conj', ...) -> (z, info).
Usage: python t6_f2_elim.py  -> verification to results/T6/t6_f2_elim_verify.json + .md
float64 / complex128 throughout; no clipping anywhere."""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
E28 = os.path.dirname(HERE)
EXP = os.path.dirname(E28)
E13C = os.path.join(EXP, "E13_sound_in_L_team", "code")
for _p in (HERE, os.path.join(E13C, "base"), os.path.join(E13C, "E")):
    if _p not in sys.path:
        sys.path.append(_p)
import euler1dh as EH  # noqa: E402  (read-only: gas constants, prim/cons, heat Jacobian)
import lac1d as LA  # noqa: E402     (read-only: D6, D6mat, diagLk)
import e28_weights as WTS  # noqa: E402

GAM, RGAS, CV = EH.GAM, EH.RGAS, EH.CV


# ----------------------------------------------------------------------------------------------- definitions
def ahat_cells(rho, u, p, w, kind, gam=GAM):
    """(N,3,3) cellwise Ahat for kind 'F1' (u ignored) or 'F2' (boosted to the local velocity)."""
    rho, u, p, w = (np.asarray(a, float) * np.ones_like(np.asarray(rho, float)) for a in (rho, u, p, w))
    cT2, e, h = p / rho, p / ((gam - 1) * rho), gam * p / ((gam - 1) * rho)
    al, be, et = w * cT2, (1 - w) * (gam - 1), (1 - w) * h + w * e
    uu = np.zeros_like(u) if kind == "F1" else u
    if kind not in ("F1", "F2"):
        raise ValueError(kind)
    A = np.zeros(rho.shape + (3, 3))
    A[..., 0, 1] = 1.0
    A[..., 1, 0] = al + (be / 2 - 1) * uu ** 2
    A[..., 1, 1] = (2 - be) * uu
    A[..., 1, 2] = be
    A[..., 2, 0] = uu * (al + be * uu ** 2 / 2 - et) - uu ** 3 / 2
    A[..., 2, 1] = et + (0.5 - be) * uu ** 2
    A[..., 2, 2] = (1 + be) * uu
    return A


def w_heat(U, dx, dt, kap0, w_scale=1.0):
    """Cellwise blend weight w = s/(1+s), s = w_scale * dt |diag L_EE| (code stencil diagonal).  w_scale = 56/27 is the
    grid-scale-eigenvalue variant ('hc2' in E18)."""
    N = U.shape[1]
    if kap0 == 0.0:
        return np.zeros(N)
    hj = EH.HeatJac(U, dx, kap0)
    s = w_scale * dt * np.abs(LA.diagLk(hj.kf, dx) / (U[0] * CV))
    return s / (1 + s)


class Lac:
    def __init__(self, U, dt, dx, kind, ws, w):
        self.U, self.dt, self.dx, self.kind, self.ws = U, float(dt), float(dx), kind, ws
        self.N = U.shape[1]
        rho, u, p = EH.prim(U)
        self.w = np.asarray(w, float) * np.ones(self.N)
        self.A = ahat_cells(rho, u, p, self.w, kind)
        assert np.all(self.A[:, 0, 0] == 0) and np.all(self.A[:, 0, 1] == 1) and np.all(self.A[:, 0, 2] == 0)
        self.a22_zero = bool(np.all(self.A[:, 2, 2] == 0.0))
        self._Dm = None
        self._P = {}

    @property
    def Dm(self):
        if self._Dm is None:
            self._Dm = LA.D6mat(self.N, self.dx).tocsr()
        return self._Dm

    def D(self, v):
        return LA.D6(v, self.dx)

    def a(self, i, j):
        return self.A[:, i, j]


def build_lac(U, dt, dx, kind, ws, kap0=0.0, w=None, w_scale=1.0):
    """kind 'F1' | 'F2'.  w: None -> heat-consistent from kap0 (code stencil diagonal); else array/scalar override."""
    if w is None:
        w = w_heat(U, dx, dt, kap0, w_scale)
    return Lac(U, dt, dx, kind, ws, w)


def B_matvec(co, v):
    """B v = -dt D6(Ahat v), v (3,N) real or complex."""
    Av = np.einsum("nab,bn->an", co.A, v)
    return -co.dt * np.stack([co.D(Av[a]) for a in range(3)])


def B_sparse(co):
    Dm = co.Dm
    blocks = [[-co.dt * (Dm @ sp.diags(co.A[:, a, b])) for b in range(3)] for a in range(3)]
    return sp.bmat(blocks).tocsc()


# ----------------------------------------------------------------------------------------------- shifted solve
class _Shift:
    """(B - r I) x = q by elimination for one shift r."""

    def __init__(self, co, r):
        self.co, self.r = co, complex(r)
        self.n_S = 0          # S applications
        self.n_P = 0          # nested P^-1 applications (F2 only)
        N, dt, dx = co.N, co.dt, co.dx
        if not co.a22_zero:
            P = (self.r * sp.identity(N, dtype=complex) + dt * (co.Dm @ sp.diags(co.a(2, 2)))).tocsc()
            self.Pmat = P
            self.Plu = spla.splu(P)
        else:
            self.Pmat = None
            self.Plu = None

    def Pinv(self, v):
        if self.Plu is None:
            return v / self.r
        self.n_P += 1
        return self.Plu.solve(np.asarray(v, complex))

    def S(self, m):
        self.n_S += 1
        co, dt, r = self.co, self.co.dt, self.r
        rm = -(dt / r) * co.D(m)
        K = self.Pinv(-dt * co.D(co.a(2, 0) * rm + co.a(2, 1) * m))
        return m + (dt / r) * co.D(co.a(1, 0) * rm + co.a(1, 1) * m + co.a(1, 2) * K)

    def rhs(self, q):
        co, dt, r = self.co, self.co.dt, self.r
        Eq = self.Pinv(-q[2] + (dt / r) * co.D(co.a(2, 0) * q[0]))
        return -(1.0 / r) * (q[1] + dt * co.D(co.a(1, 0) * (-q[0] / r) + co.a(1, 2) * Eq))

    def back(self, q, m):
        co, dt, r = self.co, self.co.dt, self.r
        rho = -(q[0] + dt * co.D(m)) / r
        E = self.Pinv(-q[2] - dt * co.D(co.a(2, 0) * rho + co.a(2, 1) * m))
        return np.stack([rho, m, E])

    def Smat(self):
        """Assembled S (sparse when a22 = 0, dense otherwise: P^-1 explicit by LU columns)."""
        co, dt, r = self.co, self.co.dt, self.r
        N, Dm = co.N, co.Dm.astype(complex)
        I = sp.identity(N, dtype=complex)
        Rm = -(dt / r) * Dm
        inner = -dt * (Dm @ (sp.diags(co.a(2, 0)) @ Rm + sp.diags(co.a(2, 1))))
        if self.Plu is None:
            Kmat = inner / r
            S = I + (dt / r) * (Dm @ (sp.diags(co.a(1, 0)) @ Rm + sp.diags(co.a(1, 1)) + sp.diags(co.a(1, 2)) @ Kmat))
            return S.tocsc()
        Kmat = self.Plu.solve(inner.toarray())
        S = np.eye(N) + (dt / r) * (Dm @ (sp.diags(co.a(1, 0)) @ Rm + sp.diags(co.a(1, 1))).toarray()
                                     + Dm @ (co.a(1, 2)[:, None] * Kmat))
        return S

    def jacobi_diag(self):
        """Diagonal of S (cheap estimate, exact for F1): used as the default Krylov conditioner."""
        co, dt, r = self.co, self.co.dt, self.r
        dx = co.dx
        s_a = np.zeros(co.N); s_b = np.zeros(co.N)
        for k, c in enumerate(LA.C6, start=1):
            s_a += (c / dx) ** 2 * (np.roll(co.a(1, 0), -k) + np.roll(co.a(1, 0), k))
            s_b += (c / dx) ** 2 * (np.roll(co.a(1, 2), -k) + np.roll(co.a(1, 2), k))
        g = dt / r
        return 1.0 + g * g * (s_a + co.a(2, 1) * s_b)


def _gmres(Aop, b, tol, cond=None, restart=30, maxit=3000):
    """Right-preconditioned restarted complex GMRES; cond = callable z = C^-1 v or None.  Returns x, its, rel_res."""
    n = b.size
    x = np.zeros(n, complex)
    bn = np.linalg.norm(b)
    if bn == 0:
        return x, 0, 0.0
    Cf = cond if cond is not None else (lambda v: v)
    r = b.astype(complex).copy()
    its = 0
    while True:
        beta = np.linalg.norm(r)
        if beta / bn <= tol or its >= maxit:
            return x, its, beta / bn
        V = [r / beta]; Z = []
        H = np.zeros((restart + 1, restart), complex)
        g = np.zeros(restart + 1, complex); g[0] = beta
        cs = np.zeros(restart, complex); sn = np.zeros(restart, complex)
        k = 0
        for j in range(restart):
            z = Cf(V[j]); Z.append(z)
            wv = Aop(z); its += 1
            for i in range(j + 1):
                H[i, j] = np.vdot(V[i], wv); wv = wv - H[i, j] * V[i]
            for i in range(j + 1):                      # one reorthogonalisation pass (tight tolerances)
                hh = np.vdot(V[i], wv); H[i, j] += hh; wv = wv - hh * V[i]
            H[j + 1, j] = np.linalg.norm(wv)
            V.append(wv / H[j + 1, j] if abs(H[j + 1, j]) > 0 else wv)
            for i in range(j):                          # unitary complex Givens G = [[conj c, conj s], [-s, c]]
                t = np.conj(cs[i]) * H[i, j] + np.conj(sn[i]) * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            rr = np.sqrt(abs(H[j, j]) ** 2 + abs(H[j + 1, j]) ** 2)
            cs[j], sn[j] = H[j, j] / rr, H[j + 1, j] / rr
            H[j, j], H[j + 1, j] = rr, 0.0
            g[j + 1] = -sn[j] * g[j]; g[j] = np.conj(cs[j]) * g[j]
            k = j + 1
            if abs(g[j + 1]) / bn <= tol or its >= maxit:
                break
        y = np.linalg.solve(np.triu(H[:k, :k]), g[:k])
        x = x + sum(y[i] * Z[i] for i in range(k))
        r = b - Aop(x)


def _cocg(Aop, b, tol, cond=None, maxit=3000):
    """COCG (bilinear x^T y), valid for complex-symmetric S (F1 on a uniform background); breakdown -> its < 0."""
    d = cond if cond is not None else (lambda v: v)
    x = np.zeros_like(b, dtype=complex); r = b.astype(complex).copy()
    z = d(r); p = z.copy(); rz = r @ z
    bn = np.linalg.norm(b); its = 0
    while its < maxit and np.linalg.norm(r) > tol * bn:
        q = Aop(p); its += 1
        pq = p @ q
        if abs(pq) < 1e-300 or not np.isfinite(pq):
            return x, -its, np.linalg.norm(r) / bn
        al = rz / pq
        x = x + al * p; r = r - al * q
        z = d(r); rz2 = r @ z
        p = z + (rz2 / rz) * p; rz = rz2
    return x, its, np.linalg.norm(r) / bn


def solve_shifted(co, r, q, inner="direct", tol=1e-10, method="gmres", cond="auto", restart=30, maxit=3000,
                  shift_obj=None):
    """x = (B - r I)^-1 q by the elimination.  inner 'direct': exact LU of the assembled scalar S (verification);
    'krylov': GMRES (default) or COCG on S matrix-free; cond = 'auto' (Jacobi for F1, none for F2: the Jacobi diagonal
    below omits the nested P^-1 terms and measured worse than none on F2) | 'jacobi' | None | callable(v)->C^-1 v (hook).
    Returns x (3,N) complex and info {its, rel_res, n_S, n_P}."""
    sh = shift_obj if shift_obj is not None else _Shift(co, r)
    n0S, n0P = sh.n_S, sh.n_P
    q = np.asarray(q, complex)
    b = sh.rhs(q)
    info = {}
    if inner == "direct":
        S = sh.Smat()
        m = spla.splu(S).solve(b) if sp.issparse(S) else np.linalg.solve(S, b)
        info.update(its=0, rel_res=float(np.linalg.norm(sh.S(m) - b) / max(np.linalg.norm(b), 1e-300)))
    elif inner == "krylov":
        if cond == "auto":
            cond = "jacobi" if co.a22_zero else None
        if cond == "jacobi":
            dg = sh.jacobi_diag()
            C = lambda v: v / dg  # noqa: E731
        else:
            C = cond
        if method == "cocg":
            m, its, rel = _cocg(sh.S, b, tol, C, maxit)
        else:
            m, its, rel = _gmres(sh.S, b, tol, C, restart, maxit)
        info.update(its=int(its), rel_res=float(rel))
    else:
        raise ValueError(inner)
    x = sh.back(q, m)
    info.update(n_S=sh.n_S - n0S, n_P=sh.n_P - n0P)
    return x, info


def mu_inv(co, q, ws, inner="direct", tol=1e-10, mode="two", **kw):
    """mu(B)^-1 q by partial fractions over ws.mu_roots (never by an LU of mu(B)).  mode 'two' | 'conj' (real q only).
    Returns z (real (3,N) if q is real) and info {its: [...], n_S, n_P}."""
    r1, r2 = ws.mu_roots
    a2 = ws.a2
    q = np.asarray(q)
    if mode == "conj":
        assert np.isrealobj(q), "mode 'conj' needs a real right-hand side"
        x1, i1 = solve_shifted(co, r1, q, inner, tol, **kw)
        z = np.imag(x1) / (a2 * np.imag(r1))
        return z, {"its": [i1["its"]], "n_S": i1["n_S"], "n_P": i1["n_P"], "rel_res": [i1["rel_res"]]}
    x1, i1 = solve_shifted(co, r1, q, inner, tol, **kw)
    x2, i2 = solve_shifted(co, r2, q, inner, tol, **kw)
    z = (x1 - x2) / (a2 * (r1 - r2))
    if np.isrealobj(q):
        z_imag = float(np.max(np.abs(z.imag)) / max(np.max(np.abs(z.real)), 1e-300))
        z = z.real
    else:
        z_imag = None
    return z, {"its": [i1["its"], i2["its"]], "n_S": i1["n_S"] + i2["n_S"], "n_P": i1["n_P"] + i2["n_P"],
               "rel_res": [i1["rel_res"], i2["rel_res"]], "imag_residue": z_imag}


# ----------------------------------------------------------------------------------------------- verification
def euler_flux_jac(rho, u, p, gam=GAM):
    """Exact Euler flux Jacobian in conserved variables at (rho, u, p)."""
    H = gam * p / ((gam - 1) * rho) + 0.5 * u * u
    return np.array([[0, 1, 0],
                     [(gam - 3) / 2 * u * u, (3 - gam) * u, gam - 1],
                     [u * ((gam - 1) / 2 * u * u - H), H - (gam - 1) * u * u, gam * u]], float)


def self_test():
    out = {}
    # F2(w=0) == Euler flux Jacobian; F2(u=0) == F1; boost identity for random w
    errs = []
    for (rho, u, p) in ((1.0, 0.3, 0.6), (0.7, -0.55, 1.3), (2.0, 0.9, 0.2)):
        A = ahat_cells(np.array([rho]), np.array([u]), np.array([p]), np.array([0.0]), "F2")[0]
        errs.append(np.max(np.abs(A - euler_flux_jac(rho, u, p))))
    out["F2_w0_vs_euler_jac"] = float(max(errs))
    rho, p = np.array([1.3]), np.array([0.8])
    out["F2_u0_vs_F1"] = float(np.max(np.abs(ahat_cells(rho, 0 * rho, p, 0.4 + 0 * rho, "F2")
                                             - ahat_cells(rho, 0 * rho, p, 0.4 + 0 * rho, "F1"))))
    errs = []
    for w in (0.0, 0.3, 0.97, 1.0):
        u = 0.45
        A0 = ahat_cells(rho, 0 * rho, p, w + 0 * rho, "F1")[0]
        T = np.array([[1, 0, 0], [-u, 1, 0], [u * u / 2, -u, 1]])
        A2 = np.linalg.solve(T, (A0 + u * np.eye(3)) @ T)
        errs.append(np.max(np.abs(A2 - ahat_cells(rho, u + 0 * rho, p, w + 0 * rho, "F2")[0])))
    out["F2_boost_identity"] = float(max(errs))
    return out


def states(N, rng):
    """Named verification states (3, N): random smooth positive; real E13/E18 states."""
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    d = np.minimum(np.abs(x - 0.5), 1 - np.abs(x - 0.5))
    out = {}

    def smooth(a):
        c = rng.standard_normal(6) * a / np.arange(1, 7)
        ph = rng.uniform(0, 2 * np.pi, 6)
        return sum(c[k] * np.sin(2 * np.pi * (k + 1) * x + ph[k]) for k in range(6))
    out["random_rest"] = (EH.cons(1 + smooth(0.2), smooth(0.05), 0.6 * (1 + smooth(0.2))), 30.0)
    out["random_flow0.7"] = (EH.cons(1 + smooth(0.2), 0.7 + smooth(0.1), 0.6 * (1 + smooth(0.2))), 30.0)
    out["random_rough"] = (EH.cons(1 + 0.2 * rng.uniform(-1, 1, N), 0.3 + 0.2 * rng.uniform(-1, 1, N),
                                   0.6 * (1 + 0.2 * rng.uniform(-1, 1, N))), 30.0)
    out["spot_mach0.3"] = (EH.cons(1 + 0.2 * np.exp(-(d / 0.05) ** 2), 0.3 * np.ones(N), 0.6 * np.ones(N)), 30.0)
    k = 2 * np.pi * max(N // 32, 1)
    a = 1e-2
    ph = np.cos(k * x)
    out["wave2m_mach0.3"] = (EH.cons(1 + a * ph, 0.3 + a * ph, 0.6 + a * ph), 30.0)
    T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
    rho = 6e-4 / (RGAS * T)
    out["heater_rest"] = (EH.cons(rho, 0 * x, 6e-4 * np.ones(N)), None)          # kap0 = 0.216 (E13 heater)
    return out


def kap0_for_rh(U, dx, r_h):
    """kap0 such that |lambda_heat|max dx / c_max = r_h at the state (|lambda|max from the stencil's grid-scale value
    (14/3) kf / (dx^2 rho c_v), max over cells)."""
    if r_h == 0:
        return 0.0
    rho, u, p = EH.prim(U)
    T = p / (rho * RGAS)
    c = np.sqrt(GAM * p / rho)
    lam1 = np.max((14.0 / 3.0) * T ** 3 / (dx ** 2 * rho * CV))      # kap0 = 1, kf ~ T^3 at the cell
    return float(r_h * np.max(c) / dx / lam1)


def verify(out_dir):
    ws = WTS.WeightSet.from_env()
    rng = np.random.default_rng(20261009)
    res = {"weights": ws.name, "self_test": self_test(), "cells": []}
    r1, r2 = ws.mu_roots
    worst = {"shift": 0.0, "mu": 0.0, "conj_vs_two": 0.0, "S_resid": 0.0, "krylov": 0.0}
    for N in (64, 128, 256):
        dx = 1.0 / N
        for sname, (U, rh) in states(N, rng).items():
            rho, u, p = EH.prim(U)
            smax = float(np.max(np.abs(u) + np.sqrt(GAM * p / rho)))
            kap0 = 0.216 if rh is None else kap0_for_rh(U, dx, rh)
            for cfl in (0.5, 2.0, 8.0, 16.0):
                dt = cfl * dx / smax
                for kind in ("F1", "F2"):
                    for wmode in ("hc", "ad"):
                        co = build_lac(U, dt, dx, kind, ws, kap0=kap0 if wmode == "hc" else 0.0)
                        Bd = B_sparse(co).toarray()
                        I3 = np.eye(3 * N)
                        q = rng.standard_normal((3, N))
                        cell = {"N": N, "state": sname, "cfl": cfl, "dt": dt, "kind": kind, "w": wmode,
                                "w_mean": float(co.w.mean()), "w_max": float(co.w.max())}
                        # B matvec vs matrix
                        cell["Bmv_err"] = float(np.linalg.norm(B_matvec(co, q).ravel() - Bd @ q.ravel())
                                                / np.linalg.norm(Bd @ q.ravel()))
                        for rn, r in (("r1", r1), ("r2", r2)):
                            xd = np.linalg.solve(Bd - r * I3, q.ravel().astype(complex))
                            xe, inf = solve_shifted(co, r, q, "direct")
                            e = np.linalg.norm(xe.ravel() - xd) / np.linalg.norm(xd)
                            cell["shift_err_" + rn] = float(e)
                            cell["S_resid_" + rn] = inf["rel_res"]
                            worst["shift"] = max(worst["shift"], e)
                            worst["S_resid"] = max(worst["S_resid"], inf["rel_res"])
                        # Krylov path (GMRES, tight) vs dense, one shift, N <= 128 to bound wall
                        if N <= 128:
                            xd = np.linalg.solve(Bd - r1 * I3, q.ravel().astype(complex))
                            xk, ik = solve_shifted(co, r1, q, "krylov", tol=1e-13)
                            ek = np.linalg.norm(xk.ravel() - xd) / np.linalg.norm(xd)
                            cell["krylov_err_r1"] = float(ek); cell["krylov_its_r1"] = ik["its"]
                            worst["krylov"] = max(worst["krylov"], ek)
                        # mu^-1 by partial fractions vs dense solve of mu(B)
                        muB = I3 - ws.a1 * Bd + ws.a2 * (Bd @ Bd)
                        zd = np.linalg.solve(muB, q.ravel())
                        z2, _ = mu_inv(co, q, ws, "direct", mode="two")
                        z1, _ = mu_inv(co, q, ws, "direct", mode="conj")
                        em = np.linalg.norm(z2.ravel() - zd) / np.linalg.norm(zd)
                        ec = np.linalg.norm(z1.ravel() - z2.ravel()) / np.linalg.norm(z2)
                        cell["mu_err"] = float(em); cell["conj_vs_two"] = float(ec)
                        cell["cond_muB"] = float(np.linalg.cond(muB)) if N == 64 else None
                        worst["mu"] = max(worst["mu"], em)
                        worst["conj_vs_two"] = max(worst["conj_vs_two"], ec)
                        res["cells"].append(cell)
            print("N=%d %s done; worst so far %s" % (N, sname, {k: "%.1e" % v for k, v in worst.items()}), flush=True)
    res["worst"] = worst
    res["pass_1e-12"] = bool(worst["shift"] <= 1e-12)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, "t6_f2_elim_verify.json"), "w"), indent=1)
    md = ["# T6: F1 / F2 shifted-solve elimination vs the dense 3N x 3N solve", "",
          "Run: code/t6_f2_elim.py (no march). Weight set: %s; shifts r1,2 = %.15f +- %.15fi." % (ws.name, r1.real, r1.imag),
          "States: random smooth (rest, Mach ~0.7), random rough (cellwise uniform noise 20 %%, Mach ~0.3), E13 spot "
          "(Mach 0.3), smooth wave in a Mach-0.3 flow (amplitude 1e-2), E13 heater (kap0 0.216); heat ratio r_h = 30 "
          "from the code stencil ('hc' = heat-consistent w) or w = 0 ('ad'). CFL = (c+|u|)max dt/dx in {0.5, 2, 8, 16}; "
          "N = 64, 128, 256 (dx = 1/N). Right-hand sides: standard normal (fixed seed).", "",
          "Self test: F2(w=0) vs exact Euler flux Jacobian %.1e; F2(u=0) vs F1 %.1e; boost identity %.1e." % (
              res["self_test"]["F2_w0_vs_euler_jac"], res["self_test"]["F2_u0_vs_F1"], res["self_test"]["F2_boost_identity"]),
          "", "Worst over all %d cells: shifted solve (direct elimination) vs dense %.2e; scalar S residual %.2e; "
          "GMRES(30)+Jacobi at tol 1e-13 vs dense (N <= 128) %.2e; mu^-1 by partial fractions vs dense mu(B) solve %.2e; "
          "one-solve 'conj' form vs two-solve form %.2e. PASS (<= 1e-12): %s" % (
              len(res["cells"]), worst["shift"], worst["S_resid"], worst["krylov"], worst["mu"], worst["conj_vs_two"],
              res["pass_1e-12"]), "",
          "| N | state | CFL | form | w | w mean | shift err r1 / r2 | GMRES err (its) | mu^-1 err | conj vs two |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        md.append("| %d | %s | %g | %s | %s | %.3f | %.1e / %.1e | %s | %.1e | %.1e |" % (
            c["N"], c["state"], c["cfl"], c["kind"], c["w"], c["w_mean"], c["shift_err_r1"], c["shift_err_r2"],
            ("%.1e (%d)" % (c["krylov_err_r1"], c["krylov_its_r1"])) if "krylov_err_r1" in c else "-",
            c["mu_err"], c["conj_vs_two"]))
    open(os.path.join(out_dir, "t6_f2_elim_verify.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    return res


if __name__ == "__main__":
    t0 = time.perf_counter()
    r = verify(os.path.join(E28, "results", "T6"))
    print(json.dumps(r["worst"]), r["pass_1e-12"], r["self_test"], "wall %.1f s" % (time.perf_counter() - t0))
