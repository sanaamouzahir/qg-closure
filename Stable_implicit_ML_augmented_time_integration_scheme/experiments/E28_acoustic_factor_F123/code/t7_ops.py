"""E28 T7: the dissipation-matched acoustic operator (candidate (a)) on real 1D states, its shifted solve, mu^-1.

Candidate (a) (one change from T6's L_ac: the derivative):
    L_ac x = -D6(Ahat x) + (1/(60 dx)) delta6(|Ahat| x)
  Ahat cellwise from t6_f2_elim.ahat_cells (kind 'F1' at rest / 'F2' boosted; w heat-consistent, or 0 = adiabatic),
  |Ahat| = R |Lambda| R^-1 cellwise (Roe matrix of Ahat itself), delta6 = 6th undivided central difference
  (x_{i-3} - 6 x_{i-2} + 15 x_{i-1} - 20 x_i + 15 x_{i+1} - 6 x_{i+2} + x_{i+3}).  Flux form (coefficients inside both
  derivatives, as T6's -D6(Ahat x)); its constant-coefficient symbol is -(i s6 Ahat + d6 |Ahat|)/dx = the
  linear-weight upwind-5 flux-split derivative, i.e. J's acoustic block exactly when w = 0 and kind 'F2'.
  B = dt L_ac.

Shifted solve (B - r I) x = q for kind 'F1' (at rest) - EXACT scalar elimination (derived here):
  at rest Ahat0 = [[0,1,0],[al,0,be],[0,et,0]] has eigenvalues 0, +-c_e (c_e^2 = al + be et), so cellwise
  |Ahat0| = Ahat0^2 / c_e = (1/c_e) [[al,0,be],[0,c_e^2,0],[al et,0,be et]].  With pi = al rho + be E (cellwise) the
  rows read
     -r rho - dt D m       + dt Q(pi/c_e)     = q0
     -r m   - dt D pi      + dt Q(c_e m)      = q1
     -r E   - dt D(et m)   + dt Q(et pi/c_e)  = q2          (D = D6, Q = delta6/(60 dx))
  al*row0 + be*row2 is a scalar equation for pi:
     R pi = -(al q0 + be q2) - dt (al D m + be D(et m)),   R = r I - dt [al Q(./c_e) + be Q(et ./c_e)]
  and row1 becomes ONE scalar equation on m with ONE nested R^-1 per application:
     S m = r m - dt Q(c_e m) + dt^2 D R^-1 (al D m + be D(et m)) = -q1 + dt D R^-1 (al q0 + be q2)  ... (sign: see code)
  back-substitution explicit: rho = (-q0 - dt D m + dt Q(pi/c_e))/r, E = (-q2 - dt D(et m) + dt Q(et pi/c_e))/r.
  So F1(a) keeps the "one scalar equation per shift" structure; the price is a nested scalar R^-1 (7-point symmetric
  shifted operator, symbol r + dt c_e d6/dx: |R| >= |r|, condition <= 1 + CFL (16/15) c_e/(c+|u|) / |r|).
  (Central-6 F1 is the special case Q = 0: R = r I, S = I - g^2 D(al D + be D et), T6/E18.)
Kind 'F2' (boosted, |Ahat| full 3x3): no exact variable-coefficient scalar elimination derived; at constant
  coefficients it reduces (rest-frame variables) to one scalar Schur equation with one nested scalar
  K = r - dt(-u D + |u| Q) - c_e^2 dt((c_e - |u|)/c_e^2) Q (see report); here (1D) it is solved by exact sparse complex
  LU of (B - r I) (labelled 'direct').
mu(B)^-1 always by the two shifts r1,2 = ws.mu_roots and partial fractions (t6 identity).
float64 / complex128; no clipping."""
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t6_f2_elim as T6  # noqa: E402  (read-only)

LA = T6.LA
C7 = np.array([1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0])     # delta6 at offsets -3..3


def delta6(v):
    out = np.zeros_like(v)
    for k, c in zip(range(-3, 4), C7):
        out = out + c * np.roll(v, -k)
    return out


def delta6mat(N):
    rows = []
    M = sp.lil_matrix((N, N))
    for i in range(N):
        for k, c in zip(range(-3, 4), C7):
            M[i, (i + k) % N] += c
    return M.tocsr()


def abs_cells(A):
    lam, R = np.linalg.eig(A)
    out = np.einsum("nab,nb,nbc->nac", R, np.abs(lam), np.linalg.inv(R))
    return np.real(out), float(np.max(np.abs(np.imag(lam))))


class LacA:
    """Candidate (a) operator on a real 1D state."""

    def __init__(self, U, dt, dx, kind, ws, kap0=0.0, w=None):
        self.base = T6.build_lac(U, dt, dx, kind, ws, kap0=kap0, w=w)      # Ahat, w (T6 single source)
        self.U, self.dt, self.dx, self.kind, self.ws = U, float(dt), float(dx), kind, ws
        self.N = U.shape[1]
        self.A = self.base.A
        self.absA, self.eig_imag = abs_cells(self.A)
        self.w = self.base.w
        if kind == "F1":
            b = self.base
            self.al, self.be, self.et = b.a(1, 0), b.a(1, 2), b.a(2, 1)
            self.ce = np.sqrt(self.al + self.be * self.et)
        self._Dm = None
        self._Qm = None

    def D(self, v):
        return LA.D6(v, self.dx)

    def Q(self, v):
        return delta6(v) / (60.0 * self.dx)

    @property
    def Dm(self):
        if self._Dm is None:
            self._Dm = LA.D6mat(self.N, self.dx).tocsr()
        return self._Dm

    @property
    def Qm(self):
        if self._Qm is None:
            self._Qm = delta6mat(self.N) / (60.0 * self.dx)
        return self._Qm

    def matvec(self, v):
        Av = np.einsum("nab,bn->an", self.A, v)
        Pv = np.einsum("nab,bn->an", self.absA, v)
        return self.dt * np.stack([-self.D(Av[a]) + self.Q(Pv[a]) for a in range(3)])

    def sparse(self):
        Dm, Qm, dt = self.Dm, self.Qm, self.dt
        blocks = [[dt * (-(Dm @ sp.diags(self.A[:, a, b])) + Qm @ sp.diags(self.absA[:, a, b])) for b in range(3)]
                  for a in range(3)]
        return sp.bmat(blocks).tocsr()


class ShiftF1A:
    """(B - r I) x = q for candidate (a), kind F1, by the exact scalar elimination with nested R^-1."""

    def __init__(self, co, r):
        assert co.kind == "F1"
        self.co, self.r = co, complex(r)
        N, dt = co.N, co.dt
        Qm = co.Qm.astype(complex)
        Rm = self.r * sp.identity(N, dtype=complex) - dt * (sp.diags(co.al) @ Qm @ sp.diags(1.0 / co.ce)
                                                            + sp.diags(co.be) @ Qm @ sp.diags(co.et / co.ce))
        self.Rmat = Rm.tocsc()
        self.Rlu = spla.splu(self.Rmat)
        self.n_S = 0
        self.n_R = 0

    def Rinv(self, v):
        self.n_R += 1
        return self.Rlu.solve(np.asarray(v, complex))

    def pi_of(self, q, m):
        co, dt = self.co, self.co.dt
        return self.Rinv(-(co.al * q[0] + co.be * q[2]) - dt * (co.al * co.D(m) + co.be * co.D(co.et * m)))

    def S(self, m):
        """S m := (row1 with pi(m) at q = 0): -r m - dt D pi(m) + dt Q(c_e m), pi(m) = -R^-1 dt(al D m + be D(et m))."""
        self.n_S += 1
        co, dt = self.co, self.co.dt
        pim = self.Rinv(-dt * (co.al * co.D(m) + co.be * co.D(co.et * m)))
        return -self.r * m - dt * co.D(pim) + dt * co.Q(co.ce * m)

    def rhs(self, q):
        co, dt = self.co, self.co.dt
        piq = self.Rinv(-(co.al * q[0] + co.be * q[2]))
        return q[1] + dt * co.D(piq)

    def Smat(self):
        co, dt, N = self.co, self.co.dt, self.co.N
        Dm, Qm = co.Dm.astype(complex), co.Qm.astype(complex)
        inner = (-dt * (sp.diags(co.al) @ Dm + sp.diags(co.be) @ Dm @ sp.diags(co.et))).toarray()
        Pm = self.Rlu.solve(inner)
        return -self.r * np.eye(N) - dt * (Dm @ Pm) + dt * (Qm @ sp.diags(co.ce)).toarray()

    def back(self, q, m):
        co, dt, r = self.co, self.co.dt, self.r
        pi = self.pi_of(q, m)
        rho = (-q[0] - dt * co.D(m) + dt * co.Q(pi / co.ce)) / r
        E = (-q[2] - dt * co.D(co.et * m) + dt * co.Q(co.et * pi / co.ce)) / r
        return np.stack([rho, m, E])

    def solve(self, q, inner="direct", tol=1e-10, maxit=3000, restart=30):
        q = np.asarray(q, complex)
        b = self.rhs(q)
        if inner == "direct":
            m = np.linalg.solve(self.Smat(), b)
            its = 0
        else:
            m, its, _ = T6._gmres(self.S, b, tol, None, restart, maxit)
        return self.back(q, m), its


class ShiftDirect:
    def __init__(self, Bm, r):
        n = Bm.shape[0]
        self.lu = spla.splu((Bm.astype(complex) - complex(r) * sp.identity(n, dtype=complex)).tocsc())

    def solve(self, q, **kw):
        return self.lu.solve(np.asarray(q, complex).ravel()).reshape(q.shape), 0


def mu_inv(shifts, q, ws, **kw):
    r1, r2 = ws.mu_roots
    x1, _ = shifts[0].solve(q, **kw)
    x2, _ = shifts[1].solve(q, **kw)
    return np.real((x1 - x2) / (ws.a2 * (r1 - r2)))
