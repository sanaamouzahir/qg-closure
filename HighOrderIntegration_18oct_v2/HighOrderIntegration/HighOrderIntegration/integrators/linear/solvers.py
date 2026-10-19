"""integrators/linear/solvers.py — everything linear: LinearSolver backends (DenseExact, KrylovRational = partial-fraction
action of E(hL)^{-1} with shifted solves), Newton with the counted primitives. Ported unchanged from bench1d/core.py."""
import numpy as np
import scipy.linalg as sla
from scipy.sparse.linalg import LinearOperator, gmres as sp_gmres
import math, time

class LinearSolver:
    """Backend for everything linear. Two implementations: DenseExact and KrylovRational (see below).
    All methods receive matrices/operators built by the integrator through counted primitives."""
    name = 'base'
    def __init__(self, counters): self.c = counters

def _poles_residues(den, num=None):
    """den(x) = sum d_i x^i with simple roots rho_k. 1/den(x) = sum_k A_k/(x - rho_k), A_k = 1/den'(rho_k);
    num(x)/den(x) (deg num < deg den) = sum_k B_k/(x - rho_k), B_k = num(rho_k)/den'(rho_k)."""
    den = np.asarray(den, dtype=float); rho = np.roots(den[::-1]); dden = np.polyval(np.polyder(den[::-1]), rho)
    if num is None: return rho, 1.0 / dden
    num = np.asarray(num, dtype=float); return rho, np.polyval(num[::-1], rho) / dden

class _PFSolver:
    """x = num(X)/den(X) v by partial fractions: sum_k B_k (X - rho_k I)^{-1} v. LU per pole (complex); conjugate pairs
    solved once. Each pole = one factor solve (a complex pair = 2)."""
    def __init__(self, den, X, num=None):
        rho, B = _poles_residues(den, num)
        self.terms = []; done = set()
        n = X.shape[0]
        for k, (r, b) in enumerate(zip(rho, B)):
            if k in done: continue
            if abs(r.imag) < 1e-12 * max(1.0, abs(r)):
                self.terms.append((sla.lu_factor(X - r.real * np.eye(n)), b.real, 1))
            else:
                j = next((m for m in range(len(rho)) if m != k and m not in done and abs(rho[m] - np.conj(r)) < 1e-8 * max(1.0, abs(r))), None)
                if j is not None: done.add(j)
                self.terms.append((sla.lu_factor(X - r * np.eye(n, dtype=complex)), b, 2))
            done.add(k)
        self.nfactors = sum(t[2] for t in self.terms)
    def apply(self, v):
        out = np.zeros_like(v, dtype=float)
        for lu, b, cnt in self.terms:
            y = sla.lu_solve(lu, v.astype(complex) if cnt == 2 else v)
            out = out + (2 * np.real(b * y) if cnt == 2 else (b * y).real)
        return out

def _augmented_phi(A, k):
    """phi_0..phi_k of a dense matrix A by one expm of the (k+1)n augmented matrix (Sidje 1998)."""
    n = A.shape[0]
    B = np.zeros(((k + 1) * n, (k + 1) * n), dtype=np.result_type(A, 1.0))
    B[:n, :n] = A
    for j in range(k): B[j * n:(j + 1) * n, (j + 1) * n:(j + 2) * n] = np.eye(n)
    E = sla.expm(B)
    return [E[:n, j * n:(j + 1) * n] for j in range(k + 1)]   # phi_0 = e^A, phi_j = E[0, j]-block

class DenseExact(LinearSolver):
    """Exact linear algebra: LU for solves, expm for matrix functions. Counts REQUESTS (what a 3-D code would pay):
       heat factor solves (nS), phi actions (nphi), general linear solves (nlin)."""
    name = 'dense'
    def heat_solve(self, I_minus_gL, rhs, nfactors=1):
        """solve (I - gamma*dt*L) x = rhs ; counted as nfactors heat solves (2 for a complex pair)."""
        self.c.nS += nfactors
        return sla.solve(I_minus_gL, rhs)
    def lin_solve(self, A, rhs, kind='newton'):
        """general dense solve; counted as one linear solve request."""
        self.c.nlin += 1
        return sla.solve(A, rhs)
    def begin_newton(self, jac_of_u, chord_at, jmv):
        self._chord_lu = sla.lu_factor(jac_of_u(chord_at)) if chord_at is not None else None
    def newton_solve(self, G, jac_of_u, u, g, precond, jmv=None, chord_at=None):
        if chord_at is not None:
            self.c.nlin += 1; return sla.lu_solve(self._chord_lu, -g)
        return self.lin_solve(jac_of_u(u), -g)
    def shifted_solve(self, matvec, rhs, precond, A=None):
        return self.lin_solve(A, rhs, kind='rosenbrock')
    # phi actions: dense exact, counted as rational actions of degree d_phi
    d_phi = 5
    def phi_apply(self, phis, coeffs, v):
        """sum_k coeffs[k] * phi_k v (phis from phi_matrices); one phi-action request = d_phi heat solves + d_phi L-applications."""
        self.c.nphi += 1; self.c.nS += self.d_phi; self.c.nL += self.d_phi
        return sum(c * (phis[k] @ v) for k, c in coeffs.items())
    def phi_matrices(self, dtL, kmax):
        """phi_0..phi_kmax (dense matrices) of dt*L; forming them is not charged (3-D never forms them); phi_apply is."""
        return _augmented_phi(dtL, kmax)
    def rational_op(self, num_coeffs, den_coeffs, dtL):
        """Reusable action v -> (num/den)(dtL) v. Dense backend: exact dense matrix (formed once, not charged); each
        application is charged deg(den) factor solves (what a partial-fraction evaluation costs)."""
        n = dtL.shape[0]; I = np.eye(n)
        def horner(c):
            R = c[-1] * I
            for ci in reversed(c[:-1]): R = R @ dtL + ci * I
            return R
        W = sla.solve(horner(den_coeffs), horner(num_coeffs)); d = len(den_coeffs) - 1; cnt = self.c
        class _Op:
            nfactors = d
            @staticmethod
            def apply(v):
                cnt.nS += d; return W @ v
        return _Op
    def inv_op(self, den_coeffs, dtL):
        """Reusable action v -> den(dtL)^{-1} v (the SHARED denominator of every weight of a rational HEM step).
        Dense backend: the inverse is formed once (not charged); each application is charged deg(den) factor solves,
        exactly what the partial-fraction evaluation sum_k A_k (dtL - rho_k)^{-1} v costs in a 3-D code."""
        n = dtL.shape[0]; I = np.eye(n); R = den_coeffs[-1] * I
        for ci in reversed(den_coeffs[:-1]): R = R @ dtL + ci * I
        Einv = sla.inv(R); d = len(den_coeffs) - 1; cnt = self.c
        class _Op:
            nfactors = d; mat = Einv
            @staticmethod
            def apply(v):
                cnt.nS += d; return Einv @ v
        return _Op
    def rational_action(self, num_coeffs, den_coeffs, dtL, v):
        """(num(dtL)/den(dtL)) v, dense: exact evaluation. counted as deg(den) heat solves + deg(num) L-applications."""
        pf = _PFSolver(den_coeffs, dtL, num=num_coeffs if len(num_coeffs) < len(den_coeffs) else None)
        self.c.nS += pf.nfactors
        if len(num_coeffs) >= len(den_coeffs): raise ValueError("rational_action: deg num must be < deg den")
        return pf.apply(v)

# ----------------------------------------------------------------------------------------------------------
def newton(G, jac_of_u, u0, lin, tol=1e-9, maxit=60, counters=None, precond=None, jmv=None, chord_at=None, theta=0.5, fixed_iters=None, stop_fn=None, trace=None, solver='newton', picard_rate=0.5):
    """Newton for G(u) = 0. Dense backend: du = J^{-1}(-g); Krylov backend: GMRES with the tangent jmv(u, v) and the
    preconditioner spec 'precond' = ('shiftL', gamma_h, L) or ('poly', den_coeffs, X) or None.
    Modified Newton with refresh (what production stiff solvers do): the Jacobian is frozen at chord_at (= u_n);
    when the contraction ||du_k||/||du_{k-1}|| exceeds theta the Jacobian is re-frozen at the current iterate.
    Scale-free stopping rule: ||du|| <= tol (1 + ||u||)."""
    u = u0.copy(); nu = 1.0 + np.linalg.norm(u)
    g = G(u); ng = np.linalg.norm(g); uc = chord_at; lin.begin_newton(jac_of_u, uc, jmv); prev = None
    if fixed_iters is not None:      # predictor-corrector mode: exactly this many Newton corrections, no tolerance
        for it in range(fixed_iters):
            if counters is not None: counters.nnewton += 1
            du = lin.newton_solve(G, jac_of_u, u, g, precond, jmv, uc); u = u + du
            if it + 1 < fixed_iters: g = G(u)
        return u, fixed_iters
    if stop_fn is not None:          # estimator-coupled corrections: stop when stop_fn(u, du, it, |du_prev|) says so
        # solver='picard': functional iteration u <- u - G(u) (no linear solve; the W-form operator is ~I when L is taken
        # at the predictor); 'hybrid': Picard, switching to Newton-GMRES as soon as the observed contraction exceeds picard_rate.
        nd_prev = 0.0; mode = 'picard' if solver in ('picard', 'hybrid') else 'newton'
        for it in range(maxit):
            if counters is not None: counters.nnewton += 1
            if mode == 'picard':
                du = -g
                if counters is not None: counters.npicard = getattr(counters, 'npicard', 0) + 1
            else:
                du = lin.newton_solve(G, jac_of_u, u, g, precond, jmv, uc)
            u = u + du; nd = np.linalg.norm(du)
            if trace is not None: trace.append(nd)
            if mode == 'picard' and solver == 'hybrid' and nd_prev > 0 and nd > picard_rate * nd_prev:
                mode = 'newton'
                if counters is not None: counters.nswitch = getattr(counters, 'nswitch', 0) + 1
            if stop_fn(u, du, it, nd_prev) or nd <= tol * nu: return u, it + 1
            nd_prev = nd; g = G(u)
        return u, maxit
    for it in range(maxit):
        if counters is not None: counters.nnewton += 1
        du = lin.newton_solve(G, jac_of_u, u, g, precond, jmv, uc)
        nd = np.linalg.norm(du)
        if trace is not None: trace.append(nd)
        if nd <= tol * nu:
            return u + du, it + 1
        # damped Newton: backtrack on the residual norm (Armijo-type), at most 5 halvings
        alpha = 1.0; g_new = G(u + du); ng_new = np.linalg.norm(g_new)
        while ng_new > (1 - 1e-4 * alpha) * ng and alpha > 1 / 32:
            alpha *= 0.5; g_new = G(u + alpha * du); ng_new = np.linalg.norm(g_new)
            if counters is not None: counters.nbacktrack = getattr(counters, 'nbacktrack', 0) + 1
        u = u + alpha * du; g, ng = g_new, ng_new; nd = alpha * nd
        if uc is not None and prev is not None and nd > theta * prev:     # slow: refresh the Jacobian here
            uc = u.copy(); lin.begin_newton(jac_of_u, uc, jmv); prev = None
            if counters is not None: counters.njacref += 1
        else:
            prev = nd
    raise RuntimeError(f"Newton failed to converge in {maxit} iterations: |du| = {nd:.2e}")

class KrylovRational(DenseExact):
    """Production-like backend: Newton systems by Jacobian-free GMRES (matvec = finite difference of G, 1 G-evaluation per
    Krylov vector, preconditioner = heat solves), Rosenbrock shifted systems by GMRES with tangents. Matrix functions
    stay exact (dense) but are COUNTED as rational actions (d_phi heat solves + d_phi L-applications per action)."""
    name = 'krylov'
    def __init__(self, counters, rtol=1e-9, restart=None, maxiter=4):
        super().__init__(counters); self.rtol, self.restart, self.maxiter = rtol, restart, maxiter
    def _precond(self, precond, n):
        if precond is None: return None
        kind = precond[0]
        if kind == 'shiftL':
            _, gh, L = precond; Mf = sla.lu_factor(np.eye(n) - gh * L); cnt = 1
        elif kind == 'poly':
            _, den, X = precond; pf = _PFSolver(den, X); cnt = pf.nfactors
            def apply_pf(v):
                self.c.nS += cnt; return pf.apply(v)
            return LinearOperator((n, n), matvec=apply_pf, dtype=float)
        elif kind == 'chordJ':
            # (I - a h J)(I - conj(a) h J) with the FULL Jacobian J (the x = 0 factorisation of the W-form operator,
            # a = 0.3021 + 0.1837i): two complex shifted solves with J per application, counted as nSJ (not heat solves).
            _, a, hJ = precond; lu = sla.lu_factor(np.eye(n) - a * hJ)
            def apply_cj(v):
                self.c.nSJ += 2; w = sla.lu_solve(lu, v.astype(complex)); w = sla.lu_solve(lu, np.conj(w)); return np.real(w)
            return LinearOperator((n, n), matvec=apply_cj, dtype=float)
        else: raise ValueError(kind)
        def apply(v):
            self.c.nS += cnt; return sla.lu_solve(Mf, v)
        return LinearOperator((n, n), matvec=apply, dtype=float)
    def _gmres(self, op, rhs, M):
        n = rhs.size; it = [0]
        def cb(r): it[0] += 1
        rs = self.restart or n     # full GMRES (no restart) by default: the Krylov count is then the true dimension needed
        x, info = sp_gmres(op, rhs, M=M, rtol=self.rtol, atol=0.0, restart=rs, maxiter=self.maxiter, callback=cb, callback_type='pr_norm')
        self.c.nkry += it[0]
        if info != 0: raise RuntimeError(f"GMRES did not converge (info={info})")
        return x
    def begin_newton(self, jac_of_u, chord_at, jmv): pass
    def newton_solve(self, G, jac_of_u, u, g, precond, jmv=None, chord_at=None):
        """jmv(u, v): the exact Jacobian action built from counted tangents (what a 3-D code applies), evaluated at
        chord_at if given (modified Newton); if absent, a finite difference of G is used (rtol relaxed to 1e-7)."""
        n = u.size; nu = np.linalg.norm(u)
        if jmv is not None:
            uc = chord_at if chord_at is not None else u
            matvec = lambda v: jmv(uc, v); rtol = self.rtol
        else:
            def matvec(v):
                nv = np.linalg.norm(v)
                if nv == 0: return np.zeros_like(v)
                eps = 1e-7 * (1.0 + nu) / nv
                return (G(u + eps * v) - g) / eps
            rtol = max(self.rtol, 1e-7)
        op = LinearOperator((n, n), matvec=matvec, dtype=float)
        saved = self.rtol; self.rtol = rtol
        try: return self._gmres(op, -g, self._precond(precond, n))
        finally: self.rtol = saved
    def rational_op(self, num_coeffs, den_coeffs, dtL):
        """Partial-fraction action (the production form): d complex/real factor solves per application, charged as such."""
        pf = _PFSolver(den_coeffs, dtL, num=num_coeffs); cnt = self.c; d = pf.nfactors
        class _Op:
            nfactors = d
            @staticmethod
            def apply(v):
                cnt.nS += d; return pf.apply(v)
        return _Op
    def inv_op(self, den_coeffs, dtL):
        """den(dtL)^{-1} v by partial fractions (the production form): one factor solve per real pole, two per complex pair.
        A denominator with one repeated real root (1 - g x)^d is applied as d solves of the same factor (power form)."""
        from math import comb
        den = np.asarray(den_coeffs, dtype=float); d = len(den) - 1; g = -den[1] / (d * den[0]) if d > 0 else 0.0
        if d > 1 and np.max(abs(den - den[0] * np.array([comb(d, i) * (-g) ** i for i in range(d + 1)]))) < 1e-10 * max(1.0, abs(den).max()):
            # den(x) = den_0 (1 - g x)^d: a d-fold real pole (a numerically computed d-fold root would be scattered by eps^(1/d))
            n = dtL.shape[0]; cnt = self.c
            lu = sla.lu_factor(np.eye(n) - g * dtL); fac = 1.0 / den[0]
            class _Op:
                nfactors = d; mat = None
                @staticmethod
                def apply(v):
                    cnt.nS += d; w = v
                    for _ in range(d): w = sla.lu_solve(lu, w)
                    return fac * w
            return _Op
        pf = _PFSolver(den_coeffs, dtL); cnt = self.c; d = pf.nfactors
        class _Op:
            nfactors = d; mat = None
            @staticmethod
            def apply(v):
                cnt.nS += d; return pf.apply(v)
        return _Op
    def shifted_solve(self, matvec, rhs, precond):
        """general shifted system A x = rhs with A given as a matvec (Rosenbrock); counted through the matvec's own tangents."""
        n = rhs.size
        return self._gmres(LinearOperator((n, n), matvec=matvec, dtype=float), rhs, self._precond(precond, n))

