"""integrators/linear/solvers.py — everything linear: LinearSolver backends (DenseExact, KrylovRational = partial-fraction
action of E(hL)^{-1} with shifted solves), Newton with the counted primitives. Ported unchanged from bench1d/core.py."""
import numpy as np
import scipy.linalg as sla
from scipy.sparse.linalg import LinearOperator, gmres as sp_gmres
import math, time
from ...equations.banded_operator import as_dense, BandedOperator
from ...benchmark import ledger as LG

# ---- cost ledger (cost lane, Ledger API v1, 21 Oct): exact primitive counts; NO change to any numerics ----
# Keys charged in this file: dense_lu[n=N,r|c], dense_solve[n=N,r|c], dot/axpy/caxpy/norm/scale[n=N], expm_phi[m=M,k=K],
# gmres_small[m=J]. Components pushed: 'einv' (E^-1 / rational op construction + application), 'precond_build'
# (GMRES preconditioner construction), 'gmres' (the whole GMRES solve), 'phi' (a whole phi-action). The old counters
# (nS, nlin, nSJ, nkry, nphi, nkryphi, t_phi) are untouched.
GMRES_COUNTS_SCIPY = '1.13.1'      # the scipy whose gmres (_isolve/iterative.py) the GMRES op counts were derived from

def _rc(*dts):
    return 'c' if any(np.issubdtype(np.dtype(d), np.complexfloating) for d in dts) else 'r'

def _dense_lu(A):
    """sla.lu_factor(A), charged dense_lu[n, r|c] (atomic)"""
    if LG.active() is None: return sla.lu_factor(A)
    with LG.atomic(f'dense_lu[n={A.shape[0]},{_rc(A.dtype)}]'): return sla.lu_factor(A)

def _dense_solve(lu, b):
    """sla.lu_solve(lu, b), charged dense_solve[n, r|c] (atomic)"""
    if LG.active() is None: return sla.lu_solve(lu, b)
    with LG.atomic(f'dense_solve[n={lu[0].shape[0]},{_rc(lu[0].dtype, np.asarray(b).dtype)}]'): return sla.lu_solve(lu, b)

def _charge_direct(A, b):
    """sla.solve(A, b) = one dense LU + one dense solve"""
    if LG.active() is None: return
    A = np.asarray(A); rc = _rc(A.dtype, np.asarray(b).dtype); n = A.shape[0]
    LG.charge(f'dense_lu[n={n},{rc}]'); LG.charge(f'dense_solve[n={n},{rc}]')

def pf_combination_charge(cnt, n):
    """the partial-fraction combination of one term: real term out + (b*y).real = 1 axpy[n]; complex pair term
    out + 2*Re(b*y) (incl. the astype(complex) of v) = 1 caxpy[n]"""
    LG.charge(f'caxpy[n={n}]' if cnt == 2 else f'axpy[n={n}]')

def gmres_charges(events, n, b_nonzero=True):
    """exact op counts of one scipy gmres call (scipy 1.13.1 _isolve/iterative.py gmres, x0 = None, callback_type =
    'pr_norm') decoded from its event log: 'A' = matvec, 'M' = psolve (logged only when a preconditioner is given), 'cb'
    = the per-inner-iteration callback. Returns {key: count} of the VECTOR OPS and small work only (the matvec / psolve
    themselves are charged by the primitives they call).
      setup: norm(b); if b != 0: norm(psolve(b)) and, at iteration 0, norm(r) (r = b.copy(), x0 = 0: no matvec)
      cycle start: psolve(r), 1 norm, 1 scale
      inner iteration col (j = col + 1 basis vectors): matvec, psolve, 2 norms (h0, h1), j dots + j axpys (MGS),
        1 scale (charged always: the exact-breakdown skip h1 <= eps h0 is not visible in the log), 1 gmres_small[m=j]
        (j-1 Givens rotations + lartg + the S update)
      cycle end with k inner iterations: k axpys (x += y @ v, a gemv ~ k axpys), 1 residual matvec, 1 axpy (b - A x),
        1 norm. The back-substitution (O(k^2) scalars) is not charged separately."""
    c = {}
    def add(key, k=1):
        if k: c[key] = c.get(key, 0) + k
    add(f'norm[n={n}]')
    if not b_nonzero: return c
    hasM = 'M' in events
    i = 0
    if hasM:
        assert events[0] == 'M', events[:3]; i = 1
    add(f'norm[n={n}]', 2)                        # norm(psolve(b)) + norm(r) at iteration 0
    N = len(events)
    while i < N:                                  # one restart cycle
        if hasM:
            assert events[i] == 'M', (i, events[i]); i += 1
        add(f'norm[n={n}]'); add(f'scale[n={n}]')
        col = 0
        while True:
            assert events[i] == 'A', (i, events[i]); i += 1
            j = i + (1 if hasM else 0)
            if j < N and events[j] == 'cb':           # inner iteration
                if hasM:
                    assert events[i] == 'M'; i += 1
                i += 1; col += 1
                add(f'norm[n={n}]', 2); add(f'dot[n={n}]', col); add(f'axpy[n={n}]', col); add(f'scale[n={n}]')
                add(f'gmres_small[m={col}]')
            else:                                      # residual matvec: cycle end
                assert col > 0, 'gmres event log: residual matvec with no inner iteration'
                add(f'axpy[n={n}]', col + 1); add(f'norm[n={n}]')
                break
    return c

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
        X = as_dense(X); rho, B = _poles_residues(den, num)
        self.terms = []; done = set()
        n = X.shape[0]
        for k, (r, b) in enumerate(zip(rho, B)):
            if k in done: continue
            if abs(r.imag) < 1e-12 * max(1.0, abs(r)):
                self.terms.append((_dense_lu(X - r.real * np.eye(n)), b.real, 1))
            else:
                j = next((m for m in range(len(rho)) if m != k and m not in done and abs(rho[m] - np.conj(r)) < 1e-8 * max(1.0, abs(r))), None)
                if j is not None: done.add(j)
                self.terms.append((_dense_lu(X - r * np.eye(n, dtype=complex)), b, 2))
            done.add(k)
        self.nfactors = sum(t[2] for t in self.terms)
    def apply(self, v):
        out = np.zeros_like(v, dtype=float)
        for lu, b, cnt in self.terms:
            y = _dense_solve(lu, v.astype(complex) if cnt == 2 else v)
            out = out + (2 * np.real(b * y) if cnt == 2 else (b * y).real)
            pf_combination_charge(cnt, v.size)
        return out

def _augmented_phi(A, k):
    """phi_0..phi_k of a dense matrix A by one expm of the (k+1)n augmented matrix (Sidje 1998)."""
    n = A.shape[0]
    B = np.zeros(((k + 1) * n, (k + 1) * n), dtype=np.result_type(A, 1.0))
    B[:n, :n] = A
    for j in range(k): B[j * n:(j + 1) * n, (j + 1) * n:(j + 2) * n] = np.eye(n)
    E = sla.expm(B)
    return [E[:n, j * n:(j + 1) * n] for j in range(k + 1)]   # phi_0 = e^A, phi_j = E[0, j]-block

class PhiNotConverged(RuntimeError):
    """a phi-action whose shift-and-invert Krylov basis reached phi_mmax (< n) without two successive actions agreeing to
    phi_tol: the run FAILS (protocols.run_one: nfail, fail message, stable = False); an unconverged action is never returned"""

class _PhiOp:
    """what phi_matrices returns on the Krylov / Banded back-ends: the operator, kmax and a one-vector Krylov cache"""
    def __init__(self, A, kmax): self.A = A; self.kmax = kmax; self.cache = None; self.n = A.shape[0]

class _DenseShiftFactor:
    """(I - gamma A)^{-1} by one dense LU (the Krylov back-end's factor for the phi-actions; the Banded back-end overrides)"""
    def __init__(self, A, gamma):
        A = as_dense(A); self.lu = _dense_lu(np.eye(A.shape[0], dtype=np.result_type(A, 1.0)) - gamma * A)
    def apply(self, b): return _dense_solve(self.lu, b)

class _SIPhi:
    """phi-actions sum_k c_k phi_k(A) v by SHIFT-AND-INVERT Arnoldi (van den Eshof & Hochbruck 2006; Moret & Novati 2004):
    Krylov space of S = (I - gamma A)^{-1}, f(A) v ~ beta V_m f(A_m) e_1, A_m = (I - H_m^{-1}) / gamma, phi_k(A_m) by the
    augmented exponential of the small matrix; m grows until two successive actions agree to phi_tol. Shared by the
    Krylov and Banded back-ends (v5; moved here from banded.py at the merge so both run the same algorithm).
    COUNTS (R13, Sanaa 19 Oct night: count the REQUEST exactly, price it by MEASUREMENT): nphi += 1 per action (the priced
    primitive: C = ... + w_phi nphi, w_phi = mean t_phi / mean t_f measured per run, or the declared C_5 weight d_phi = 5);
    every Krylov vector (one shifted solve (I - gamma A) x = b) is recorded in nkryphi, RECORD ONLY, never priced and never
    added to nS; no L-application is counted; a cached basis (same v, other coefficients) builds no vector.
    The small m x m exponentials are not an f / J / L / S primitive and are not charged.
    Robustness: a non-finite v raises FloatingPointError at once; reaching phi_mmax (< n) unconverged raises PhiNotConverged."""
    phi_tol, phi_gamma, phi_mmax = 1e-12, 0.5, 120
    def _si_factor(self, A, gamma): return _DenseShiftFactor(A, gamma)
    def phi_matrices(self, dtL, kmax): return _PhiOp(dtL, kmax)
    def phi_dense(self, phis):
        """dense phi matrices (dense Newton path of the exponential multistep schemes only; never on the counted path)"""
        return _augmented_phi(as_dense(phis.A), phis.kmax) if isinstance(phis, _PhiOp) else phis
    def phi_apply(self, phis, coeffs, v):
        """sum_k coeffs[k] phi_k(A) v; one request counted (nphi) and timed (t_phi); its Krylov vectors go to nkryphi (record)"""
        self.c.nphi += 1; t0 = time.perf_counter()
        try:
            with LG.component('phi'):
                if not isinstance(phis, _PhiOp): raise TypeError('phi_apply: phis must come from phi_matrices of this back-end')
                V, H, beta, m = self._arnoldi_si(phis, v)
                if m == 0: return np.zeros_like(v)
                # ledger: inv(H_m) + _augmented_phi = 1 expm_phi[m, k]; beta * V_m y = m axpy[n] (a gemv) + 1 scale[n]
                LG.charge(f'expm_phi[m={m},k={phis.kmax}]'); LG.charge(f'axpy[n={v.size}]', m); LG.charge(f'scale[n={v.size}]')
                Am = (np.eye(m) - np.linalg.inv(H[:m, :m])) / self.phi_gamma
                P = _augmented_phi(Am, phis.kmax)
                y = sum(c * P[k][:, 0] for k, c in coeffs.items())
                return beta * (V[:, :m] @ y)
        finally: self.c.t_phi += time.perf_counter() - t0
    def _arnoldi_si(self, phis, v):
        """Krylov basis of S = (I - gamma A)^{-1} for v, grown until the phi-action converges; cached per vector"""
        if not np.all(np.isfinite(v)): raise FloatingPointError('phi-action: non-finite input vector')
        if phis.cache is not None and phis.cache[0].shape == v.shape and np.array_equal(phis.cache[0], v): return phis.cache[1:]
        n = phis.n; gamma = self.phi_gamma; beta = float(np.linalg.norm(v))
        LG.charge(f'norm[n={v.size}]')
        if beta == 0.0: return np.zeros((n, 1)), np.zeros((1, 1)), 0.0, 0
        F = getattr(phis, 'factor', None)
        if F is None: F = phis.factor = self._si_factor(phis.A, gamma)     # ledger: its factorisation key, in 'phi'
        mmax = min(self.phi_mmax, n); V = np.zeros((n, mmax + 1)); H = np.zeros((mmax + 1, mmax)); V[:, 0] = v / beta
        LG.charge(f'scale[n={n}]')
        y_prev = None; m_done = 0; next_check = 3; converged = False
        for j in range(mmax):
            w = F.apply(V[:, j]); self.c.nkryphi += 1        # one shifted solve per Krylov vector: RECORDED, never priced (R13)
            for _ in range(2):                                # modified Gram-Schmidt, two passes
                for i in range(j + 1):
                    hij = float(V[:, i] @ w); H[i, j] += hij; w -= hij * V[:, i]
            hn = float(np.linalg.norm(w)); H[j + 1, j] = hn; m = j + 1; m_done = m
            LG.charge(f'dot[n={n}]', 2 * (j + 1)); LG.charge(f'axpy[n={n}]', 2 * (j + 1)); LG.charge(f'norm[n={n}]')
            if not np.isfinite(hn): raise FloatingPointError('phi-action: non-finite Krylov vector')
            if hn < 1e-14 * beta: converged = True; break     # invariant subspace: exact
            V[:, j + 1] = w / hn; LG.charge(f'scale[n={n}]')
            if m == next_check or m == mmax:                  # checks at m = 3, 6, ..., 18, 21, 24, 28, 32, 37, 43, ...
                next_check = m + max(3, m // 6)
                LG.charge(f'expm_phi[m={m},k={phis.kmax}]')
                Am = (np.eye(m) - np.linalg.inv(H[:m, :m])) / gamma; P = _augmented_phi(Am, phis.kmax)
                Y = np.stack([P[k][:, 0] for k in range(phis.kmax + 1)], 1)      # m x (kmax+1)
                if y_prev is not None:
                    Yp = np.zeros_like(Y); Yp[:y_prev.shape[0]] = y_prev
                    if np.linalg.norm(Y - Yp) <= self.phi_tol * max(np.linalg.norm(Y), 1e-300): converged = True; break
                y_prev = Y
        if not converged and m_done < n:
            raise PhiNotConverged(f'phi-action not converged in {m_done} Krylov vectors (phi_mmax = {self.phi_mmax}, n = {n}, tol = {self.phi_tol:g})')
        phis.cache = (v.copy(), V, H, beta, m_done)
        return V, H, beta, m_done

class DenseExact(LinearSolver):
    """Exact linear algebra: LU for solves, expm for matrix functions. Counts REQUESTS (what a 3-D code would pay):
       heat factor solves (nS), phi actions (nphi), general linear solves (nlin)."""
    name = 'dense'
    def heat_solve(self, I_minus_gL, rhs, nfactors=1):
        """solve (I - gamma*dt*L) x = rhs ; counted as nfactors heat solves (2 for a complex pair)."""
        self.c.nS += nfactors
        A = as_dense(I_minus_gL); _charge_direct(A, rhs)
        return sla.solve(A, rhs)
    def lin_solve(self, A, rhs, kind='newton'):
        """general dense solve; counted as one linear solve request."""
        self.c.nlin += 1
        A = as_dense(A); _charge_direct(A, rhs)
        return sla.solve(A, rhs)
    def begin_newton(self, jac_of_u, chord_at, jmv):
        self._chord_lu = _dense_lu(as_dense(jac_of_u(chord_at))) if chord_at is not None else None
    def newton_solve(self, G, jac_of_u, u, g, precond, jmv=None, chord_at=None):
        if chord_at is not None:
            self.c.nlin += 1; return _dense_solve(self._chord_lu, -g)
        return self.lin_solve(as_dense(jac_of_u(u)), -g)
    def shifted_solve(self, matvec, rhs, precond, A=None):
        return self.lin_solve(as_dense(A), rhs, kind='rosenbrock')
    # phi actions: dense exact (the REFERENCE back-end). R13: the request is counted (nphi) and timed (t_phi), like on every
    # back-end; the dense expm builds no Krylov vector (nkryphi += 0).
    def phi_apply(self, phis, coeffs, v):
        """sum_k coeffs[k] * phi_k v (phis from phi_matrices); counted nphi += 1, timed t_phi."""
        self.c.nphi += 1; t0 = time.perf_counter()
        out = sum(c * (phis[k] @ v) for k, c in coeffs.items()); self.c.t_phi += time.perf_counter() - t0
        return out
    def phi_matrices(self, dtL, kmax):
        """phi_0..phi_kmax (dense matrices) of dt*L; forming them is not charged (3-D never forms them); phi_apply is."""
        return _augmented_phi(as_dense(dtL), kmax)
    def phi_dense(self, phis):
        """the dense phi matrices behind a phi_matrices result (the dense Newton path of the exponential multistep schemes)"""
        return phis
    def rational_op(self, num_coeffs, den_coeffs, dtL):
        """Reusable action v -> (num/den)(dtL) v. Dense backend: exact dense matrix (formed once, not charged); each
        application is charged deg(den) factor solves (what a partial-fraction evaluation costs)."""
        dtL = as_dense(dtL); n = dtL.shape[0]; I = np.eye(n)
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
        dtL = as_dense(dtL); n = dtL.shape[0]; I = np.eye(n); R = den_coeffs[-1] * I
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
        with LG.component('einv'):
            pf = _PFSolver(den_coeffs, dtL, num=num_coeffs if len(num_coeffs) < len(den_coeffs) else None)
            self.c.nS += pf.nfactors
            if len(num_coeffs) >= len(den_coeffs): raise ValueError("rational_action: deg num must be < deg den")
            return pf.apply(v)

# ----------------------------------------------------------------------------------------------------------
def _nv(kind, n, k=1):
    """ledger (v1.1 vector-op convention): charge k x kind[n=N] to component 'newton' (only the vector algebra of
    newton() itself; G, the linear solves and GMRES charge their own primitives in their own components)"""
    L = LG.active()
    if L is None: return
    with L.component('newton'): L.charge(f'{kind}[n={n}]', k)

def newton(G, jac_of_u, u0, lin, tol=1e-9, maxit=60, counters=None, precond=None, jmv=None, chord_at=None, theta=0.5, fixed_iters=None, stop_fn=None, trace=None, solver='newton', picard_rate=0.5):
    """Newton for G(u) = 0. Dense backend: du = J^{-1}(-g); Krylov backend: GMRES with the tangent jmv(u, v) and the
    preconditioner spec 'precond' = ('shiftL', gamma_h, L) or ('poly', den_coeffs, X) or None.
    Modified Newton with refresh (what production stiff solvers do): the Jacobian is frozen at chord_at (= u_n);
    when the contraction ||du_k||/||du_{k-1}|| exceeds theta the Jacobian is re-frozen at the current iterate.
    Scale-free stopping rule: ||du|| <= tol (1 + ||u||)."""
    n_ = u0.size
    u = u0.copy(); nu = 1.0 + np.linalg.norm(u); _nv('vop', n_); _nv('norm', n_)
    g = G(u); ng = np.linalg.norm(g); _nv('norm', n_); uc = chord_at; lin.begin_newton(jac_of_u, uc, jmv); prev = None
    if fixed_iters is not None:      # predictor-corrector mode: exactly this many Newton corrections, no tolerance
        for it in range(fixed_iters):
            if counters is not None: counters.nnewton += 1
            du = lin.newton_solve(G, jac_of_u, u, g, precond, jmv, uc); u = u + du; _nv('axpy', n_)
            if it + 1 < fixed_iters: g = G(u)
        return u, fixed_iters
    if stop_fn is not None:          # estimator-coupled corrections: stop when stop_fn(u, du, it, |du_prev|) says so
        # solver='picard': functional iteration u <- u - G(u) (no linear solve; the W-form operator is ~I when L is taken
        # at the predictor); 'hybrid': Picard, switching to Newton-GMRES as soon as the observed contraction exceeds picard_rate.
        nd_prev = 0.0; mode = 'picard' if solver in ('picard', 'hybrid') else 'newton'
        for it in range(maxit):
            if counters is not None: counters.nnewton += 1
            if mode == 'picard':
                du = -g; _nv('scale', n_)
                if counters is not None: counters.npicard = getattr(counters, 'npicard', 0) + 1
            else:
                du = lin.newton_solve(G, jac_of_u, u, g, precond, jmv, uc)
            u = u + du; nd = np.linalg.norm(du); _nv('axpy', n_); _nv('norm', n_)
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
        nd = np.linalg.norm(du); _nv('norm', n_)
        if trace is not None: trace.append(nd)
        if nd <= tol * nu:
            _nv('axpy', n_); return u + du, it + 1
        # damped Newton: backtrack on the residual norm (Armijo-type), at most 5 halvings
        alpha = 1.0; _nv('axpy', n_); g_new = G(u + du); ng_new = np.linalg.norm(g_new); _nv('norm', n_)
        while ng_new > (1 - 1e-4 * alpha) * ng and alpha > 1 / 32:
            alpha *= 0.5; _nv('axpy', n_); g_new = G(u + alpha * du); ng_new = np.linalg.norm(g_new); _nv('norm', n_)
            if counters is not None: counters.nbacktrack = getattr(counters, 'nbacktrack', 0) + 1
        u = u + alpha * du; _nv('axpy', n_); g, ng = g_new, ng_new; nd = alpha * nd
        if uc is not None and prev is not None and nd > theta * prev:     # slow: refresh the Jacobian here
            uc = u.copy(); _nv('vop', n_); lin.begin_newton(jac_of_u, uc, jmv); prev = None
            if counters is not None: counters.njacref += 1
        else:
            prev = nd
    raise RuntimeError(f"Newton failed to converge in {maxit} iterations: |du| = {nd:.2e}")

class KrylovRational(_SIPhi, DenseExact):
    """Production-like backend: Newton systems by Jacobian-free GMRES (matvec = finite difference of G, 1 G-evaluation per
    Krylov vector, preconditioner = heat solves), Rosenbrock shifted systems by GMRES with tangents. phi-actions by
    shift-and-invert Arnoldi (_SIPhi, dense LU of I - gamma A); priced per request nphi (R13), Krylov vectors recorded in nkryphi."""
    name = 'krylov'
    def __init__(self, counters, rtol=1e-9, restart=None, maxiter=4):
        super().__init__(counters); self.rtol, self.restart, self.maxiter = rtol, restart, maxiter
    def _precond(self, precond, n):
        if precond is None: return None
        with LG.component('precond_build'): return self._precond_build(precond, n)
    def _precond_build(self, precond, n):
        kind = precond[0]
        if kind == 'shiftL':
            _, gh, L = precond; Mf = _dense_lu(as_dense(np.eye(n) - gh * L)); cnt = 1
        elif kind == 'poly':
            _, den, X = precond; pf = _PFSolver(den, X); cnt = pf.nfactors
            def apply_pf(v):
                self.c.nS += cnt; return pf.apply(v)
            return LinearOperator((n, n), matvec=apply_pf, dtype=float)
        elif kind == 'chordJ':
            # (I - a h J)(I - conj(a) h J) with the FULL Jacobian J (the x = 0 factorisation of the W-form operator,
            # a = 0.3021 + 0.1837i): two complex shifted solves with J per application, counted as nSJ (not heat solves).
            _, a, hJ = precond; lu = _dense_lu(np.eye(n) - a * as_dense(hJ))
            def apply_cj(v):
                self.c.nSJ += 2; w = _dense_solve(lu, v.astype(complex)); w = _dense_solve(lu, np.conj(w)); return np.real(w)
            return LinearOperator((n, n), matvec=apply_cj, dtype=float)
        else: raise ValueError(kind)
        def apply(v):
            self.c.nS += cnt; return _dense_solve(Mf, v)
        return LinearOperator((n, n), matvec=apply, dtype=float)
    def _gmres(self, op, rhs, M):
        n = rhs.size; it = [0]
        rs = self.restart or n     # full GMRES (no restart) by default: the Krylov count is then the true dimension needed
        if LG.active() is None:
            def cb(r): it[0] += 1
            x, info = sp_gmres(op, rhs, M=M, rtol=self.rtol, atol=0.0, restart=rs, maxiter=self.maxiter, callback=cb, callback_type='pr_norm')
        else:
            # ledger: the SAME scipy call on event-logging wrappers of op / M (values untouched); vector ops + small work
            # decoded from the log (gmres_charges); matvecs / psolves charge their own primitives; all in 'gmres'.
            # An aborted GMRES (exception) charges its matvecs / psolves only (the run fails anyway).
            # scipy-version guard: the counts below were derived from scipy GMRES_COUNTS_SCIPY. On another version the
            # run is NOT aborted (Integrator.advance always has a ledger active; aborting would change results): an
            # unpriceable sentinel key is charged instead, so ledger.price_run fails loudly naming it.
            import scipy
            if scipy.__version__ != GMRES_COUNTS_SCIPY:
                LG.charge(f'GMRES_COUNTS_UNVERIFIED[scipy={scipy.__version__},derived={GMRES_COUNTS_SCIPY}]')
            ev = []
            def cb(r): it[0] += 1; ev.append('cb')
            def mv(v): ev.append('A'); return op.matvec(v)
            opw = LinearOperator((n, n), matvec=mv, dtype=op.dtype); Mw = None
            if M is not None:
                def ps(v): ev.append('M'); return M.matvec(v)
                Mw = LinearOperator((n, n), matvec=ps, dtype=M.dtype)
            with LG.component('gmres'):
                x, info = sp_gmres(opw, rhs, M=Mw, rtol=self.rtol, atol=0.0, restart=rs, maxiter=self.maxiter, callback=cb, callback_type='pr_norm')
                for key, k in gmres_charges(ev, n, bool(np.any(rhs))).items(): LG.charge(key, k)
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
                nv = np.linalg.norm(v); LG.charge(f'norm[n={n}]')
                if nv == 0: return np.zeros_like(v)
                eps = 1e-7 * (1.0 + nu) / nv
                LG.charge(f'axpy[n={n}]', 2); LG.charge(f'scale[n={n}]')     # u + eps v; G - g; / eps (G charges its own f)
                return (G(u + eps * v) - g) / eps
            rtol = max(self.rtol, 1e-7)
        op = LinearOperator((n, n), matvec=matvec, dtype=float)
        saved = self.rtol; self.rtol = rtol
        try: return self._gmres(op, -g, self._precond(precond, n))
        finally: self.rtol = saved
    def rational_op(self, num_coeffs, den_coeffs, dtL):
        """Partial-fraction action (the production form): d complex/real factor solves per application, charged as such."""
        with LG.component('einv'): pf = _PFSolver(den_coeffs, dtL, num=num_coeffs)
        cnt = self.c; d = pf.nfactors
        class _Op:
            nfactors = d
            @staticmethod
            def apply(v):
                cnt.nS += d
                with LG.component('einv'): return pf.apply(v)
        return _Op
    def inv_op(self, den_coeffs, dtL):
        """den(dtL)^{-1} v by partial fractions (the production form): one factor solve per real pole, two per complex pair.
        A denominator with one repeated real root (1 - g x)^d is applied as d solves of the same factor (power form)."""
        from math import comb
        den = np.asarray(den_coeffs, dtype=float); d = len(den) - 1; g = -den[1] / (d * den[0]) if d > 0 else 0.0; dtL = as_dense(dtL)
        if d > 1 and np.max(abs(den - den[0] * np.array([comb(d, i) * (-g) ** i for i in range(d + 1)]))) < 1e-10 * max(1.0, abs(den).max()):
            # den(x) = den_0 (1 - g x)^d: a d-fold real pole (a numerically computed d-fold root would be scattered by eps^(1/d))
            n = dtL.shape[0]; cnt = self.c
            with LG.component('einv'): lu = _dense_lu(np.eye(n) - g * dtL)
            fac = 1.0 / den[0]
            class _Op:
                nfactors = d; mat = None
                @staticmethod
                def apply(v):
                    cnt.nS += d; w = v
                    with LG.component('einv'):
                        for _ in range(d): w = _dense_solve(lu, w)
                        LG.charge(f'scale[n={v.size}]')
                    return fac * w
            return _Op
        with LG.component('einv'): pf = _PFSolver(den_coeffs, dtL)
        cnt = self.c; d = pf.nfactors
        class _Op:
            nfactors = d; mat = None
            @staticmethod
            def apply(v):
                cnt.nS += d
                with LG.component('einv'): return pf.apply(v)
        return _Op
    def shifted_solve(self, matvec, rhs, precond):
        """general shifted system A x = rhs with A given as a matvec (Rosenbrock); counted through the matvec's own tangents."""
        n = rhs.size
        return self._gmres(LinearOperator((n, n), matvec=matvec, dtype=float), rhs, self._precond(precond, n))

