"""bench1d/mg1d.py — a counted geometric multigrid for the shifted systems (I - g dtL) x = b of the 1-D harness
(phase 2, 16 Oct evening): the solver-aware cost model. L is the periodic tridiagonal (variable-coefficient) conduction
operator, g real or complex. Galerkin coarsening with linear interpolation / full weighting (the coarse operators stay
periodic tridiagonal), damped Jacobi smoothing (nu1 pre, nu2 post), coarsest level by LU. Every V-cycle is counted
(a complex system's cycle counts 2, like the solve-count convention), so that the cost of a solve is what the outer
scheme asks for: tolerance and warm start decide it, not the factorisation."""
import numpy as np, scipy.linalg as sla
from ...equations.banded_operator import as_dense

def _bands(A):
    """periodic tridiagonal bands of a dense matrix A: (diag, sup, sub) with A[i,i+1] = sup[i], A[i,i-1] = sub[i] (periodic)."""
    A = as_dense(A); n = A.shape[0]; i = np.arange(n)
    return A[i, i].copy(), A[i, (i + 1) % n].copy(), A[i, (i - 1) % n].copy()

def _apply(b, x):
    d, s, m = b
    return d * x + s * np.roll(x, -1) + m * np.roll(x, 1)

def _restrict(r):               # full weighting, periodic: rc[j] = (r[2j-1] + 2 r[2j] + r[2j+1]) / 4
    return 0.25 * (np.roll(r, 1)[::2] + 2 * r[::2] + np.roll(r, -1)[::2])

def _prolong(xc, n):            # linear interpolation, periodic
    x = np.zeros(n, dtype=xc.dtype); x[::2] = xc; x[1::2] = 0.5 * (xc + np.roll(xc, -1)); return x

def _galerkin(b):
    """coarse operator R A P for the periodic tridiagonal A (bands b) with the operators above: again periodic tridiagonal.
    Computed by applying A P to the coarse unit stencils (exact, O(n))."""
    d, s, m = b; n = d.size; nc = n // 2
    cols = []
    for shift in (-1, 0, 1):
        e = np.zeros(nc, dtype=d.dtype)
        # coarse basis function at coarse point j -> fine (P e_j); R A P e_j has entries at j-1, j, j+1 by translation invariance of the pattern (not of the values)
        pass
    # direct computation per coarse point (vectorised): P e_j is the hat at fine point 2j: values 1 at 2j, 1/2 at 2j+-1
    # (A P e_j)[i] = A[i,2j-1]/2 + A[i,2j] + A[i,2j+1]/2 ; then (R A P e_j)[k] = sum over fine i of R[k,i] (A P e_j)[i]
    # entries: dc[j] = (RAP)[j,j], sc[j] = (RAP)[j,j+1], mc[j] = (RAP)[j,j-1]
    j = np.arange(nc); f = 2 * j
    def A_at(i, k):              # A[i,k] for periodic tridiagonal, i,k arrays
        i = i % n; k = k % n; diff = (k - i) % n
        return np.where(diff == 0, d[i], np.where(diff == 1, s[i], np.where(diff == n - 1, m[i], 0.0)))
    def APe(i):                  # (A P e_j)[i] for arrays i (same shape as j)
        return 0.5 * A_at(i, f - 1) + A_at(i, f) + 0.5 * A_at(i, f + 1)
    def RAP(k):                  # (R A P e_j)[k], k = fine index 2k' : R[k',i] = 1/4,1/2,1/4 at i = 2k'-1, 2k', 2k'+1
        return 0.25 * APe(k - 1) + 0.5 * APe(k) + 0.25 * APe(k + 1)
    dc = RAP(f); sc = RAP(f + 2); mc = RAP(f - 2)
    return dc, sc, mc

class MG1D:
    """V-cycle solver for one periodic tridiagonal operator (bands), built once per operator."""
    def __init__(self, bands, nmin=8, omega=2.0 / 3.0, nu1=2, nu2=2):
        self.levels = [bands]; self.omega, self.nu1, self.nu2 = omega, nu1, nu2
        while self.levels[-1][0].size > nmin and self.levels[-1][0].size % 2 == 0:
            self.levels.append(_galerkin(self.levels[-1]))
        d, s, m = self.levels[-1]; n0 = d.size; A0 = np.zeros((n0, n0), dtype=d.dtype)
        i = np.arange(n0); A0[i, i] = d; A0[i, (i + 1) % n0] = s; A0[i, (i - 1) % n0] = m
        self.lu0 = sla.lu_factor(A0)
        self.cplx = np.iscomplexobj(self.levels[0][0])
    def _vcycle(self, lev, x, b):
        bands = self.levels[lev]; d = bands[0]
        if lev == len(self.levels) - 1: return sla.lu_solve(self.lu0, b)
        for _ in range(self.nu1): x = x + self.omega * (b - _apply(bands, x)) / d
        r = b - _apply(bands, x); rc = _restrict(r)
        xc = self._vcycle(lev + 1, np.zeros_like(rc), rc)
        x = x + _prolong(xc, x.size)
        for _ in range(self.nu2): x = x + self.omega * (b - _apply(bands, x)) / d
        return x
    def solve(self, b, x0=None, tol=1e-8, maxcyc=60, atol=0.0):
        """returns (x, cycles, converged). Stop when ||b - A x|| <= max(tol ||b||, atol): relative residual, or an absolute
        residual bound (the solution error is <= the residual norm since ||A^-1|| <= 1 for these shifted operators)."""
        bands = self.levels[0]; nb = np.linalg.norm(b); thr = max(tol * nb, atol)
        x = np.zeros_like(b) if x0 is None else x0.astype(b.dtype, copy=True)
        if nb == 0: return x * 0, 0, True
        for k in range(maxcyc):
            r = b - _apply(bands, x)
            if np.linalg.norm(r) <= thr: return x, k, True
            x = self._vcycle(0, x, b)
        r = b - _apply(bands, x)
        return x, maxcyc, bool(np.linalg.norm(r) <= thr)

def mg_for(A):
    """MG1D for the dense (periodic tridiagonal) matrix A."""
    return MG1D(_bands(A))

if __name__ == '__main__':
    # self-test: convergence per V-cycle for real and complex shifts on the heater's L at a stiff state
    from ...equations.conduction import Heater1D
    p = Heater1D(M=128); u = p.ref_at(0.3); L = p.L(u); n = p.n
    for h in (0.3 / 8, 0.3 / 64):
        for g in (0.34654, 0.17 - 0.25j):
            A = np.eye(n) - g * h * L; mg = mg_for(A); b = np.random.default_rng(0).standard_normal(n)
            xs = sla.solve(A, b.astype(A.dtype)); x, k, ok = mg.solve(b.astype(A.dtype), tol=1e-10)
            # per-cycle factor
            r0 = np.linalg.norm(b); x1 = mg._vcycle(0, np.zeros_like(b, dtype=A.dtype), b.astype(A.dtype)); r1 = np.linalg.norm(b - A @ x1)
            x2 = mg._vcycle(0, x1, b.astype(A.dtype)); r2 = np.linalg.norm(b - A @ x2)
            print(f"h={h:.4f} g={g}: |h L|max={np.abs(h*L).max():.0f}  cycles to 1e-10: {k} ({'ok' if ok else 'NOT'}), err {np.linalg.norm(x-xs)/np.linalg.norm(xs):.1e}; residual factors {r1/r0:.3f}, {r2/r1:.3f}; levels {len(mg.levels)}")


# ----------------------------------------------------------------------------------------------------------
from .solvers import DenseExact, KrylovRational, _poles_residues

class MultigridBackend(KrylovRational):
    """Solver-aware backend (phase 2): every shifted solve (I - g dtL) x = b is done by counted V-cycles of MG1D to a
    relative residual `tol` (settable by the scheme before each action), warm-started from the last solution of the same
    shift slot. Counters: nV (V-cycles; a complex system's cycle counts 2), nS kept as before for the old cost model.
    Cost (solver-aware): C_mg = n_f + n_J + n_L/2 + wV * nV, wV = 2.5 f per V-cycle (~5 operator applications)."""
    name = 'mg'
    def __init__(self, counters, tol=1e-8, warm=True, maxcyc=60):
        super().__init__(counters); self.tol = tol; self.tol_default = tol; self.atol = 0.0; self.direct = False; self.warm = warm; self.maxcyc = maxcyc; self._warm = {}   # Newton fallback: GMRES with the (multigrid) action as in KrylovRational
        if not hasattr(counters, 'nV'): counters.nV = 0
        if not hasattr(counters, 'nVfail'): counters.nVfail = 0
        if not hasattr(counters, 'nSdirect'): counters.nSdirect = 0
    def _solve(self, A, rhs, key):
        A = as_dense(A)
        if getattr(self, 'direct', False):
            # the Newton-GMRES fallback needs an exact linear operator: direct solve, charged like the old model (5 f per solve)
            self.c.nSdirect += 2 if np.iscomplexobj(A) else 1; x = sla.solve(A, rhs.astype(A.dtype))
            if self.warm: self._warm[key] = x
            return x
        mg = MG1D(_bands(A)); x0 = self._warm.get(key) if self.warm else None
        if x0 is not None and x0.shape != rhs.shape: x0 = None
        x, k, ok = mg.solve(rhs.astype(A.dtype), x0, tol=self.tol, maxcyc=self.maxcyc, atol=getattr(self, 'atol', 0.0))
        if not ok:
            self.c.nVfail += 1; x = sla.solve(A, rhs.astype(A.dtype))
        self.c.nV += k * (2 if np.iscomplexobj(A) else 1)
        if self.warm: self._warm[key] = x
        return x
    def heat_solve(self, I_minus_gL, rhs, nfactors=1):
        self.c.nS += nfactors
        I_minus_gL = as_dense(I_minus_gL); d = np.diag(I_minus_gL); key = ('heat', round(float(np.real(d[0]) - 1.0), 10) if d.size else 0)   # shift slot ~ g*dt*L[0,0]
        x = self._solve(I_minus_gL, rhs, key)
        return x.real if not np.iscomplexobj(rhs) and not np.iscomplexobj(I_minus_gL) else x
    def inv_op(self, den_coeffs, dtL):
        rho, A_k = _poles_residues(den_coeffs); dtL = as_dense(dtL); n = dtL.shape[0]; I = np.eye(n); be = self
        terms = []; done = set()
        for k, (r, a) in enumerate(zip(rho, A_k)):
            if k in done: continue
            g = 1.0 / r; c = -a / r
            if abs(r.imag) < 1e-12 * max(1.0, abs(r)):
                terms.append((I - g.real * dtL, c.real, 1, ('pole', k))); done.add(k)
            else:
                j = next((m for m in range(len(rho)) if m != k and m not in done and abs(rho[m] - np.conj(r)) < 1e-8 * max(1.0, abs(r))), None)
                if j is not None: done.add(j)
                terms.append((I - g * dtL, c, 2, ('pole', k))); done.add(k)
        d = sum(t[2] for t in terms)
        class _Op:
            nfactors = d; mat = None
            @staticmethod
            def apply(v):
                be.c.nS += d; out = np.zeros_like(v, dtype=float)
                for A, c, cnt, key in terms:
                    y = be._solve(A, v, key)
                    out = out + (2 * np.real(c * y) if cnt == 2 else (c * y).real)
                return out
        return _Op
