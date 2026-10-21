"""integrators/linear/banded.py — the Banded backend (18 Oct 18:55; operator form 19 Oct, v5): every shifted system of
the 1-D harness, (I - g dtL) x = b for real or complex g, is a PERIODIC BANDED system (L is a stencil Jacobian:
tridiagonal for diff2, 7 diagonals for diff4; the lowmach / acoustic L are banded blocks). This backend solves them
directly in O(M bw^2) with LAPACK's banded LU (gbtrf/gbtrs) plus a Woodbury correction for the corner entries,
with L kept in its OPERATOR form (equations/banded_operator.py): no dense matrix is formed anywhere on this path.

Counting is IDENTICAL to KrylovRational: nS per factor solve (a complex pair = 2), nkry for the Newton/Rosenbrock
GMRES; phi-actions run the SAME shift-and-invert Arnoldi as KrylovRational (solvers._SIPhi): one request = nphi (R13),
Krylov vectors recorded in nkryphi. The arithmetic differs from KrylovRational (gbtrf vs dense LU, operator vs dense
matvec), so counts agree only up to round-off-driven branch flips (e.g. SANAA-ML Burgers smooth Nt128: 843 vs 840 nS);
the cross-back-end identity of SANAA rows is pending Sanaa's ruling (merge, 19 Oct).

phi-actions (the exponential schemes), v5: SHIFT-AND-INVERT Arnoldi (solvers._SIPhi) with the factor of (I - gamma A)
a CyclicBandedFactor; one banded solve per Krylov vector, RECORDED in nkryphi, never priced (R13: the action is the
primitive, nphi, priced by the measured w_phi or the declared C_5 weight d_phi = 5); non-finite
input raises FloatingPointError, phi_mmax reached unconverged raises PhiNotConverged (the run fails, row stable = False).

Woodbury for the corners: A = B + U E_S^T with B the strictly banded part (|i - j| <= bw), S = the columns that carry
entries outside the band, U = (A - B)[:, S] (n x |S|). Then A^{-1} b = y - (B^{-1}U) K^{-1} y[S], y = B^{-1} b,
K = I + E_S^T B^{-1} U  (Sherman–Morrison–Woodbury, Golub–Van Loan §2.1.4). One banded solve per apply."""
import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack
from .solvers import KrylovRational, _poles_residues, _augmented_phi, LinearOperator, _PhiOp, PhiNotConverged
from .solvers import _rc, _dense_lu, _dense_solve, pf_combination_charge
from ...benchmark import ledger as LG
from ...equations.banded_operator import BandedOperator, as_dense, is_operator

def band_structure(A):
    """(bw, corner_cols) of a dense matrix: half-bandwidth = the largest |i - j| < n/2 among the non-zeros; corner_cols =
    the columns that carry non-zeros outside that band. One pass over the non-zeros."""
    n = A.shape[0]; i, j = np.nonzero(A); off = j - i
    inner = np.abs(off) < n / 2
    bw = int(np.abs(off[inner]).max()) if inner.any() else 0
    outside = np.abs(off) > bw
    corner_cols = np.unique(j[outside]) if outside.any() else np.zeros(0, int)
    return bw, corner_cols

def bandwidth(A, max_bw=None): return A.bw if is_operator(A) else band_structure(A)[0]

def shifted(a, A, b):
    """a I + b A as an operator when A is one (O(n)), else as a dense matrix"""
    if is_operator(A): return BandedOperator.eye(A.n, dtype=np.result_type(A.dtype, type(a), type(b))) * a + A * b
    A = np.asarray(A); return a * np.eye(A.shape[0], dtype=np.result_type(A, a, b)) + b * A

class CyclicBandedFactor:
    """LU of the banded part + the Woodbury data of the corners; apply(b) solves A x = b. A: BandedOperator (preferred,
    O(n) set-up) or dense ndarray (bands and corners extracted). Real or complex.
    Ledger (atomic keys, B = half-bandwidth, S = number of corner columns, r|c = factor dtype):
      __init__: gbtrf[bw=B,r|c] (+ wood_setup[bw=B,s=S,r|c] when S > 0: BU = gbtrs(U), K = I + BU[S,:], lu_factor(K));
                dense fallback dense_lu[n=N,r|c]
      apply:    gbtrs[bw=B,r|c] (+ wood_apply[bw=B,s=S,r|c] when S > 0: y - BU @ lu_solve(K, y[S]));
                dense fallback dense_solve[n=N,r|c]
    The extraction of the bands into LAPACK storage (operator form: O(n bw)) is inside the gbtrf charge."""
    def __init__(self, A, bw=None, dense_fallback_bw=None):
        if LG.active() is None: return self._init(A, bw, dense_fallback_bw)
        with LG.suppress(): self._init(A, bw, dense_fallback_bw)
        rc = _rc(self.dtype)
        if self.dense is not None: LG.charge(f'dense_lu[n={self.n},{_rc(self.dense[0].dtype)}]'); return
        LG.charge(f'gbtrf[bw={self.bw},{rc}]')
        if self.S.size: LG.charge(f'wood_setup[bw={self.bw},s={self.S.size},{rc}]')
    def _init(self, A, bw=None, dense_fallback_bw=None):
        n = A.shape[0]; self.n = n; self.dtype = np.result_type(A.dtype, 1.0)
        if is_operator(A):
            bw = A.bw if bw is None else bw; S = np.unique([j for (_, j) in A.corners]) if A.corners else np.zeros(0, int)
        else:
            A = np.asarray(A); bw_d, S = band_structure(A); bw = bw_d if bw is None else bw
        self.bw = bw; lim = n // 4 if dense_fallback_bw is None else dense_fallback_bw
        if bw == 0 or bw > lim or S.size > 4 * bw + 2:   # not usefully banded (or too many corner columns): dense LU
            self.dense = sla.lu_factor(as_dense(A)); return
        self.dense = None; kl = ku = bw
        ab = np.zeros((2 * kl + ku + 1, n), dtype=self.dtype)
        if is_operator(A):
            for d, a in A.diags.items():                 # A[i, i+d] -> ab[kl + ku - d, i + d]
                if abs(d) > bw: continue
                if d >= 0: ab[kl + ku - d, d:] = a[:n - d]
                else: ab[kl + ku - d, :n + d] = a[-d:]
        else:
            for k in range(-kl, ku + 1):
                d = np.diagonal(A, k)
                if k >= 0: ab[kl + ku - k, k:k + d.size] = d
                else: ab[kl + ku - k, :d.size] = d
        gbtrf, gbtrs = lapack.get_lapack_funcs(('gbtrf', 'gbtrs'), (ab,))
        lu, piv, info = gbtrf(ab, kl, ku)
        if info != 0: raise np.linalg.LinAlgError(f'gbtrf info={info}')
        self._lu, self._piv, self._gbtrs, self.kl, self.ku = lu, piv, gbtrs, kl, ku
        self.S = S
        if S.size == 0: self.BU = None; return
        U = np.zeros((n, S.size), dtype=self.dtype); col_of = {int(j): c for c, j in enumerate(S)}
        if is_operator(A):
            for (i, j), v in A.corners.items(): U[i, col_of[j]] += v
        else:
            for c, j in enumerate(S):
                col = A[:, j].astype(self.dtype).copy(); i = np.arange(n); col[np.abs(i - j) <= bw] = 0.0; U[:, c] = col
        self.BU = self._banded_solve(U)                # B^{-1} U, n x |S|
        K = np.eye(S.size, dtype=self.dtype) + self.BU[S, :]
        self.K_lu = sla.lu_factor(K)
    def _banded_solve(self, b):
        x, info = self._gbtrs(self._lu, self.kl, self.ku, b.astype(self.dtype), self._piv)
        if info != 0: raise np.linalg.LinAlgError(f'gbtrs info={info}')     # v4 fix restored at merge (supervisor edit, 19 Oct)
        return x
    def apply(self, b):
        if LG.active() is None: return self._apply(b)
        rc = _rc(self.dtype)
        if self.dense is not None:
            with LG.atomic(f'dense_solve[n={self.n},{_rc(self.dense[0].dtype, self.dtype)}]'): return self._apply(b)
        LG.charge(f'gbtrs[bw={self.bw},{rc}]')
        if self.BU is not None: LG.charge(f'wood_apply[bw={self.bw},s={self.S.size},{rc}]')
        with LG.suppress(): return self._apply(b)
    def _apply(self, b):
        if self.dense is not None: return sla.lu_solve(self.dense, b.astype(self.dtype))
        y = self._banded_solve(b)
        if self.BU is None: return y
        return y - self.BU @ sla.lu_solve(self.K_lu, y[self.S])

class Banded(KrylovRational):
    """Direct cyclic-banded solves for every shifted system; GMRES (inherited) only where KrylovRational uses it too
    (Newton systems of the implicit competitors, Rosenbrock shifted systems with the full Jacobian), preconditioned by
    banded solves; phi-actions by shift-and-invert Arnoldi on banded solves."""
    name = 'banded'
    operator_form = True      # L and the banded Jacobian stay BandedOperator on this back-end (Integrator._form); dense elsewhere
    def __init__(self, counters, rtol=1e-9, restart=None, maxiter=4, phi_tol=1e-12, phi_gamma=0.5, phi_mmax=120):
        super().__init__(counters, rtol=rtol, restart=restart, maxiter=maxiter)
        self.phi_tol, self.phi_gamma, self.phi_mmax = phi_tol, phi_gamma, phi_mmax
    # ---- the one primitive ----
    def heat_solve(self, I_minus_gL, rhs, nfactors=1):
        self.c.nS += nfactors
        x = CyclicBandedFactor(I_minus_gL).apply(rhs)
        return x.real if not np.iscomplexobj(rhs) and not np.iscomplexobj(I_minus_gL) else x
    def lin_solve(self, A, rhs, kind='newton'):
        """a general system (dense-backend Newton path): banded when it is, else dense"""
        self.c.nlin += 1; return CyclicBandedFactor(A).apply(rhs)
    # ---- partial fractions of the shared denominator ----
    def _pf_terms(self, den_coeffs, dtL, num_coeffs=None):
        rho, B = _poles_residues(den_coeffs, num_coeffs); terms = []; done = set()
        for k, (r, b) in enumerate(zip(rho, B)):
            if k in done: continue
            if abs(r.imag) < 1e-12 * max(1.0, abs(r)):
                terms.append((CyclicBandedFactor(shifted(-r.real, dtL, 1.0)), b.real, 1)); done.add(k)
            else:
                j = next((m for m in range(len(rho)) if m != k and m not in done and abs(rho[m] - np.conj(r)) < 1e-8 * max(1.0, abs(r))), None)
                if j is not None: done.add(j)
                terms.append((CyclicBandedFactor(shifted(-r, dtL, 1.0 + 0j)), b, 2)); done.add(k)
        return terms
    @staticmethod
    def _pf_apply(terms, v):
        out = np.zeros_like(v, dtype=float)
        for F, b, cnt in terms:
            y = F.apply(v.astype(complex) if cnt == 2 else v)
            out = out + (2 * np.real(b * y) if cnt == 2 else (b * y).real)
            pf_combination_charge(cnt, v.size)
        return out
    def inv_op(self, den_coeffs, dtL):
        """den(dtL)^{-1} v by partial fractions (one banded solve per real pole, one complex banded solve per pair,
        counted 1 and 2); a d-fold real root (1 - g x)^d as d solves of one factor, as in KrylovRational."""
        from math import comb
        den = np.asarray(den_coeffs, dtype=float); d = len(den) - 1; g = -den[1] / (d * den[0]) if d > 0 else 0.0; cnt = self.c
        if d > 1 and np.max(abs(den - den[0] * np.array([comb(d, i) * (-g) ** i for i in range(d + 1)]))) < 1e-10 * max(1.0, abs(den).max()):
            with LG.component('einv'): F = CyclicBandedFactor(shifted(1.0, dtL, -g))
            fac = 1.0 / den[0]
            class _Op:
                nfactors = d; mat = None
                @staticmethod
                def apply(v):
                    cnt.nS += d; w = v
                    with LG.component('einv'):
                        for _ in range(d): w = F.apply(w)
                        LG.charge(f'scale[n={v.size}]')
                    return fac * w
            return _Op
        with LG.component('einv'): terms = self._pf_terms(den_coeffs, dtL)
        d = sum(t[2] for t in terms); pf_apply = self._pf_apply
        class _Op:
            nfactors = d; mat = None
            @staticmethod
            def apply(v):
                cnt.nS += d
                with LG.component('einv'): return pf_apply(terms, v)
        return _Op
    def rational_op(self, num_coeffs, den_coeffs, dtL):
        with LG.component('einv'): terms = self._pf_terms(den_coeffs, dtL, num_coeffs)
        d = sum(t[2] for t in terms); cnt = self.c; pf_apply = self._pf_apply
        class _Op:
            nfactors = d
            @staticmethod
            def apply(v):
                cnt.nS += d
                with LG.component('einv'): return pf_apply(terms, v)
        return _Op
    def rational_action(self, num_coeffs, den_coeffs, dtL, v):
        if len(num_coeffs) >= len(den_coeffs): raise ValueError("rational_action: deg num must be < deg den")
        with LG.component('einv'):
            terms = self._pf_terms(den_coeffs, dtL, num_coeffs); self.c.nS += sum(t[2] for t in terms); return self._pf_apply(terms, v)
    # ---- GMRES preconditioners (Newton systems of the implicit competitors, Rosenbrock, the SANAA Newton fallback) ----
    def _precond(self, precond, n):
        if precond is None: return None
        with LG.component('precond_build'): return self._precond_build(precond, n)
    def _precond_build(self, precond, n):
        kind = precond[0]
        if kind == 'shiftL':
            _, gh, L = precond; F = CyclicBandedFactor(shifted(1.0, L, -gh))
            def apply(v):
                self.c.nS += 1; return F.apply(v)
            return LinearOperator((n, n), matvec=apply, dtype=float)
        if kind == 'poly':
            _, den, X = precond; terms = self._pf_terms(den, X); cnt = sum(t[2] for t in terms); pf_apply = self._pf_apply
            def apply_pf(v):
                self.c.nS += cnt; return pf_apply(terms, v)
            return LinearOperator((n, n), matvec=apply_pf, dtype=float)
        return super()._precond_build(precond, n)   # 'chordJ' (full Jacobian): dense, as before
    # ---- phi-actions: shift-and-invert Arnoldi (solvers._SIPhi, shared with KrylovRational) on banded solves ----
    def _si_factor(self, A, gamma): return CyclicBandedFactor(shifted(1.0, A, -gamma))
