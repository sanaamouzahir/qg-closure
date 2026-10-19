"""integrators/linear/banded.py — the Banded backend (18 Oct 18:55 decision): every shifted system of the 1-D harness,
(I - g dtL) x = b for real or complex g, is a PERIODIC BANDED system (L is a stencil Jacobian: tridiagonal for diff2,
7 diagonals for diff4, block-free in the lowmach case because the p0 slot carries no stiff term). This backend solves
them directly in O(M bw^2) with LAPACK's banded LU (gbtrf/gbtrs) plus a Woodbury correction for the periodic corners,
instead of the dense LU (O(M^3), O(M^2) memory per factor) that limits the harness at M >= 2048.

Counting is IDENTICAL to KrylovRational: nS per factor solve (a complex pair = 2), nkry for the Newton/Rosenbrock
GMRES, nphi for phi-actions (dense expm, as before — the exponential schemes stop at M = 512). The numbers in a row do
not change between the two backends; only the wall time and the memory do (tests/test_campaign.py checks the rows agree
to round-off). The dense L is still FORMED by the equations (134 MB at M = 4096); the operator form of L is the next
work package (specs/DECISIONS.md, open items).

Woodbury for the periodic corners: A = B + U E_S^T with B the strictly banded part (|i - j| <= bw), S = the columns
that carry entries outside the band (the first/last bw columns of a cyclic stencil), U = (A - B)[:, S] (n x |S|). Then A^{-1} b = y - (B^{-1}U) K^{-1} y[S], y = B^{-1} b,
K = I_{2bw} + E_S^T B^{-1} U  (Sherman–Morrison–Woodbury, Golub–Van Loan §2.1.4). One banded solve per apply."""
import numpy as np
import scipy.linalg as sla
from scipy.linalg import lapack
from .solvers import KrylovRational, _poles_residues, LinearOperator

def band_structure(A):
    """(bw, corner_cols): half-bandwidth = the largest |i - j| < n/2 among the non-zeros; corner_cols = the columns that
    carry non-zeros outside that band (the periodic wrap: the first/last bw columns for a cyclic stencil, or whatever
    columns a block structure puts there). One pass over the non-zeros of the dense matrix."""
    n = A.shape[0]; i, j = np.nonzero(A); off = j - i
    inner = np.abs(off) < n / 2
    bw = int(np.abs(off[inner]).max()) if inner.any() else 0
    outside = np.abs(off) > bw
    corner_cols = np.unique(j[outside]) if outside.any() else np.zeros(0, int)
    return bw, corner_cols

def bandwidth(A, max_bw=None):
    return band_structure(A)[0]

class CyclicBandedFactor:
    """LU of the banded part + the Woodbury data of the corners; apply(b) solves A x = b. Real or complex A."""
    def __init__(self, A, bw=None, dense_fallback_bw=None):
        n = A.shape[0]; self.n = n; self.dtype = np.result_type(A, 1.0)
        bw_d, S = band_structure(A); bw = bw_d if bw is None else bw; self.bw = bw
        lim = n // 4 if dense_fallback_bw is None else dense_fallback_bw
        if bw == 0 or bw > lim or S.size > 4 * bw + 2:   # not usefully banded (or too many corner columns): dense LU
            self.dense = sla.lu_factor(A); return
        self.dense = None
        kl = ku = bw
        ab = np.zeros((2 * kl + ku + 1, n), dtype=self.dtype)
        for k in range(-kl, ku + 1):                   # A[i, j] -> ab[kl + ku + i - j, j], strictly banded entries only
            d = np.diagonal(A, k)
            if k >= 0: ab[kl + ku - k, k:k + d.size] = d
            else: ab[kl + ku - k, :d.size] = d
        gbtrf, gbtrs = lapack.get_lapack_funcs(('gbtrf', 'gbtrs'), (ab,))
        lu, piv, info = gbtrf(ab, kl, ku)
        if info != 0: raise np.linalg.LinAlgError(f'gbtrf info={info}')
        self._lu, self._piv, self._gbtrs, self.kl, self.ku = lu, piv, gbtrs, kl, ku
        # corners: everything A has outside the band, column by column (S from band_structure)
        self.S = S
        U = np.zeros((n, S.size), dtype=self.dtype)
        for c, j in enumerate(S):
            col = A[:, j].astype(self.dtype).copy(); i = np.arange(n); col[np.abs(i - j) <= bw] = 0.0; U[:, c] = col
        if not np.any(U): self.BU = None; return
        self.BU = self._banded_solve(U)                # B^{-1} U, n x 2bw
        K = np.eye(S.size, dtype=self.dtype) + self.BU[S, :]
        self.K_lu = sla.lu_factor(K)
    def _banded_solve(self, b):
        x, info = self._gbtrs(self._lu, self.kl, self.ku, b.astype(self.dtype), self._piv)
        if info != 0: raise np.linalg.LinAlgError(f'gbtrs info={info}')
        return x
    def apply(self, b):
        if self.dense is not None: return sla.lu_solve(self.dense, b.astype(self.dtype))
        y = self._banded_solve(b)
        if self.BU is None: return y
        return y - self.BU @ sla.lu_solve(self.K_lu, y[self.S])

class Banded(KrylovRational):
    """Direct cyclic-banded solves for every shifted system; GMRES (inherited) only where KrylovRational uses it too
    (Newton systems of the implicit competitors, Rosenbrock shifted systems with the full Jacobian), preconditioned by
    banded solves. phi-actions stay dense expm (inherited; exponential schemes only to M = 512)."""
    name = 'banded'
    def __init__(self, counters, rtol=1e-9, restart=None, maxiter=4, cache=True):
        super().__init__(counters, rtol=rtol, restart=restart, maxiter=maxiter); self.cache = cache; self._cache = {}
    # ---- the one primitive ----
    def _factor(self, A, key=None):
        if key is not None and self.cache:
            f = self._cache.get(key)
            if f is not None and f[0] is A: return f[1]
        f = CyclicBandedFactor(A)
        if key is not None and self.cache: self._cache[key] = (A, f)
        return f
    def heat_solve(self, I_minus_gL, rhs, nfactors=1):
        self.c.nS += nfactors
        x = self._factor(I_minus_gL).apply(rhs)
        return x.real if not np.iscomplexobj(rhs) and not np.iscomplexobj(I_minus_gL) else x
    def lin_solve(self, A, rhs, kind='newton'):
        """a general dense system (dense-backend Newton path): banded when it is, else dense"""
        self.c.nlin += 1; return CyclicBandedFactor(A).apply(rhs)
    # ---- partial fractions of the shared denominator ----
    def _pf_terms(self, den_coeffs, dtL, num_coeffs=None):
        rho, B = _poles_residues(den_coeffs, num_coeffs); n = dtL.shape[0]; I = np.eye(n); terms = []; done = set()
        for k, (r, b) in enumerate(zip(rho, B)):
            if k in done: continue
            if abs(r.imag) < 1e-12 * max(1.0, abs(r)):
                terms.append((CyclicBandedFactor(dtL - r.real * I), b.real, 1)); done.add(k)
            else:
                j = next((m for m in range(len(rho)) if m != k and m not in done and abs(rho[m] - np.conj(r)) < 1e-8 * max(1.0, abs(r))), None)
                if j is not None: done.add(j)
                terms.append((CyclicBandedFactor(dtL - r * I.astype(complex)), b, 2)); done.add(k)
        return terms
    @staticmethod
    def _pf_apply(terms, v):
        out = np.zeros_like(v, dtype=float)
        for F, b, cnt in terms:
            y = F.apply(v.astype(complex) if cnt == 2 else v)
            out = out + (2 * np.real(b * y) if cnt == 2 else (b * y).real)
        return out
    def inv_op(self, den_coeffs, dtL):
        """den(dtL)^{-1} v by partial fractions (one banded solve per real pole, one complex banded solve per pair,
        counted 1 and 2); a d-fold real root (1 - g x)^d as d solves of one factor, as in KrylovRational."""
        from math import comb
        den = np.asarray(den_coeffs, dtype=float); d = len(den) - 1; g = -den[1] / (d * den[0]) if d > 0 else 0.0; cnt = self.c
        if d > 1 and np.max(abs(den - den[0] * np.array([comb(d, i) * (-g) ** i for i in range(d + 1)]))) < 1e-10 * max(1.0, abs(den).max()):
            F = CyclicBandedFactor(np.eye(dtL.shape[0]) - g * dtL); fac = 1.0 / den[0]
            class _Op:
                nfactors = d; mat = None
                @staticmethod
                def apply(v):
                    cnt.nS += d; w = v
                    for _ in range(d): w = F.apply(w)
                    return fac * w
            return _Op
        terms = self._pf_terms(den_coeffs, dtL); d = sum(t[2] for t in terms); pf_apply = self._pf_apply
        class _Op:
            nfactors = d; mat = None
            @staticmethod
            def apply(v):
                cnt.nS += d; return pf_apply(terms, v)
        return _Op
    def rational_op(self, num_coeffs, den_coeffs, dtL):
        terms = self._pf_terms(den_coeffs, dtL, num_coeffs); d = sum(t[2] for t in terms); cnt = self.c; pf_apply = self._pf_apply
        class _Op:
            nfactors = d
            @staticmethod
            def apply(v):
                cnt.nS += d; return pf_apply(terms, v)
        return _Op
    def rational_action(self, num_coeffs, den_coeffs, dtL, v):
        if len(num_coeffs) >= len(den_coeffs): raise ValueError("rational_action: deg num must be < deg den")
        terms = self._pf_terms(den_coeffs, dtL, num_coeffs); self.c.nS += sum(t[2] for t in terms); return self._pf_apply(terms, v)
    # ---- GMRES preconditioners (Newton systems of the implicit competitors, Rosenbrock, the SANAA Newton fallback) ----
    def _precond(self, precond, n):
        if precond is None: return None
        kind = precond[0]
        if kind == 'shiftL':
            _, gh, L = precond; F = CyclicBandedFactor(np.eye(n) - gh * L)
            def apply(v):
                self.c.nS += 1; return F.apply(v)
            return LinearOperator((n, n), matvec=apply, dtype=float)
        if kind == 'poly':
            _, den, X = precond; terms = self._pf_terms(den, X); cnt = sum(t[2] for t in terms); pf_apply = self._pf_apply
            def apply_pf(v):
                self.c.nS += cnt; return pf_apply(terms, v)
            return LinearOperator((n, n), matvec=apply_pf, dtype=float)
        return super()._precond(precond, n)         # 'chordJ' (full Jacobian): dense, as before
