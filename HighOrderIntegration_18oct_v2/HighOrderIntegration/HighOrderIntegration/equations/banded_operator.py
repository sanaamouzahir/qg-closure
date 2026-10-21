"""equations/banded_operator.py — the operator form of L (v5, 19 Oct): a square n x n matrix stored as its diagonals
(offset d: A[i, i + d], no wrap) plus a small dict of explicit corner entries {(i, j): value} for the periodic wrap or any
other off-band coupling. Matvec is O(n bw); scalar multiples, sums and differences of two operators stay operators;
anything mixed with a dense ndarray becomes dense (the dense reference back-end keeps working unchanged).

Conventions: A @ v (1-D or 2-D v), v @ A is not defined; M @ A with a dense M gives a dense result; I - g h L with
I = BandedOperator.eye(n) stays an operator (that is how every shifted system of the harness is formed now);
np.asarray(A) / A.toarray() gives the dense matrix (only the dense back-end and the tests do that).
__array_ufunc__ = None makes numpy defer to these operators in mixed expressions instead of building an object array."""
import numpy as np
from ..benchmark import ledger as LG

class BandedOperator:
    __array_ufunc__ = None
    __array_priority__ = 1000
    def __init__(self, n, diags, corners=None, dtype=None):
        self.n = n; self.shape = (n, n)
        dt = dtype or np.result_type(*([np.asarray(v).dtype for v in diags.values()] + [np.asarray(v).dtype for v in (corners or {}).values()] or [float]))
        self.dtype = np.dtype(dt)
        self.diags = {}
        for d, v in diags.items():
            a = np.zeros(n, dtype=self.dtype); v = np.asarray(v, dtype=self.dtype)
            if d >= 0: a[:n - d] = v[:n - d]          # entries A[i, i+d], i = 0 .. n-d-1
            else: a[-d:] = v[-d:]                     # entries A[i, i+d], i = -d .. n-1
            self.diags[int(d)] = a
        self.corners = {(int(i), int(j)): self.dtype.type(v) for (i, j), v in (corners or {}).items() if v != 0}
        # vectorised form of the corners for the matvec (a full column, e.g. the f_t column of an augmented Jacobian, is n entries)
        ij = np.array(list(self.corners), dtype=int).reshape(-1, 2); self._ci, self._cj = ij[:, 0], ij[:, 1]
        self._cv = np.array(list(self.corners.values()), dtype=self.dtype)
    # ---- constructors ----
    @classmethod
    def eye(cls, n, dtype=float): return cls(n, {0: np.ones(n, dtype=dtype)})
    @classmethod
    def from_dense(cls, A, bw=None):
        """exact conversion of a dense matrix whose non-zeros lie within |i - j| <= bw or in explicit corners"""
        A = np.asarray(A); n = A.shape[0]; i, j = np.nonzero(A); off = j - i
        inner = np.abs(off) < n / 2; bw = int(np.abs(off[inner]).max()) if (bw is None and inner.any()) else (bw or 0)
        diags = {d: np.array([A[k, k + d] if 0 <= k + d < n else 0 for k in range(n)], dtype=A.dtype) for d in range(-bw, bw + 1)}
        corners = {(int(a), int(b)): A[a, b] for a, b, o in zip(i, j, off) if abs(o) > bw}
        return cls(n, diags, corners, dtype=A.dtype)
    @property
    def bw(self): return max((abs(d) for d in self.diags), default=0)
    def embed(self, n_new, offset=0):
        """the same operator as the (offset, offset) block of a larger n_new x n_new operator (zero elsewhere)"""
        assert offset + self.n <= n_new
        diags = {}
        for d, a in self.diags.items():
            b = np.zeros(n_new, dtype=self.dtype); b[offset:offset + self.n] = a; diags[d] = b
        return BandedOperator(n_new, diags, {(i + offset, j + offset): c for (i, j), c in self.corners.items()}, dtype=self.dtype)
    # ---- the product ----
    def __matmul__(self, v):
        """ledger: atomic bmatvec[bw=B,r|c] per 1-D product (r|c = result dtype); a 2-D v (n x ncol) is charged ncol x
        bmatvec[bw=B,r|c] (one per column; an upper bound of the vectorised price). Nested inside L_apply etc. it is
        suppressed by the enclosing atomic."""
        L = LG.active()
        if L is None: return self._matmul(v)
        va = np.asarray(v)
        rc = 'c' if np.issubdtype(np.result_type(self.dtype, va.dtype), np.complexfloating) else 'r'
        L.charge(f'bmatvec[bw={self.bw},{rc}]', 1 if va.ndim != 2 else int(va.shape[1]))
        with L.suppress(): return self._matmul(v)
    def _matmul(self, v):
        v = np.asarray(v); out_dtype = np.result_type(self.dtype, v.dtype)
        if v.ndim == 1:
            out = np.zeros(self.n, dtype=out_dtype)
            for d, a in self.diags.items():
                if d >= 0: out[:self.n - d] += a[:self.n - d] * v[d:]
                else: out[-d:] += a[-d:] * v[:self.n + d]
            if self._cv.size: np.add.at(out, self._ci, self._cv * v[self._cj])
            return out
        if v.ndim == 2 and v.shape[0] == self.n:
            out = np.zeros((self.n, v.shape[1]), dtype=out_dtype)
            for d, a in self.diags.items():
                if d >= 0: out[:self.n - d] += a[:self.n - d, None] * v[d:]
                else: out[-d:] += a[-d:, None] * v[:self.n + d]
            if self._cv.size: np.add.at(out, self._ci, self._cv[:, None] * v[self._cj])
            return out
        raise ValueError('BandedOperator @: expected a vector of length n or an n x m array')
    __call__ = __matmul__
    def __rmatmul__(self, M): return np.asarray(M) @ self.toarray()
    def dot(self, v): return self @ v
    # ---- scalar algebra (operators stay operators) ----
    def _like(self, diags, corners, dtype=None): return BandedOperator(self.n, diags, corners, dtype=dtype or self.dtype)
    def __mul__(self, s):
        if np.isscalar(s) or np.ndim(s) == 0:
            dt = np.result_type(self.dtype, np.asarray(s).dtype)
            return self._like({d: s * a for d, a in self.diags.items()}, {k: s * c for k, c in self.corners.items()}, dt)
        return NotImplemented
    __rmul__ = __mul__
    def __truediv__(self, s): return self * (1.0 / s)
    def __neg__(self): return self * (-1.0)
    def __add__(self, B):
        if isinstance(B, BandedOperator):
            assert B.n == self.n; dt = np.result_type(self.dtype, B.dtype); diags = {d: a.astype(dt) for d, a in self.diags.items()}
            for d, a in B.diags.items(): diags[d] = diags.get(d, 0) + a
            corners = dict(self.corners)
            for k, c in B.corners.items(): corners[k] = corners.get(k, 0) + c
            return self._like(diags, corners, dt)
        if isinstance(B, np.ndarray): return self.toarray() + B
        return NotImplemented
    __radd__ = __add__
    def __sub__(self, B): return self + (-B) if isinstance(B, BandedOperator) else (self.toarray() - B if isinstance(B, np.ndarray) else NotImplemented)
    def __rsub__(self, B): return B - self.toarray() if isinstance(B, np.ndarray) else NotImplemented
    # ---- views ----
    def toarray(self):
        A = np.zeros((self.n, self.n), dtype=self.dtype); i = np.arange(self.n)
        for d, a in self.diags.items():
            if d >= 0: A[i[:self.n - d], i[:self.n - d] + d] = a[:self.n - d]
            else: A[i[-d:], i[-d:] + d] = a[-d:]
        for (r, c), v in self.corners.items(): A[r, c] += v
        return A
    def __array__(self, dtype=None, copy=None):
        A = self.toarray(); return A.astype(dtype) if dtype is not None else A
    def diagonal(self): return self.diags.get(0, np.zeros(self.n, dtype=self.dtype)).copy()
    def __getitem__(self, ij):
        """A[i, j] for two integers (O(1)); anything else goes through the dense matrix"""
        if isinstance(ij, tuple) and len(ij) == 2 and all(np.ndim(k) == 0 and not isinstance(k, slice) for k in ij):
            i, j = int(ij[0]) % self.n, int(ij[1]) % self.n; d = j - i
            v = self.diags[d][i] if d in self.diags else self.dtype.type(0)
            return v + self.corners.get((i, j), 0)
        return self.toarray()[ij]
    def conj(self): return self._like({d: np.conj(a) for d, a in self.diags.items()}, {k: np.conj(c) for k, c in self.corners.items()})
    @property
    def T(self):
        return self._like({-d: np.roll(a, d) for d, a in self.diags.items()}, {(j, i): c for (i, j), c in self.corners.items()})
    def astype(self, dtype): return self._like({d: a.astype(dtype) for d, a in self.diags.items()}, {k: dtype(c) if callable(dtype) else np.dtype(dtype).type(c) for k, c in self.corners.items()}, np.dtype(dtype))
    def __repr__(self): return f'BandedOperator(n={self.n}, bw={self.bw}, corners={len(self.corners)}, dtype={self.dtype})'

def as_dense(A):
    """dense ndarray of an operator or an array (the dense back-end's entry point)"""
    return A.toarray() if isinstance(A, BandedOperator) else np.asarray(A)

def is_operator(A): return isinstance(A, BandedOperator)
