"""IMEX competitors: _Split convention (L_n = L(u_n) frozen over the step, N = f - L_n u), SBDF2, CNAB2, ARK3 (+ embedded estimate)."""
import numpy as np, math
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton
from ...benchmark import ledger as LG
from ...equations.banded_operator import is_operator

# ---- cost ledger (cost lane B4b, Ledger API v1.1 vector-op convention). COUNTING ONLY: every charge sits next to the
# unchanged expression it describes; with no active ledger each helper is a no-op. Convention: each binary vector +/- = 1
# axpy (a scalar factor of an operand is folded); a scalar*vector that is not an operand of a +/- = 1 scale; Python
# sum() of k >= 1 vector terms = k axpy (its 0 + first term is one fused pass); vector + scalar 0 (an empty sum) = 1 vop;
# np.concatenate / np.array_equal = 1 vop. Operator algebra: c * A = op_scale[bw=B]; A - B on BandedOperator = op_scale
# (the negation inside __sub__) + op_add[bw=B]; the same on dense n x n matrices = dense_scale[n=N] / dense_add[n=N].
def _vec(kind, n, k=1, comp=None):
    """k vector ops of `kind` (axpy / scale / vop / norm / dot) on length-n vectors, in `comp` (None = current)"""
    L = LG.active()
    if L is None or not k: return
    key = f'{kind}[n={n}]'
    if comp is None: L.charge(key, k)
    else:
        with L.component(comp): L.charge(key, k)

def _cv(fn, n, axpy=0, scale=0, vop=0, comp='newton'):
    """fn wrapped so that each call charges its own vector algebra (Newton residual G / tangent jmv closures); the
    wrapped expression is untouched (bit-identical)"""
    def w(*a):
        L = LG.active()
        if L is not None:
            with L.component(comp):
                if axpy: L.charge(f'axpy[n={n}]', axpy)
                if scale: L.charge(f'scale[n={n}]', scale)
                if vop: L.charge(f'vop[n={n}]', vop)
        return fn(*a)
    return w

def _opc(kind, A, k=1):
    """k operator ops (scale / add) on A: op_<kind>[bw=B] for a BandedOperator, dense_<kind>[n=N] for a dense matrix"""
    L = LG.active()
    if L is None or not k: return
    L.charge(f'op_{kind}[bw={A.bw}]' if is_operator(A) else f'dense_{kind}[n={A.shape[0]}]', k)

def _shift_ops(A):
    """I - c * A: one scale, then the subtraction (BandedOperator.__sub__ = negate + add; dense: one add)"""
    if is_operator(A): _opc('scale', A, 2); _opc('add', A, 1)
    else: _opc('scale', A, 1); _opc('add', A, 1)

def _tap_scale(A):
    """A itself (identity), charging the c * A that the caller applies to it (for an operator formed inside an argument list)"""
    _opc('scale', A); return A

def _rhs_ops(i):
    """(axpy, vop) of un + h sum_{j<i} a_ij X_j + h sum_{1<=j<i} b_ij Y_j (ARS stage right-hand side, stage i >= 1)"""
    ax = i + 1 + ((i - 1) + 1 if i > 1 else 0)
    return ax, (0 if i > 1 else 1)

class _Split:
    """mixin: split quantities with the frozen L_n."""
    def _split(self, un):
        Ln = self._L(un); return Ln
    def _N(self, Ln, u, t):
        _vec('axpy', u.size)
        return self._f(u, t) - self._Lv(Ln, u)

class SBDF2(Integrator, _Split):
    name = 'SBDF2'; family = 'imex'; order = 2; nhist = 1
    def step(self, t, h):
        (tn, un), (tm, um) = self.hist[-1], self.hist[-2]; Ln = self._split(un); I = self._eye()
        Nn, Nm = self._N(Ln, un, tn), self._N(Ln, um, tm)
        rhs = (4 * un - um) / 3 + 2 / 3 * h * (2 * Nn - Nm); _vec('axpy', un.size, 3)
        _shift_ops(Ln)
        return self.lin.heat_solve(I - 2 / 3 * h * Ln, rhs)

class CNAB2(Integrator, _Split):
    name = 'CNAB2'; family = 'imex'; order = 2; nhist = 1
    def step(self, t, h):
        (tn, un), (tm, um) = self.hist[-1], self.hist[-2]; Ln = self._split(un); I = self._eye()
        Nn, Nm = self._N(Ln, un, tn), self._N(Ln, um, tm)
        rhs = un + 0.5 * h * self._Lv(Ln, un) + h * (1.5 * Nn - 0.5 * Nm); _vec('axpy', un.size, 3)
        _shift_ops(Ln)
        return self.lin.heat_solve(I - 0.5 * h * Ln, rhs)

class ARK3(Integrator, _Split):
    """ARS(3,4,3) of Ascher-Ruuth-Spiteri (1997): implicit (SDIRK, gamma) for L_n u, explicit for N."""
    name = 'ARK3'; family = 'imex'; order = 3; nhist = 0
    g = 0.4358665215
    b1 = -1.5 * g * g + 4 * g - 0.25; b2 = 1.5 * g * g - 5 * g + 1.25
    AI = [[0, 0, 0, 0], [0, g, 0, 0], [0, (1 - g) / 2, g, 0], [0, b1, b2, g]]
    AE = [[0, 0, 0, 0], [g, 0, 0, 0], [0.3212788860, 0.3966543747, 0, 0], [-0.105858296, 0.5529291479, 0.5529291479, 0]]
    cn = [0, g, (1 + g) / 2, 1.0]; b = [0, b1, b2, g]
    def step(self, t, h):
        un = self.hist[-1][1]; Ln = self._split(un); I = self._eye(); g = self.g
        U = [un]; NN = [self._N(Ln, un, t)]; LU = [self._Lv(Ln, un)]
        for i in range(1, 4):
            rhs = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * LU[j] for j in range(1, i))
            ax, vo = _rhs_ops(i); _vec('axpy', un.size, ax); _vec('vop', un.size, vo); _shift_ops(Ln)
            Ui = self.lin.heat_solve(I - h * g * Ln, rhs)
            U.append(Ui); NN.append(self._N(Ln, Ui, t + self.cn[i] * h)); LU.append(self._Lv(Ln, Ui))
        _vec('axpy', un.size, 9)
        return un + h * sum(self.b[i] * (NN[i] + LU[i]) for i in range(4))
    order_est = 2
    def step_est(self, t, h):
        """the step plus an embedded second-order estimate: bhat on the same stages with bhat_3 = 0, sum bhat = 1,
        sum bhat c = 1/2 (one linear combination of vectors already in hand; no extra stage)."""
        un = self.hist[-1][1]; Ln = self._split(un); I = self._eye(); g = self.g
        U = [un]; NN = [self._N(Ln, un, t)]; LU = [self._Lv(Ln, un)]
        for i in range(1, 4):
            rhs = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * LU[j] for j in range(1, i))
            ax, vo = _rhs_ops(i); _vec('axpy', un.size, ax); _vec('vop', un.size, vo); _shift_ops(Ln)
            Ui = self.lin.heat_solve(I - h * g * Ln, rhs)
            U.append(Ui); NN.append(self._N(Ln, Ui, t + self.cn[i] * h)); LU.append(self._Lv(Ln, Ui))
        c1, c2 = self.cn[1], self.cn[2]; bh2 = (0.5 - c1) / (c2 - c1); bh1 = 1.0 - bh2; bhat = [0.0, bh1, bh2, 0.0]
        u1 = un + h * sum(self.b[i] * (NN[i] + LU[i]) for i in range(4)); u2 = un + h * sum(bhat[i] * (NN[i] + LU[i]) for i in range(4))
        _vec('axpy', un.size, 9 + 9 + 1); _vec('norm', un.size)
        return u1, float(np.linalg.norm(u1 - u2))

# ============================================================ exponential (exact phi via the backend) ============

class ARK3NI(Integrator, _Split):
    """ARK3-NI: ARS(3,4,3) with NONLINEAR implicit stages — the implicit part is the full stiff term f_stiff(u) (the
    conduction term with its state-dependent kappa), solved by Newton in every implicit stage; the explicit part is
    f - f_stiff. Same tableau as ARK3. Unlike ARK3 (linearly implicit: L_n u implicit, f - L_n u explicit, hence a
    stability limit that shrinks with kappa_max/dx^2), ARK3-NI has no M-dependent stability limit, so the large-M claim
    is made against IMEX in both of its common forms (decision 18 Oct 18:55).
    Newton: same helper, same tolerance policy as SDIRK3 (newton_tol 1e-9), modified Newton frozen at u_n with refresh
    (opts chord=True) or full Newton (default), preconditioner = one heat solve with L_n (the frozen conduction Jacobian).
    Counting: f_stiff = 1 f, its tangent = 1 J (base._fs/_jvps); the Newton preconditioner solves = nS."""
    name = 'ARK3-NI'; family = 'imex'; order = 3; nhist = 0
    g = ARK3.g; AI = ARK3.AI; AE = ARK3.AE; cn = ARK3.cn; b = ARK3.b
    def _stages(self, t, h):
        un = self.hist[-1][1]; Ln = self._split(un); I = self._eye(); g = self.g
        fs0 = self._fs(un, t); U = [un]; S = [fs0]; NN = [self._f(un, t) - fs0]; n = un.size; _vec('axpy', n)
        for i in range(1, 4):
            base = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * S[j] for j in range(1, i))
            ax, vo = _rhs_ops(i); _vec('axpy', n, ax); _vec('vop', n, vo)
            ti = t + self.cn[i] * h
            G = _cv(lambda V, base=base, ti=ti: V - base - h * g * self._fs(V, ti), n, axpy=2)
            Jg = lambda V, ti=ti: I - h * g * self._jac_stiff(V, ti)
            jmv = _cv(lambda V, v, ti=ti: v - h * g * self._jvps(V, v, ti), n, axpy=1)
            guess = self._guess(U[-1] + h * g * S[-1] if i > 1 else un + h * g * fs0, un); _vec('axpy', n)
            Lg = Ln if self.opts.get('precond_at', 'guess') == 'un' else self._L(guess)      # preconditioner: the conduction Jacobian at the stage guess (forming L is free, as for every scheme)
            Ui, _ = newton(G, Jg, guess, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=('shiftL', h * g, Lg), jmv=jmv, chord_at=self._chord(un))
            fsi = self._fs(Ui, ti); U.append(Ui); S.append(fsi); NN.append(self._f(Ui, ti) - fsi); _vec('axpy', n)
        return un, U, S, NN
    def _jac_stiff(self, u, t):
        """dense Jacobian of f_stiff (dense backend only; charged the n tangents it evaluates)"""
        n = u.size; J = np.empty((n, n))
        with LG.component('jacbuild'):
            for j in range(n):
                e = np.zeros(n); e[j] = 1.0; J[:, j] = self.p.jvp_stiff(u, e, t); self.c.nJ += 1     # one tangent per evaluation (measured)
                LG.charge('jv_stiff'); _vec('vop', n, 2)        # the tangent; e = zeros + the column store
        return J
    def step(self, t, h):
        un, U, S, NN = self._stages(t, h); _vec('axpy', un.size, 9)
        return un + h * sum(self.b[i] * (NN[i] + S[i]) for i in range(4))
    order_est = 2
    def step_est(self, t, h):
        """the step plus the same embedded second-order combination as ARK3 (no extra stage)"""
        un, U, S, NN = self._stages(t, h)
        c1, c2 = self.cn[1], self.cn[2]; bh2 = (0.5 - c1) / (c2 - c1); bh1 = 1.0 - bh2; bhat = [0.0, bh1, bh2, 0.0]
        u1 = un + h * sum(self.b[i] * (NN[i] + S[i]) for i in range(4)); u2 = un + h * sum(bhat[i] * (NN[i] + S[i]) for i in range(4))
        _vec('axpy', un.size, 9 + 9 + 1); _vec('norm', un.size)
        return u1, float(np.linalg.norm(u1 - u2))
