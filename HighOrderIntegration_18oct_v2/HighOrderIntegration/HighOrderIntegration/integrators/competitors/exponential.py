"""exponential competitors: ETDRK4, exponential Adams (EAM4, EAB3, EAM3), HEM2 (polynomial Hermite member), EXPRB43."""
import numpy as np
import math
from ...equations.banded_operator import BandedOperator, is_operator
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton
from .imex import _Split, _vec, _opc
from ...benchmark import ledger as LG
from ..sanaa.coefficients import two_step, E_LOCKED, E_DEG3_RATIONAL, deg3_family, estimator

def _lagrange_coeffs(nodes, hermite_node=None):
    """Coefficient rows c_{jk} (tau^k) of the interpolation basis on 'nodes' (plus derivative data at hermite_node)."""
    import numpy.polynomial.polynomial as P
    m = len(nodes) + (1 if hermite_node is not None else 0)
    V = np.zeros((m, m))
    for r, s in enumerate(nodes): V[r] = [s ** k for k in range(m)]
    if hermite_node is not None:
        V[-1] = [k * hermite_node ** (k - 1) if k >= 1 else 0.0 for k in range(m)]
    C = np.linalg.solve(V, np.eye(m))        # columns: basis polynomials' coefficients
    return [C[:, j] for j in range(m)]

def _weights(phis, coeffs, h):
    """W_j = h * sum_k c_jk k! phi_{k+1}(hL) for each basis polynomial j (phis[k] = phi_k)."""
    out = []
    for c in coeffs:
        W = sum(float(ck) * math.factorial(k) * phis[k + 1] for k, ck in enumerate(c))
        out.append(h * W)
    return out

class ETDRK4(Integrator, _Split):
    """Krogstad (2005) ETDRK4-B. 9 phi-actions per step."""
    name = 'ETDRK4'; family = 'exponential'; order = 4; nhist = 0
    def step(self, t, h):
        un = self.hist[-1][1]; Ln = self._split(un)
        ph2 = self.lin.phi_matrices(0.5 * h * Ln, 2); ph1 = self.lin.phi_matrices(h * Ln, 3); A = self.lin.phi_apply
        _opc('scale', Ln, 2); _vec('axpy', un.size, 10)     # 0.5 h L, h L; a: 1, b: 2, c: 3, u_{n+1}: 4 (the 4 N: in _N)
        Nn = self._N(Ln, un, t)
        a = A(ph2, {0: 1.0}, un) + 0.5 * h * A(ph2, {1: 1.0}, Nn); Na = self._N(Ln, a, t + h / 2)
        b = a + h * A(ph2, {2: 1.0}, Na - Nn); Nb = self._N(Ln, b, t + h / 2)
        E1un = A(ph1, {0: 1.0}, un)
        c = E1un + h * A(ph1, {1: 1.0}, Nn) + 2 * h * A(ph1, {2: 1.0}, Nb - Nn); Nc = self._N(Ln, c, t + h)
        return (E1un + h * A(ph1, {1: 1.0, 2: -3.0, 3: 4.0}, Nn) + 2 * h * A(ph1, {2: 1.0, 3: -2.0}, Na + Nb) + h * A(ph1, {3: 4.0, 2: -1.0}, Nc))

class ExpMultistep(Integrator, _Split):
    """Exponential multistep with exact phi-weights on the given nodes (tau units of h; new level = 1).
    implicit if 1 in nodes; hermite=True adds Ndot at the new level (HEM). History N re-formed with the current L_n
    (Hochbruck-Ostermann linearised form). Chord Jacobian for Newton."""
    family = 'exponential'
    def __init__(self, problem, nodes=(-2, -1, 0, 1), hermite=False, L_scale=1.0, **kw):
        super().__init__(problem, **kw)
        self.nodes = list(nodes); self.hermite = hermite; self.L_scale = L_scale
        self.implicit = 1 in self.nodes; self.nhist = -min(self.nodes)
        self.coeffs = _lagrange_coeffs(self.nodes, 1 if hermite else None)
        self.kmax = len(self.coeffs)
        self.name = kw.get('name', ('HEM' if hermite else ('EAM' if self.implicit else 'EAB')) + str(len(self.nodes) - (1 if self.implicit else 0)))
        self.order = len(self.coeffs) + (0 if self.implicit or hermite else 0)
    def step(self, t, h):
        un = self.hist[-1][1]; Ln = self.L_scale * self._L(un); I = self._eye(); n = un.size
        phis = self.lin.phi_matrices(h * Ln, self.kmax); A = self.lin.phi_apply
        _opc('scale', Ln, 2)                               # L_scale * L, h * L
        Wbox = []                                 # dense weight matrices, formed lazily (dense Newton path only, v5)
        def W_of(j):
            if not Wbox: Wbox.append(_weights(self.lin.phi_dense(phis), self.coeffs, h))
            return Wbox[0][j]
        wdict = [{k + 1: h * float(ck) * math.factorial(k) for k, ck in enumerate(c)} for c in self.coeffs]
        R = A(phis, {0: 1.0}, un)
        for j, s in enumerate(self.nodes):
            if s <= 0:
                tj, uj = self.hist[-1 + s]; fj = self._f(uj, tj); _vec('axpy', n, 2)
                R = R + A(phis, wdict[j], fj - self._Lv(Ln, uj))
        if not self.implicit:
            return R
        j1 = self.nodes.index(1); tn1 = t + h
        Fbox = [None, None]     # f cached at the Newton iterate (16 Oct fix: it was re-evaluated per Krylov vector)
        def G(u):
            _vec('axpy', n, 3, comp='newton')
            fu = self._f(u, tn1); Fbox[0] = u; Fbox[1] = fu; Nu = fu - self._Lv(Ln, u); g = u - A(phis, wdict[j1], Nu) - R
            if self.hermite:
                _vec('axpy', n, 3, comp='newton'); _vec('scale', n, comp='newton')
                Nd = self._jvp(u, fu, tn1) - self._Lv(Ln, fu) + self._ft(u, tn1); g = g - A(phis, wdict[-1], h * Nd)
            return g
        def Jg(u):
            J = self._jac(u, tn1); JmL = J - Ln; Jm = I - W_of(j1) @ JmL
            if self.hermite: Jm = Jm - h * (W_of(-1) @ (JmL @ J))
            return Jm
        def jmv(u, v):
            _vec('axpy', n, 2, comp='newton')
            Jv = self._jvp(u, v, tn1); out = v - A(phis, wdict[j1], Jv - self._Lv(Ln, v))
            if self.hermite:
                JJv = self._jvp(u, Jv, tn1)
                if hasattr(self.p, 'hvp'):
                    if Fbox[0] is not None: _vec('vop', n, comp='newton')     # np.array_equal
                    f0 = Fbox[1] if (Fbox[0] is not None and np.array_equal(Fbox[0], u)) else self._f(u, tn1)
                    self.c.nJ += 1; JJv = JJv + self.p.hvp(u, v, f0, tn1)
                    LG.charge('jv'); _vec('axpy', n, comp='newton')            # the Hessian term = one tangent (as nJ)
                _vec('axpy', n, 2, comp='newton'); _vec('scale', n, comp='newton')
                out = out - A(phis, wdict[-1], h * (JJv - self._Lv(Ln, Jv)))
            return out
        if len(self.hist) > 1: _vec('axpy', n)              # the guess 2 un - u_{n-1}
        u, _ = newton(G, Jg, self._guess(2 * un - self.hist[-2][1], un) if len(self.hist) > 1 else un, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=None, jmv=jmv, chord_at=self._chord(un))
        return u

class EAM4(ExpMultistep):
    name = 'EAM4'; order = 4
    def __init__(self, p, **kw): super().__init__(p, nodes=(-2, -1, 0, 1), hermite=False, name='EAM4', **kw)
class EAB3(ExpMultistep):
    name = 'EAB3'; order = 3
    def __init__(self, p, **kw): super().__init__(p, nodes=(-2, -1, 0), hermite=False, name='EAB3', **kw)
class EAM3(ExpMultistep):          # ablation: our nodes without the derivative
    name = 'EAM3'; order = 3
    def __init__(self, p, **kw): super().__init__(p, nodes=(-1, 0, 1), hermite=False, name='EAM3 (ours, Ndot off)', **kw)
class HEM2(ExpMultistep):
    name = 'HEM2'; order = 4; family = 'ours'
    def __init__(self, p, L_scale=1.0, **kw):
        super().__init__(p, nodes=(-1, 0, 1), hermite=True, L_scale=L_scale, name='HEM2 exact' + ('' if L_scale == 1 else f' (L={L_scale}J)'), **kw)
        self.family = 'ours'

class EXPRB43(Integrator):
    """Hochbruck-Ostermann-Schweitzer (2009) exprb43: exponential Rosenbrock, order 4, full Jacobian each step.
    Non-autonomous problems are handled in the augmented autonomous form (t appended to the state)."""
    name = 'EXPRB43'; family = 'exponential'; order = 4; nhist = 0
    def step(self, t, h):
        un = self.hist[-1][1]; aut = getattr(self.p, 'autonomous', True)
        Jn = self._jac(un, t); fn = self._f(un, t)
        if not aut:   # augment: w = [u; t], F(w) = [f(u,t); 1], J_aug = [[J, f_t],[0, 0]]
            ftn = self._ft(un, t); n = self.n
            if is_operator(Jn):       # v5: the augmented Jacobian stays an operator (the f_t column as explicit corner entries)
                with LG.atomic(f'aug_build[n={n}]'):
                    Ja = Jn.embed(n + 1) + BandedOperator(n + 1, {}, {(i, n): ftn[i] for i in range(n)})
            else:
                with LG.atomic(f'aug_build_dense[n={n}]'):
                    Ja = np.zeros((n + 1, n + 1)); Ja[:n, :n] = Jn; Ja[:n, n] = ftn
            Fa = lambda w: np.concatenate([self._f(w[:n], w[n]), [1.0]])
            wn = np.concatenate([un, [t]]); Fn = np.concatenate([fn, [1.0]])
        else:
            Ja, Fa, wn, Fn = Jn, (lambda w: self._f(w, t)), un, fn
        na = wn.size
        # counted: the concatenations (wn, Fn, Fa x 2) when augmented; 11 axpy (g0 1, U2 1, D2 2, U3 2, D3 2, w1 3); 0.5 h Ja
        # and h Ja; the 3 raw Ja @ w: a BandedOperator @ charges bmatvec itself (lane B2), a dense Ja is charged here
        _vec('axpy', na, 11); _vec('vop', na, 0 if aut else 4); _opc('scale', Ja, 2)
        if not is_operator(Ja): LG.charge(f'dense_matvec[n={na}]', 3)
        gn = lambda w: Fa(w) - Ja @ w
        ph2 = self.lin.phi_matrices(0.5 * h * Ja, 1); ph1 = self.lin.phi_matrices(h * Ja, 4); A = self.lin.phi_apply
        g0 = Fn - Ja @ wn
        U2 = wn + 0.5 * h * A(ph2, {1: 1.0}, Fn); D2 = gn(U2) - g0
        p1Fn = A(ph1, {1: 1.0}, Fn)
        U3 = wn + h * p1Fn + h * A(ph1, {1: 1.0}, D2); D3 = gn(U3) - g0
        w1 = wn + h * p1Fn + h * A(ph1, {3: 16.0, 4: -48.0}, D2) + h * A(ph1, {3: -2.0, 4: 12.0}, D3)
        return w1[:self.n] if not aut else w1

# ============================================================ Rosenbrock ======================================
