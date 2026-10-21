"""SDIRK3 and Enright second-derivative competitors (ported from bench1d/schemes.py)."""
import numpy as np, math
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton
from ...benchmark import ledger as LG
from .imex import _vec, _cv, _tap_scale

class SDIRK3(Integrator):
    """Alexander (1977) 3-stage, L-stable, order 3."""
    name = 'SDIRK3'; family = 'implicit'; order = 3; nhist = 0
    g = 0.4358665215084590
    def step(self, t, h):
        g = self.g; un = self.hist[-1][1]; I = self._eye(); Ln = self._L(un)
        b1 = -(6 * g * g - 16 * g + 1) / 4; b2 = (6 * g * g - 20 * g + 5) / 4
        A = [[g, 0, 0], [(1 - g) / 2, g, 0], [b1, b2, g]]; c = [g, (1 + g) / 2, 1.0]
        F = []; n = un.size
        for i in range(3):
            base = un + h * sum(A[i][j] * F[j] for j in range(i))
            if i: _vec('axpy', n, i + 1)
            else: _vec('vop', n)                             # un + 0 (empty sum)
            if F: _vec('scale', n); _vec('axpy', n)           # the guess F[-1] * h * g + base
            ti = t + c[i] * h
            G = _cv(lambda U: U - base - h * g * self._f(U, ti), n, axpy=2)
            Jg = lambda U: I - h * g * self._jac(U, ti)
            jmv = _cv(lambda U, v, ti=ti: v - h * g * self._jvp(U, v, ti), n, axpy=1)
            U, _ = newton(G, Jg, (F[-1] * h * g + base) if F else un, self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=('shiftL', h * g, Ln), jmv=jmv, chord_at=self._chord(un))
            F.append(self._f(U, ti))
        _vec('axpy', n, 3)
        return un + h * (b1 * F[0] + b2 * F[1] + g * F[2])

class Enright2(Integrator):
    """Enright (1974) k = 2 second-derivative method, order 4, A-stable: our x = 0 limit applied to the full f.
    u_{n+1} = u_n + h(29/48 f_{n+1} + 5/12 f_n - 1/48 f_{n-1}) - h^2/8 (J f)_{n+1}. Chord Jacobian (Hessian dropped)."""
    name = 'Enright2'; family = 'implicit'; order = 4; nhist = 1
    def step(self, t, h):
        un, um = self.hist[-1][1], self.hist[-2][1]; tn, tm, tn1 = self.hist[-1][0], self.hist[-2][0], t + h
        fn, fm = self._f(un, tn), self._f(um, tm); I = self._eye(); Fbox = [None, None]   # f cached at the Newton iterate (16 Oct fix: it was re-evaluated per Krylov vector)
        n = un.size
        def G(u):
            _vec('axpy', n, 6, comp='newton')                # fd: 1; residual: 2 inner + 3 outer
            fu = self._f(u, tn1); Fbox[0] = u; Fbox[1] = fu; fd = self._jvp(u, fu, tn1) + self._ft(u, tn1)
            return u - un - h * (29 / 48 * fu + 5 / 12 * fn - 1 / 48 * fm) + h * h / 8 * fd
        def Jg(u):
            J = self._jac(u, tn1); return I - 29 / 48 * h * J + h * h / 8 * (J @ J)
        def jmv(u, v):
            Jv = self._jvp(u, v, tn1); JJv = self._jvp(u, Jv, tn1)
            if hasattr(self.p, 'hvp'):
                if Fbox[0] is not None: _vec('vop', n, comp='newton')     # np.array_equal
                f0 = Fbox[1] if (Fbox[0] is not None and np.array_equal(Fbox[0], u)) else self._f(u, tn1)
                self.c.nJ += 1; JJv = JJv + self.p.hvp(u, v, f0, tn1)
                LG.charge('jv'); _vec('axpy', n, comp='newton')            # the Hessian term = one tangent (as nJ)
            _vec('axpy', n, 2, comp='newton')
            return v - 29 / 48 * h * Jv + h * h / 8 * JJv
        _vec('axpy', n, 2)                                   # the guess un + (un - um)
        u, _ = newton(G, Jg, self._guess(un + (un - um), un), self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=('poly', [1.0, -29 / 48, 1 / 8], h * _tap_scale(self._L(un))), jmv=jmv, chord_at=self._chord(un))   # its own x=0 operator, factored: 2 heat solves
        return u

# ============================================================ IMEX (linear L_n implicit, N explicit) ===========
