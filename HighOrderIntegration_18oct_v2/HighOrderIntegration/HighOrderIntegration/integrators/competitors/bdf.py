"""BDF multistep competitors (ported from bench1d/schemes.py)."""
import numpy as np, math
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton
from .imex import _vec, _cv

class BDF2(Integrator):
    name = 'BDF2'; family = 'implicit'; order = 2; nhist = 1
    def step(self, t, h):
        un, um = self.hist[-1][1], self.hist[-2][1]; tn1 = t + h; I = self._eye(); n = un.size
        G = _cv(lambda u: u - 4 / 3 * un + um / 3 - 2 / 3 * h * self._f(u, tn1), n, axpy=3)
        Jg = lambda u: I - 2 / 3 * h * self._jac(u, tn1)
        jmv = _cv(lambda u, v: v - 2 / 3 * h * self._jvp(u, v, tn1), n, axpy=1)
        _vec('axpy', n, 2)                                   # the guess un + (un - um)
        u, _ = newton(G, Jg, self._guess(un + (un - um), un), self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=('shiftL', 2 / 3 * h, self._L(un)), jmv=jmv, chord_at=self._chord(un))
        return u

class BDF4(Integrator):
    name = 'BDF4'; family = 'implicit'; order = 4; nhist = 3
    def step(self, t, h):
        u0, u1, u2, u3 = [self.hist[-k][1] for k in (4, 3, 2, 1)]      # u_{n-3} .. u_n
        tn1 = t + h; I = self._eye()
        rhs = (48 * u3 - 36 * u2 + 16 * u1 - 3 * u0) / 25; n = u3.size; _vec('axpy', n, 3); _vec('scale', n)
        G = _cv(lambda u: u - rhs - 12 / 25 * h * self._f(u, tn1), n, axpy=2)
        Jg = lambda u: I - 12 / 25 * h * self._jac(u, tn1)
        jmv = _cv(lambda u, v: v - 12 / 25 * h * self._jvp(u, v, tn1), n, axpy=1)
        _vec('axpy', n, 2)                                   # the guess u3 + (u3 - u2)
        u, _ = newton(G, Jg, self._guess(u3 + (u3 - u2), u3), self.lin, tol=self.opts.get('newton_tol', 1e-9), counters=self.c, precond=('shiftL', 12 / 25 * h, self._L(u3)), jmv=jmv, chord_at=self._chord(u3))
        return u

