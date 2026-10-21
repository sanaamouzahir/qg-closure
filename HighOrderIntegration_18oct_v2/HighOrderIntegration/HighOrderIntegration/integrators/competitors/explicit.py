"""explicit Runge–Kutta competitors (ported from bench1d/schemes.py)."""
import numpy as np, math
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton
from .imex import _vec

class SSPRK3(Integrator):
    name = 'SSPRK3'; family = 'explicit'; order = 3; nhist = 0
    def step(self, t, h):
        u = self.hist[-1][1]; _vec('axpy', u.size, 5)        # u1: 1, u2: 2, u_{n+1}: 2
        u1 = u + h * self._f(u, t)
        u2 = 0.75 * u + 0.25 * (u1 + h * self._f(u1, t + h))
        return u / 3 + 2 / 3 * (u2 + h * self._f(u2, t + h / 2))

# ============================================================ fully implicit ===================================
