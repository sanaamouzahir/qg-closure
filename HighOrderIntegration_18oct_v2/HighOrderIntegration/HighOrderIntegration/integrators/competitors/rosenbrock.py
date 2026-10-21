"""ROS3P (Lang–Verwer) with its embedded estimate (ported from bench1d/schemes.py)."""
import numpy as np, math
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton
from .imex import _vec, _cv

class ROS3P(Integrator):
    """Lang-Verwer (2001) ROS3P: order 3, L-stable, 3 stages, one Jacobian per step. Non-autonomous via f_t (complex step)."""
    name = 'ROS3P'; family = 'rosenbrock'; order = 3; nhist = 0
    g = 7.886751345948129e-01
    a = [[0, 0, 0], [1.267949192431123, 0, 0], [1.267949192431123, 0, 0]]
    cc = [[0, 0, 0], [-1.607695154586736, 0, 0], [-3.464101615137755, -1.732050807568877, 0]]
    b = [2.0, 0.5773502691896258, 0.4226497308103742]
    alpha = [0.0, 1.0, 1.0]; gam = [7.886751345948129e-01, -0.2113248654051871, -1.077350269189626]
    def step(self, t, h):
        un = self.hist[-1][1]; ft = self._ft(un, t); I = self._eye(); Ln = self._L(un)
        dense = self.lin.name == 'dense'
        if dense:
            J = self._jac(un, t); A = I / (h * self.g) - J
        n = un.size; matvec = _cv(lambda v: v / (h * self.g) - self._jvp(un, v, t), n, axpy=1)
        K = []
        for i in range(3):
            Ui = un + sum(self.a[i][j] * K[j] for j in range(i))
            rhs = self._f(Ui, t + self.alpha[i] * h) + sum(self.cc[i][j] / h * K[j] for j in range(i)) + h * self.gam[i] * ft
            if i: _vec('axpy', n, (i + 1) + (i + 2))            # Ui: sum + 1; rhs: sum + 2
            else: _vec('vop', n, 2); _vec('axpy', n)           # un + 0, f + 0 (empty sums); + h gam ft
            if dense: K.append(self.lin.shifted_solve(matvec, rhs, None, A=A))
            else: K.append(self.lin.shifted_solve(matvec, rhs, ('shiftL', h * self.g, Ln)) )
        _vec('axpy', n, 4)
        return un + sum(self.b[i] * K[i] for i in range(3))
    bhat = [2.113248654051871, 1.0, 0.4226497308103742]      # Lang-Verwer embedded order-2 weights
    order_est = 2
    def step_est(self, t, h):
        un = self.hist[-1][1]; ft = self._ft(un, t); I = self._eye(); Ln = self._L(un)
        dense = self.lin.name == 'dense'
        if dense:
            J = self._jac(un, t); A = I / (h * self.g) - J
        n = un.size; matvec = _cv(lambda v: v / (h * self.g) - self._jvp(un, v, t), n, axpy=1)
        K = []
        for i in range(3):
            Ui = un + sum(self.a[i][j] * K[j] for j in range(i))
            rhs = self._f(Ui, t + self.alpha[i] * h) + sum(self.cc[i][j] / h * K[j] for j in range(i)) + h * self.gam[i] * ft
            if i: _vec('axpy', n, (i + 1) + (i + 2))            # Ui: sum + 1; rhs: sum + 2
            else: _vec('vop', n, 2); _vec('axpy', n)           # un + 0, f + 0 (empty sums); + h gam ft
            if dense: K.append(self.lin.shifted_solve(matvec, rhs, None, A=A))
            else: K.append(self.lin.shifted_solve(matvec, rhs, ('shiftL', h * self.g, Ln)))
        u1 = un + sum(self.b[i] * K[i] for i in range(3)); u2 = un + sum(self.bhat[i] * K[i] for i in range(3))
        _vec('axpy', n, 4 + 4 + 1); _vec('norm', n)
        return u1, float(np.linalg.norm(u1 - u2))

# ============================================================ ours: rational HEM2 ===============================
