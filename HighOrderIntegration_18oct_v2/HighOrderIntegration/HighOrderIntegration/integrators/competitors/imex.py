"""IMEX competitors: _Split convention (L_n = L(u_n) frozen over the step, N = f - L_n u), SBDF2, CNAB2, ARK3 (+ embedded estimate)."""
import numpy as np, math
from fractions import Fraction as Fr
from ..base import Integrator
from ..linear.solvers import newton

class _Split:
    """mixin: split quantities with the frozen L_n."""
    def _split(self, un):
        Ln = self._L(un); return Ln
    def _N(self, Ln, u, t):
        return self._f(u, t) - self._Lv(Ln, u)

class SBDF2(Integrator, _Split):
    name = 'SBDF2'; family = 'imex'; order = 2; nhist = 1
    def step(self, t, h):
        (tn, un), (tm, um) = self.hist[-1], self.hist[-2]; Ln = self._split(un); I = np.eye(self.n)
        Nn, Nm = self._N(Ln, un, tn), self._N(Ln, um, tm)
        rhs = (4 * un - um) / 3 + 2 / 3 * h * (2 * Nn - Nm)
        return self.lin.heat_solve(I - 2 / 3 * h * Ln, rhs)

class CNAB2(Integrator, _Split):
    name = 'CNAB2'; family = 'imex'; order = 2; nhist = 1
    def step(self, t, h):
        (tn, un), (tm, um) = self.hist[-1], self.hist[-2]; Ln = self._split(un); I = np.eye(self.n)
        Nn, Nm = self._N(Ln, un, tn), self._N(Ln, um, tm)
        rhs = un + 0.5 * h * self._Lv(Ln, un) + h * (1.5 * Nn - 0.5 * Nm)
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
        un = self.hist[-1][1]; Ln = self._split(un); I = np.eye(self.n); g = self.g
        U = [un]; NN = [self._N(Ln, un, t)]; LU = [self._Lv(Ln, un)]
        for i in range(1, 4):
            rhs = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * LU[j] for j in range(1, i))
            Ui = self.lin.heat_solve(I - h * g * Ln, rhs)
            U.append(Ui); NN.append(self._N(Ln, Ui, t + self.cn[i] * h)); LU.append(self._Lv(Ln, Ui))
        return un + h * sum(self.b[i] * (NN[i] + LU[i]) for i in range(4))
    order_est = 2
    def step_est(self, t, h):
        """the step plus an embedded second-order estimate: bhat on the same stages with bhat_3 = 0, sum bhat = 1,
        sum bhat c = 1/2 (one linear combination of vectors already in hand; no extra stage)."""
        un = self.hist[-1][1]; Ln = self._split(un); I = np.eye(self.n); g = self.g
        U = [un]; NN = [self._N(Ln, un, t)]; LU = [self._Lv(Ln, un)]
        for i in range(1, 4):
            rhs = un + h * sum(self.AE[i][j] * NN[j] for j in range(i)) + h * sum(self.AI[i][j] * LU[j] for j in range(1, i))
            Ui = self.lin.heat_solve(I - h * g * Ln, rhs)
            U.append(Ui); NN.append(self._N(Ln, Ui, t + self.cn[i] * h)); LU.append(self._Lv(Ln, Ui))
        c1, c2 = self.cn[1], self.cn[2]; bh2 = (0.5 - c1) / (c2 - c1); bh1 = 1.0 - bh2; bhat = [0.0, bh1, bh2, 0.0]
        u1 = un + h * sum(self.b[i] * (NN[i] + LU[i]) for i in range(4)); u2 = un + h * sum(bhat[i] * (NN[i] + LU[i]) for i in range(4))
        return u1, float(np.linalg.norm(u1 - u2))

# ============================================================ exponential (exact phi via the backend) ============
