"""s8_problems.py -- the scalar split test problem of spec Sec. 1 rule 5(a) (the 1-D heat case is the final job's F1_n1, built
by hermes_cases / splits.make_equation, not here):
    u' = lam_L u + lam_N u + g(t),  lam_L = -1 (in L), lam_N = -1/2 (explicit),  exact solution u = cos(4 t),
    g(t) = -4 sin(4 t) - (lam_L + lam_N) cos(4 t),  u(0) = 1.
Equation contract of equations/base.py (f, L dense 1 x 1, jvp, jac, ft, u0, ref_at, autonomous False)."""
import numpy as np
from HighOrderIntegration.equations.base import Equation


class ScalarSplit(Equation):
    name = 'scalar_split'; n = 1; autonomous = False; family = 'S8scalar'
    def __init__(self, lamL=-1.0, lamN=-0.5, T=2.0, omega=4.0):
        self.lamL, self.lamN, self.T, self.om = float(lamL), float(lamN), float(T), float(omega)
        self.ft_cost = 0.1; self.M = 1
    def g(self, t): return -self.om * np.sin(self.om * t) - (self.lamL + self.lamN) * np.cos(self.om * t)
    def f(self, u, t): return (self.lamL + self.lamN) * u + self.g(t)
    def L(self, u): return np.array([[self.lamL]])
    def jac(self, u, t): return np.array([[self.lamL + self.lamN]])
    def jvp(self, u, v, t, h=None): return (self.lamL + self.lamN) * v
    def f_stiff(self, u, t): return self.lamL * u
    def jvp_stiff(self, u, v, t, h=None): return self.lamL * v
    def ft(self, u, t, h=None):
        return np.full_like(np.asarray(u, dtype=float), -self.om ** 2 * np.cos(self.om * t) + (self.lamL + self.lamN) * self.om * np.sin(self.om * t))
    def u0(self): return np.array([1.0])
    def ref_at(self, t): return np.array([np.cos(self.om * t)])
    def admissible(self, u): return bool(np.all(np.isfinite(u)))
