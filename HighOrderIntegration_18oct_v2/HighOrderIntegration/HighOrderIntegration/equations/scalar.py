"""equations/scalar.py — scalar test equations for the order/stability unit tests (ported from bench1d/problems.py)."""
import numpy as np
from .base import Equation as Problem

class Linear2(Problem):
    """T1: u' = (lamL + lamN) u, split L = [[lamL]]. Complex scalars. Reference exact."""
    name = 'linear2'; n = 1
    def __init__(self, lamL, lamN, T=1.0):
        self.lamL, self.lamN, self.T = lamL, lamN, T
    def f(self, u, t): return (self.lamL + self.lamN) * u
    def L(self, u): return np.array([[self.lamL]], dtype=complex)
    def jac(self, u, t): return np.array([[self.lamL + self.lamN]], dtype=complex)
    def jvp(self, u, v, t): return (self.lamL + self.lamN) * v
    def f_stiff(self, u, t): return self.lamL * u          # analytic: the complex-step default is invalid on a complex state
    def jvp_stiff(self, u, v, t): return self.lamL * v
    def u0(self): return np.array([1.0 + 0.0j])
    def ref_at(self, t): return np.exp((self.lamL + self.lamN) * t) * self.u0()

class ProtheroRobinson(Problem):
    """T2: u' = lam (u - g(t)) + g'(t), g = sin t, u(0) = 0 -> u = g exactly. partition: 'L' (lam in L) or 'N' (L = 0)."""
    name = 'prothero_robinson'; n = 1; autonomous = False
    def __init__(self, lam=-1e3, partition='L', T=2 * np.pi):
        self.lam, self.partition, self.T = lam, partition, T
    def g(self, t): return np.sin(t)
    def gp(self, t): return np.cos(t)
    def f(self, u, t): return self.lam * (u - self.g(t)) + self.gp(t)
    def L(self, u): return np.array([[self.lam if self.partition == 'L' else 0.0]])
    def jac(self, u, t): return np.array([[self.lam]])
    def jvp(self, u, v, t): return self.lam * v
    def u0(self): return np.array([0.0])
    def ref_at(self, t): return np.array([self.g(t)])
    def dt_explicit(self, u, t=0.0, C=2.51): return C / abs(self.lam)
