"""equations/acoustics.py — DEFERRED: linear acoustics and the acoustic low-Mach heater (stiff hyperbolic part outside L).
Kept for later; not in the ensemble (ported from bench1d/problems.py)."""
import numpy as np
from . import operators as op
from .base import Equation as Problem

class Acoustics1D(Problem):
    """P4: linear acoustics with weak stiff diffusion on p: u_t + c p_x = 0, p_t + c u_x = eps p_xx, periodic, spectral-accurate
    central differences (4th order). State [u; p]. L = the diffusion block (stiff), N = the acoustic part."""
    name = 'acoustics'
    def __init__(self, M=256, c=1.0, eps=1e-2, T=None, k=1):
        self.n = 2 * M; self.M = M; self.c = c; self.eps = eps; self.k = k
        self.dx = 2 * np.pi / M; self.x = (np.arange(M) + 0.5) * self.dx
        self.period = 2 * np.pi / (c * k); self.T = 10 * self.period if T is None else T
    def u0(self):
        return np.concatenate([np.sin(self.k * self.x), np.sin(self.k * self.x)])     # right-running wave
    def dx1(self, q):  # 4th-order central first derivative
        return (8 * (np.roll(q, -1) - np.roll(q, 1)) - (np.roll(q, -2) - np.roll(q, 2))) / (12 * self.dx)
    def dxx(self, q):
        return (-np.roll(q, 2) + 16 * np.roll(q, 1) - 30 * q + 16 * np.roll(q, -1) - np.roll(q, -2)) / (12 * self.dx ** 2)
    def f(self, w, t):
        u, p = w[:self.M], w[self.M:]
        return np.concatenate([-self.c * self.dx1(p), -self.c * self.dx1(u) + self.eps * self.dxx(p)])
    def L(self, w):
        M = self.M; B = op.banded_jacobian(lambda v: self.eps * self.dxx(v), M, 2)     # the diffusion block (linear), operator form (v5)
        return B.embed(2 * M, offset=M)

class LowMachHeater1D(Acoustics1D):
    """P5 (added 15 Oct, 21:40): stiff acoustics OUTSIDE L. u_t + c p_x = 0,  p_t + c u_x = eps p_xx + S g(x)(1 - e^{-t/tau}),
    periodic, well-prepared start (u = 0, p = 1). L = the diffusion block only (what a heat multigrid can solve); the acoustic
    coupling (speed c) sits in N. The solution is a slow pressure rise plus acoustic ringing of relative amplitude ~ S w / c:
    a scheme explicit in N is limited to dt < ~2.5 dx / c, a scheme implicit in N is not. Error = relative L2 at T (full state)."""
    name = 'lowmach_heater'
    def __init__(self, M=64, c=200.0, eps=0.05, S=1.0, width=0.4, tau=0.05, T=0.5):
        super().__init__(M=M, c=c, eps=eps, T=T, k=1); self.S, self.width, self.tau = S, width, tau
        self.g = np.exp(-((self.x - np.pi) / width) ** 2); self.autonomous = False; self.ft_cost = 0.1   # f_t = S g e^{-t/tau}/tau: no spatial operator, charged 0.1 f
    def u0(self): return np.concatenate([np.zeros(self.M), np.ones(self.M)])
    def f(self, w, t):
        u, p = w[:self.M], w[self.M:]
        return np.concatenate([-self.c * self.dx1(p), -self.c * self.dx1(u) + self.eps * self.dxx(p) + self.S * self.g * (1 - np.exp(-t / self.tau))])
