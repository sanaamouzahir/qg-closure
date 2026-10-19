"""equations/advection.py — family F6: a scalar transported by a prescribed, decaying velocity field with nonlinear
diffusion — the passive scalar in a Taylor–Green-like field, and the cleanest order check (linear for n = 0):

    theta_t + ( a(x,t) theta )_x = ( kappa(theta) theta_x )_x,     a(x,t) = A sin(x) e^{-nu t},   kappa = kappa0 theta^n
    theta(x,0) = 1 + b cos(2x)  (> 0)

Convection in the remainder (upwind by the sign of a), diffusion in L; the velocity sign changes in x, so both upwind
directions are exercised. Non-autonomous through a(x,t)."""
import numpy as np
from .conduction import Diffusive1D
from . import operators as op

class Advection1D(Diffusive1D):
    family = 'F6'; name = 'advection'
    PARAMS = (('A', 'A'), ('nu', 'nu'), ('b', 'b'))
    def __init__(self, M=128, A=1.0, nu=0.5, b=0.5, T=1.0, kappa0=0.05, n_exp=1.0, conv='upw5', **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.A, self.nu, self.b, self.conv = A, nu, b, conv
        self.xf = self.x + 0.5 * self.dx; self.autonomous = False; self.ft_cost = 1.0
    def u0(self): return 1.0 + self.b * np.cos(2 * self.x)
    def a_face(self, t): return self.A * np.sin(self.xf) * np.exp(-self.nu * t)
    def f(self, u, t): return -op.advective_flux_div(u, self.a_face(t), self.dx, self.conv) + self.cond(u)
    @property
    def params(self):
        d = super().params; d['conv'] = self.conv; return d
