"""equations/conduction.py — families F1 (heater) and F2 (hot spot): nonlinear conduction on the periodic line,

    u_t = ( kappa(u) u_x )_x + S g(x) (1 - e^{-t/tau}),      kappa(u) = kappa0 u^n,   g = exp(-((x - pi)/w)^2)

F1 heater : u(x,0) = 1, source switches on (forcing transient, stiffness grows with u).
F2 hot spot: S = 0, u(x,0) = 1 + A g(x) (strong initial gradients, free decay).
Defaults reproduce the 18 Oct benchmark (n = 3, diff2, arith kappa, exact L). Stencil, transport law and L variant are
parameters and appear in the run label (io/naming.py)."""
import numpy as np
from .base import Equation
from . import operators as op

class Diffusive1D(Equation):
    """common machinery: grid, transport law, conservative diffusion, the split operator L in its three variants."""
    family = 'F0'; name = 'diffusive'
    PARAMS = ()                                  # (attribute, label key) pairs in label order, set by subclasses
    def __init__(self, M=128, kappa0=1.0, n_exp=3.0, T=1.0, diff='diff2', kmode='arith', Lvar='exact'):
        self.n = M; self.M = M; self.T = T; self.k0 = kappa0; self.n_exp = n_exp
        self.diff_order = {'diff2': 2, 'diff4': 4}[diff]; self.diff = diff; self.kmode = kmode; self.Lvar = Lvar
        self.dx = 2 * np.pi / M; self.x = (np.arange(M) + 0.5) * self.dx
        self._L_prev = None
    # ---- physics ----
    def kappa(self, u): return op.kappa_of(u, self.k0, self.n_exp)
    def diffusivity(self, u): return self.kappa(u)          # the coefficient field of the stiff operator (ML features / records)
    def cond(self, u): return op.diffusion(u, self.kappa(u), self.dx, self.diff_order, self.kmode)
    def admissible(self, u): return bool(np.all(np.isfinite(u)) and np.all(np.real(u) > 0))
    def f(self, u, t): return self.cond(u)
    @property
    def jac_bw(self):
        """diff2: 3-point flux stencil (bw 1); diff4: 4th-order flux + divergence (bw 3); any convection (upw5: faces from
        cells i-2..i+2, divergence -> i-3..i+2; cen4 + 6th-order dissipation: i-3..i+3) widens it to 3 (checked by test)"""
        return max(1 if self.diff_order == 2 else 3, 3 if getattr(self, 'conv', None) else 0)
    def f_stiff(self, u, t): return self.cond(u)              # the conduction term: what every L variant linearises
    # ---- the split operator ----
    def _L_exact(self, u):
        if op.LFORM_MODE == 'analytic': return self._L_analytic(u, frozen=False)
        return self._L_probe(u)
    def _L_probe(self, u):
        """the complex-step comb probe of the conduction Jacobian (the reference path; LFORM_MODE 'legacy' / 'vec')"""
        bw = 1 if self.diff_order == 2 else 3
        return op.banded_jacobian(lambda v: op.jvp_complex(self.cond, u, v), self.n, bw)
    def _L_analytic(self, u, frozen=False):
        """the same Jacobian in closed form (operators.diffusion_jacobian_diags; frozen: kappa' = 0), no tangent"""
        kc = self.kappa(u); dkc = np.zeros_like(kc) if frozen else op.dkappa_of(u, self.k0, self.n_exp)
        return op.periodic_banded(op.diffusion_jacobian_diags(u, kc, dkc, self.dx, self.diff_order, self.kmode), self.n)
    def _L_frozen(self, u):
        if op.LFORM_MODE == 'analytic': return self._L_analytic(u, frozen=True)
        kc = self.kappa(u); bw = 1 if self.diff_order == 2 else 3
        lin = lambda v: op.diffusion(v, kc, self.dx, self.diff_order, self.kmode)      # linear in v: kappa frozen
        return op.banded_jacobian(lin, self.n, bw)
    def L(self, u):
        if self.Lvar == 'exact': return self._L_exact(u)
        if self.Lvar == 'frozen': return self._L_frozen(u)
        if self.Lvar == 'lagged':
            Lnew = self._L_exact(u); Lout = self._L_prev if self._L_prev is not None else Lnew; self._L_prev = Lnew; return Lout
        raise ValueError(self.Lvar)
    # ---- naming ----
    @property
    def params(self):
        d = {k: getattr(self, a) for a, k in self.PARAMS}
        d.update(kappa=(self.k0, self.n_exp), diff=self.diff, kmode=self.kmode, L=self.Lvar)
        return d

class Heater1D(Diffusive1D):
    """F1: u_t = (kappa0 u^n u_x)_x + S g(x)(1 - e^{-t/tau}), u0 = 1. (18 Oct benchmark: S=50, w=0.4, tau=0.05, T=0.3, kappa0=1, n=3)"""
    family = 'F1'; name = 'heater'
    PARAMS = (('S', 'S'), ('tau', 'tau'), ('width', 'w'))
    def __init__(self, M=128, S=50.0, width=0.4, tau=0.05, T=0.3, kappa0=1.0, n_exp=3.0, **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.S, self.width, self.tau = S, width, tau
        self.g = np.exp(-((self.x - np.pi) / width) ** 2); self.autonomous = False; self.ft_cost = 0.1   # f_t = S g e^{-t/tau}/tau: no spatial operator, charged 0.1 f
    def u0(self): return np.ones(self.n)
    def f(self, u, t): return self.cond(u) + self.S * self.g * (1 - np.exp(-t / self.tau))

class HotSpot1D(Diffusive1D):
    """F2: u_t = (kappa0 u^n u_x)_x, u0 = 1 + A g(x). (18 Oct benchmark: A=3, w=0.4, T=0.1, kappa0=1, n=3)"""
    family = 'F2'; name = 'hotspot'
    PARAMS = (('A', 'A'), ('width', 'w'))
    def __init__(self, M=128, A=3.0, width=0.4, T=0.1, kappa0=1.0, n_exp=3.0, **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.A, self.width = A, width
    def u0(self): return 1.0 + self.A * np.exp(-((self.x - np.pi) / self.width) ** 2)
