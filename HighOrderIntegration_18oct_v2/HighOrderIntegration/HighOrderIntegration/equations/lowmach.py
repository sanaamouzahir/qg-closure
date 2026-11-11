"""equations/lowmach.py — family F5: the low-Mach heated gas in 1-D (no acoustics), a two-field system with a global
constraint — the closest 1-D relative of the 3-D low-Mach heater cases.

Ideal gas, R = 1, c_p = gamma/(gamma - 1), thermodynamic pressure p0(t) uniform, rho = p0 / T.
    energy      rho c_p (T_t + u T_x) = ( kappa(T) T_x )_x + Q(x,t) + dp0/dt,       kappa(T) = kappa0 T^n
    continuity  u_x = (gamma - 1)/(gamma p0) [ (kappa T_x)_x + Q ] - (1/(gamma p0)) dp0/dt      (the low-Mach constraint)
    pressure    dp0/dt = (gamma - 1) <Q>        (periodic domain: the mean of u_x vanishes; conduction integrates to zero)
    source      Q = S g(x) (1 - e^{-t/tau}),  g = exp(-((x - pi)/w)^2)
State w = [T_0 .. T_{M-1}, p0]; the velocity is DIAGNOSTIC: u_{i+1/2} = cumulative sum of the divergence field, zero mean.
Properties carried over from 3-D: variable density, expansion velocity convecting the temperature (in the remainder, upwind
by the sign of the diagnostic velocity), nonlinear conduction with a state-dependent prefactor T/(p0 c_p) (in L), a
time-dependent source, a global coupling through p0. Initial state T = 1, p0 = 1 (well prepared, no acoustics by construction)."""
import numpy as np
from .base import Equation
from . import operators as op

class LowMachHeatedGas1D(Equation):
    family = 'F5'; name = 'lowmach'
    PARAMS = (('S', 'S'), ('tau', 'tau'), ('width', 'w'), ('gamma', 'g'))
    def __init__(self, M=128, S=5.0, width=0.4, tau=0.05, T=0.5, kappa0=0.05, n_exp=0.7, gamma=1.4, conv='upw5', diff='diff2', kmode='arith', Lvar='exact'):
        self.M = M; self.n = M + 1; self.T = T; self.S, self.width, self.tau, self.gamma = S, width, tau, gamma
        self.k0, self.n_exp, self.conv, self.diff, self.kmode, self.Lvar = kappa0, n_exp, conv, diff, kmode, Lvar
        self.diff_order = {'diff2': 2, 'diff4': 4}[diff]; self.cp = gamma / (gamma - 1.0)
        self.dx = 2 * np.pi / M; self.x = (np.arange(M) + 0.5) * self.dx; self.g = np.exp(-((self.x - np.pi) / width) ** 2)
        self.autonomous = False; self.ft_cost = 0.1; self._L_prev = None
    def u0(self): return np.concatenate([np.ones(self.M), [1.0]])
    def admissible(self, w): return bool(np.all(np.isfinite(w)) and np.all(np.real(w) > 0))
    # ---- pieces ----
    def Q(self, t): return self.S * self.g * (1 - np.exp(-t / self.tau))
    def kappa(self, T): return op.kappa_of(T, self.k0, self.n_exp)
    def diffusivity(self, w):
        T, p0 = w[:self.M], w[self.M]; return np.concatenate([T * self.kappa(T) / (p0 * self.cp), [1e-12]])   # effective diffusivity, p0 slot inert
    def cond(self, T): return op.diffusion(T, self.kappa(T), self.dx, self.diff_order, self.kmode)
    def stiff(self, T, p0):
        """the conduction term with its density prefactor: T/(p0 c_p) (kappa T_x)_x — this is what L linearises"""
        return T / (p0 * self.cp) * self.cond(T)
    def f_stiff(self, w, t):
        """the conduction block with its density prefactor (the p0 slot carries no stiff term)"""
        T, p0 = w[:self.M], w[self.M]; return np.concatenate([self.stiff(T, p0), [0.0 * p0]])
    def velocity_face(self, div):
        u = np.cumsum(div) * self.dx            # u_{i+1/2} = sum_{j<=i} d_j dx (periodic since sum d_j = 0)
        return u - np.mean(u)
    def f(self, w, t):
        T, p0 = w[:self.M], w[self.M]; Q = self.Q(t); Qbar = np.mean(Q); dp0 = (self.gamma - 1.0) * Qbar
        C = self.cond(T)
        div = (self.gamma - 1.0) / (self.gamma * p0) * (C + Q - Qbar)
        uf = self.velocity_face(div)
        conv = op.advective_flux_div(T, uf, self.dx, self.conv) - T * div      # u T_x = (uT)_x - T u_x
        Tt = T / (p0 * self.cp) * (C + Q + dp0) - conv
        return np.concatenate([Tt, [dp0]])
    # ---- the split operator: the stiff conduction block only ----
    def L(self, w):
        T, p0 = w[:self.M], w[self.M]; bw = 1 if self.diff_order == 2 else 3
        if op.LFORM_MODE == 'analytic':
            # closed form (operators.LFORM_MODE, item 2): d/dT [T/(p0 c_p) cond(T)] = diag(cond/(p0 c_p)) + diag(T/(p0 c_p)) J_cond;
            # 'frozen' = pref * (kappa frozen) operator, no diagonal term
            frozen = self.Lvar == 'frozen'; kc = self.kappa(T); pref = T / (p0 * self.cp)
            dkc = np.zeros_like(kc) if frozen else op.dkappa_of(T, self.k0, self.n_exp)
            D = op.diffusion_jacobian_diags(T, kc, dkc, self.dx, self.diff_order, self.kmode)
            D = {d: pref * Dd for d, Dd in D.items()}
            if not frozen: D[0] = D[0] + self.cond(T) / (p0 * self.cp)
            B = op.periodic_banded(D, self.M)
        elif self.Lvar == 'frozen':
            kc = self.kappa(T); pref = T / (p0 * self.cp)
            lin = lambda v: pref * op.diffusion(v, kc, self.dx, self.diff_order, self.kmode)
            B = op.banded_jacobian(lin, self.M, bw)
        else:
            B = op.banded_jacobian(lambda v: op.jvp_complex(lambda TT: self.stiff(TT, p0), T, v), self.M, bw)
        Lm = B.embed(self.n)                                   # the p0 slot carries no stiff term (v5: operator form)
        if self.Lvar == 'lagged':
            out = self._L_prev if self._L_prev is not None else Lm; self._L_prev = Lm; return out
        return Lm
    @property
    def params(self):
        d = {k: getattr(self, a) for a, k in self.PARAMS}
        d.update(kappa=(self.k0, self.n_exp), conv=self.conv, diff=self.diff, kmode=self.kmode, L=self.Lvar); return d
    # ---- diagnostics ----
    def velocity(self, w, t):
        T, p0 = w[:self.M], w[self.M]; Q = self.Q(t)
        return self.velocity_face((self.gamma - 1.0) / (self.gamma * p0) * (self.cond(T) + Q - np.mean(Q)))
