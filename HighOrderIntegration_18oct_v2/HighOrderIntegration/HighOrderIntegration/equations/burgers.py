"""equations/burgers.py — families F3 and F4: convection in the remainder, nonlinear diffusion in L.

F3  Burgers–conduction   u_t + (u^2/2)_x = ( nu(u) u_x )_x,            nu(u) = kappa0 u^n,  u > 0
      case 'smooth'  : u0 = m + a sin x                       (18 Oct benchmark m=1.5, a=0.5, kappa0=0.2)
      case 'steep'   : u0 = m + a tanh(s sin x)               (18 Oct benchmark m=1.1, a=0.9, s=3, kappa0=0.2)
      case 'sindecay': u0 = m + a sin x with m >= 1 + a — the Taylor–Green analogue: steepening at the trough then viscous
                       decay; for n = 0 the Cole–Hopf solution of the Galilean-shifted problem is an exact reference.
F4  bistable Burgers     u_t + (u^2/2)_x = ( nu(u) u_x )_x + r (u - 1)(u - a)(2 - u),   1 < a < 2
      u0 = a + eps (sin x + 1/2 sin 2x): the uniform state u = a is linearly unstable with rate r (a - 1)(2 - a) in the
      REMAINDER (not in L), the perturbation grows, saturates into fronts between the stable states 1 and 2 that are
      convected and smoothed — the Kelvin–Helmholtz analogue (growth, saturation, transport, diffusion).
Convection scheme ('upw5' | 'cen4') and diffusion stencil are parameters. L = diffusion Jacobian only."""
import numpy as np
from .conduction import Diffusive1D
from . import operators as op

class BurgersConduction1D(Diffusive1D):
    family = 'F3'; name = 'burgers'
    PARAMS = (('case', 'case'), ('mean', 'm'), ('amp', 'a'), ('steep', 's'))
    def __init__(self, M=128, kappa0=0.2, T=1.0, case='smooth', mean=None, amp=None, steep=3.0, n_exp=3.0, conv='upw5', **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.case = case; self.conv = conv
        self.mean = mean if mean is not None else {'smooth': 1.5, 'steep': 1.1, 'sindecay': 2.0}[case]
        self.amp = amp if amp is not None else {'smooth': 0.5, 'steep': 0.9, 'sindecay': 1.0}[case]; self.steep = steep
        if case != 'steep': self.PARAMS = (('case', 'case'), ('mean', 'm'), ('amp', 'a'))
    def u0(self):
        if self.case in ('smooth', 'sindecay'): return self.mean + self.amp * np.sin(self.x)
        return self.mean + self.amp * np.tanh(self.steep * np.sin(self.x))
    def flux_div(self, u): return op.burgers_flux_div(u, self.dx, self.conv, uscale=self.mean + self.amp)
    def f(self, u, t): return -self.flux_div(u) + self.cond(u)
    @property
    def params(self):
        d = super().params; d['conv'] = self.conv; return d
    # ---- exact reference for the constant-viscosity sin-decay case (Cole–Hopf, Galilean shift by the mean) ----
    def cole_hopf(self, t, nterms=200):
        """u(x,t) for n_exp = 0 (nu = kappa0): v = u - m solves Burgers with v0 = a sin(x); exact in the moving frame."""
        assert self.n_exp == 0 and self.case == 'sindecay'
        nu, a, m = self.k0, self.amp, self.mean; xi = self.x - m * t
        from scipy.special import ive                      # exponentially scaled Bessel functions: ratios only, no overflow
        k = np.arange(1, nterms + 1)[:, None]; I0, Ik = ive(0, a / (2 * nu)), ive(k, a / (2 * nu))
        E = np.exp(-nu * k ** 2 * t)
        num = 4 * nu * np.sum(k * Ik * E * np.sin(k * xi), axis=0); den = I0 + 2 * np.sum(Ik * E * np.cos(k * xi), axis=0)
        return m + num / den
    def ref_at(self, t):
        if self.n_exp == 0 and self.case == 'sindecay': return self.cole_hopf(t)
        return super().ref_at(t)

class BistableBurgers1D(BurgersConduction1D):
    family = 'F4'; name = 'bistable'
    PARAMS = (('r', 'r'), ('a', 'a'), ('eps', 'eps'))
    # ic (26 Oct, high-q-throughout campaign): 'perturbation' (default; label, u0 and every existing run unchanged) or 'fronts': the
    # two-front start u0 = 1 + 1/2 [tanh((x - pi/2)/fw) - tanh((x - 3 pi/2)/fw)] (u = 2 on (pi/2, 3 pi/2), 1 outside): the fronts the
    # perturbation start only reaches at t ~ 3-4 exist from t = 0 and are kept alive by the reaction (travelling fronts). Only the
    # 'fronts' start adds ic / fw to the label (PARAMS), so no existing label, record or reference key changes.
    ICS = ('perturbation', 'fronts')
    def __init__(self, M=128, kappa0=0.05, T=5.0, r=4.0, a=1.4, eps=0.05, n_exp=1.0, conv='upw5', ic='perturbation', fw=0.25, **kw):   # T = 5 (Sanaa 19 Oct): saturated plateaus + fronts (t ~ 3-4); was 2
        super().__init__(M=M, kappa0=kappa0, T=T, case='smooth', mean=a, amp=eps, n_exp=n_exp, conv=conv, **kw)
        if ic not in self.ICS: raise ValueError(f'BistableBurgers1D ic={ic!r}: one of {self.ICS}')
        if not float(fw) > 0: raise ValueError(f'BistableBurgers1D fw={fw!r}: a positive front width')
        self.r, self.a, self.eps, self.ic, self.fw = r, a, eps, ic, float(fw)
        self.PARAMS = BistableBurgers1D.PARAMS + ((('ic', 'ic'), ('fw', 'fw')) if ic != 'perturbation' else ())
    def u0(self):
        if self.ic == 'fronts':
            return 1.0 + 0.5 * (np.tanh((self.x - 0.5 * np.pi) / self.fw) - np.tanh((self.x - 1.5 * np.pi) / self.fw))
        return self.a + self.eps * (np.sin(self.x) + 0.5 * np.sin(2 * self.x))
    def reaction(self, u): return self.r * (u - 1.0) * (u - self.a) * (2.0 - u)
    def f(self, u, t): return -self.flux_div(u) + self.cond(u) + self.reaction(u)
    def growth_rate(self): return self.r * (self.a - 1.0) * (2.0 - self.a)
