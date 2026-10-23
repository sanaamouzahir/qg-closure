"""equations/reaction_transport.py -- five NEVER-SEEN 1-D families for the NN2 generalisation test (Sanaa, 23 Oct 2026):
every one has its fast dynamics OUTSIDE L (a strong reaction or a strong nonlinear transport in the remainder f - L u) and a
LOCAL J - L (a diagonal or a 6/7-point upwind stencil), and none is a re-parameterisation of a training family (F1/F2 pure
conduction + source, F3 Burgers u^2/2 with u > 0, F4 Burgers + the bistable cubic r (u - 1)(u - a)(2 - u), F6 a PRESCRIBED
velocity a(x, t); F5 held out).

  F7  Fisher-KPP        u_t = (kappa0 u^n u_x)_x + r u (1 - u)                       logistic reaction, u = 0 UNSTABLE (rate r)
  F8  Buckley-Leverett  u_t + f(u)_x = (kappa0 u^n u_x)_x,  f = u^2 / (u^2 + a (1 - u)^2)    S-shaped (non-convex) rational flux
  F9  Zeldovich         u_t = (kappa0 u^n u_x)_x + r u^2 (1 - u)                     ignition reaction, u = 0 NEUTRAL (R'(0) = 0)
  F10 traffic (LWR)     u_t + (v(x) u (1 - u))_x = (kappa0 u^n u_x)_x,  v = V (1 + eps sin x)
                        concave flux, speed v (1 - 2u) changes SIGN with the state, x-dependent road speed
  F11 cubic flux        u_t + (u^3 / 3)_x = (kappa0 u^n u_x)_x                       non-convex flux (f'' = 2u), u crosses 0

Discretisation = the family conventions (equations/operators.py, Diffusive1D): periodic cell-centred grid on [0, 2 pi),
conservative diffusion (diff2 / diff4, arith / harm faces) whose EXACT Jacobian is L (Lvar 'exact'; 'frozen' / 'lagged' as
Diffusive1D); the reaction is pointwise, the transport is the conservative flux difference of f(q_{i+1/2}) with q the 5th-order
upwind reconstruction (upw5): left-biased where the characteristic speed f'(u) >= 0 everywhere (F8 on [0, 1], F11), and by the
sign of the face speed v (1 - 2 u_bar) for F10 (u_bar = the two-cell mean; real part only, so complex-step safe; the tangent
freezes that sign exactly as F6 / F5 freeze sign(a)). Nothing here takes abs / max of the state.

Remainder (ndot): J - L = the tangent of the remainder only (L = the exact conduction Jacobian at the iterate), so it is local:
NDOT_MODE = 'stencil' and remainder_tangent(u, f, t) gives (J - L) f exactly (integrators/sanaa/remainder.py dispatches to it;
tests/test_reaction_transport.py checks it against the complex-step jvp(u, f) - L f to round-off).
Velocity: none of these declares a_face (the speed is state-dependent, the F3 / F4 convention): the pass net's velocity channel
is zero on all five, as on F3 / F4 (and F5).
Reference: the shared Radau machinery (benchmark/refcache.py, exact banded sparse Jacobian through jac_bw)."""
import numpy as np
from .conduction import Diffusive1D
from . import operators as op

TWO_PI = 2 * np.pi

def _bump(x, c, w): return np.exp(-((x - c) / w) ** 2)


class _LocalRemainder(Diffusive1D):
    """shared: NDOT_MODE 'stencil' + the label params + an admissible box [lo, hi] (the physical invariant region with a margin
    for the discretisation's overshoot; used only to guard predictors / initial guesses, Equation.admissible)"""
    NDOT_MODE = 'stencil'
    BOX = (-0.05, 1.05)
    TITLE = ''; SHOW = ()                  # benchmark/figures.py EQ / SHOW entries (registered by benchmark/generalisation.py)
    def admissible(self, u):
        ur = np.real(u); lo, hi = self.BOX
        return bool(np.all(np.isfinite(u)) and np.all(ur > lo) and np.all(ur < hi))
    def remainder(self, u, t): raise NotImplementedError
    def f(self, u, t): return self.remainder(u, t) + self.cond(u)
    def remainder_tangent(self, u, v, t): raise NotImplementedError


# ------------------------------------------------------------------------------------------------------------------ reactions
class _Reaction(_LocalRemainder):
    """u_t = (kappa0 u^n u_x)_x + R(u): the reaction is pointwise, (J - L) v = R'(u) v (diagonal)"""
    def R(self, u): raise NotImplementedError
    def dR(self, u): raise NotImplementedError
    def remainder(self, u, t): return self.R(u)
    def remainder_tangent(self, u, v, t): return self.dR(u) * v
    def growth_bounds(self):
        """(min R', max R') over [0, 1]: the reaction's linearised rates (the q estimate of benchmark/generalisation.py)"""
        s = np.linspace(0.0, 1.0, 2001); d = self.dR(s); return float(d.min()), float(d.max())


class FisherKPP1D(_Reaction):
    """F7: u_t = (kappa0 u^n u_x)_x + r u (1 - u). u0 = b (1 + 1/2 cos 3x) + A exp(-((x - pi)/w)^2): a small positive
    background that takes off logistically everywhere (t ~ ln(1/b)/r) plus a bump that launches two fronts (speed 2 sqrt(kappa r));
    after take-off the field relaxes to u = 1 at rate r (R'(1) = -r): the stiff reaction mode outside L."""
    family = 'F7'; name = 'fisherkpp'
    PARAMS = (('r', 'r'), ('A', 'A'), ('b', 'b'), ('width', 'w'))
    TITLE = r'u_t=(\kappa_0u^{n}u_x)_x+r\,u(1-u)'; SHOW = (('r', 'r'), ('A', 'A'), ('b', 'b'), ('w', 'w'))
    def __init__(self, M=256, r=16.0, A=0.9, b=0.01, width=0.3, T=0.5, kappa0=0.05, n_exp=0.0, **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.r, self.A, self.b, self.width = r, A, b, width
    def u0(self): return self.b * (1.0 + 0.5 * np.cos(3 * self.x)) + self.A * _bump(self.x, np.pi, self.width)
    def R(self, u): return self.r * u * (1.0 - u)
    def dR(self, u): return self.r * (1.0 - 2.0 * u)


class Zeldovich1D(_Reaction):
    """F9: u_t = (kappa0 u^n u_x)_x + r u^2 (1 - u) (Zeldovich-Frank-Kamenetskii ignition kinetics). u0 = A exp(-((x - pi)/w)^2),
    no background: the cold state u = 0 is NEUTRAL (R'(0) = 0, unlike Fisher's unstable one), the burnt core relaxes to u = 1 at
    rate r (R'(1) = -r) and two pushed flame fronts propagate into the cold gas. R' in [-r, r/3] on [0, 1]."""
    family = 'F9'; name = 'zeldovich'
    PARAMS = (('r', 'r'), ('A', 'A'), ('width', 'w'))
    TITLE = r'u_t=(\kappa_0u^{n}u_x)_x+r\,u^2(1-u)'; SHOW = (('r', 'r'), ('A', 'A'), ('w', 'w'))
    def __init__(self, M=256, r=20.0, A=0.95, width=0.5, T=0.5, kappa0=0.05, n_exp=0.0, **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.r, self.A, self.width = r, A, width
    def u0(self): return self.A * _bump(self.x, np.pi, self.width)
    def R(self, u): return self.r * u * u * (1.0 - u)
    def dR(self, u): return self.r * (2.0 * u - 3.0 * u * u)


# ------------------------------------------------------------------------------------------------------------------ transport
class _Transport(_LocalRemainder):
    """u_t + (g(x_{i+1/2}) phi(q_{i+1/2}))_x = conduction, q = upw5 reconstruction (direction: None = left-biased, else the
    per-face sign). (J - L) v = -(F'_{i+1/2} - F'_{i-1/2})/dx, F' = g phi'(q) upw5(v) with the SAME (frozen) direction."""
    conv = 'upw5'
    def phi(self, q): raise NotImplementedError
    def dphi(self, q): raise NotImplementedError
    def g_face(self): return 1.0
    def direction(self, u): return None
    def flux_div(self, u):
        q = op.face_upwind5(u, self.direction(u)); F = self.g_face() * self.phi(q)
        return (F - op.roll(F, -1)) / self.dx
    def remainder(self, u, t): return -self.flux_div(u)
    def remainder_tangent(self, u, v, t):
        d = self.direction(u); q = op.face_upwind5(u, d); F = self.g_face() * self.dphi(q) * op.face_upwind5(v, d)
        return -(F - op.roll(F, -1)) / self.dx
    def speed_max(self):
        """max |f'(u)| over the state range [BOX inner] (the CFL of the q estimate)"""
        s = np.linspace(*self.SPEED_RANGE, 2001); return float(np.max(np.abs(np.max(np.abs(np.atleast_1d(self.g_face()))) * self.dphi(s))))
    @property
    def params(self):
        d = super().params; d['conv'] = self.conv; return d


class BuckleyLeverett1D(_Transport):
    """F8: u_t + f(u)_x = (kappa0 u^n u_x)_x, f(u) = u^2 / (u^2 + a (1 - u)^2) (water saturation, mobility ratio 1/a). f' >= 0 on
    [0, 1] (left-biased upw5), f'' changes sign: shock + rarefaction composite. u0 = s_lo + (s_hi - s_lo) * plateau (smooth tanh
    edges at x = 2 and x = 4.3, steepness k)."""
    family = 'F8'; name = 'buckleyleverett'
    PARAMS = (('a', 'a'), ('s_lo', 'slo'), ('s_hi', 'shi'), ('k', 'k'))
    TITLE = r'u_t+f(u)_x=(\kappa_0u^{n}u_x)_x,\ f=\frac{u^2}{u^2+a(1-u)^2}'; SHOW = (('a', 'a'),)
    SPEED_RANGE = (0.0, 1.0)
    def __init__(self, M=256, a=1.0, s_lo=0.15, s_hi=0.85, k=6.0, T=0.25, kappa0=0.05, n_exp=0.0, **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.a, self.s_lo, self.s_hi, self.k = a, s_lo, s_hi, k
    def u0(self):
        pl = 0.5 * (np.tanh(self.k * (self.x - 2.0)) - np.tanh(self.k * (self.x - 4.3)))
        return self.s_lo + (self.s_hi - self.s_lo) * pl
    def phi(self, q): return q * q / (q * q + self.a * (1.0 - q) ** 2)
    def dphi(self, q): return 2.0 * self.a * q * (1.0 - q) / (q * q + self.a * (1.0 - q) ** 2) ** 2


class TrafficLWR1D(_Transport):
    """F10: u_t + (v(x) u (1 - u))_x = (kappa0 u^n u_x)_x, v(x) = V (1 + eps sin x) at the faces (a road whose speed limit varies
    along the ring). Concave flux; the characteristic speed v (1 - 2u) is POSITIVE below u = 1/2 and NEGATIVE above, so the upwind
    direction depends on the state (face sign of 1 - 2 u_bar, u_bar = (u_i + u_{i+1})/2). u0 = m + d cos x + 0.15 sin 3x: a dense
    queue and a free stretch -> backward-moving jams and forward fans."""
    family = 'F10'; name = 'traffic'
    PARAMS = (('V', 'V'), ('eps', 'eps'), ('mean', 'm'), ('amp', 'd'))
    TITLE = r'u_t+(v(x)\,u(1-u))_x=(\kappa_0u^{n}u_x)_x,\ v=V(1+\varepsilon\sin x)'; SHOW = (('V', 'V'), ('eps', r'\varepsilon'), ('m', 'm'), ('d', 'd'))
    SPEED_RANGE = (0.05, 0.95)
    def __init__(self, M=256, V=1.25, eps=0.5, mean=0.5, amp=0.3, T=0.25, kappa0=0.04, n_exp=0.0, **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.V, self.eps, self.mean, self.amp = V, eps, mean, amp
        self.xf = self.x + 0.5 * self.dx; self.vf = V * (1.0 + eps * np.sin(self.xf))
    def u0(self): return self.mean + self.amp * np.cos(self.x) + 0.15 * np.sin(3 * self.x)
    def g_face(self): return self.vf
    def direction(self, u):
        ub = 0.5 * (np.real(u) + np.real(op.roll(u, 1))); return np.sign(1.0 - 2.0 * ub)
    def phi(self, q): return q * (1.0 - q)
    def dphi(self, q): return 1.0 - 2.0 * q


class CubicFlux1D(_Transport):
    """F11: u_t + (u^3 / 3)_x = (kappa0 u^n u_x)_x. Speed u^2 >= 0 (left-biased upw5 is the upwind side everywhere), f'' = 2u
    changes sign where u crosses 0: the profile u0 = m + a sin x (m < a: the field is negative on part of the ring) steepens into
    a shock on the u > 0 side and a non-convex composite wave through u = 0 (Burgers F3 needs u > 0 and has a convex flux)."""
    family = 'F11'; name = 'cubicflux'
    PARAMS = (('mean', 'm'), ('amp', 'a'))
    TITLE = r'u_t+(\frac{1}{3}u^3)_x=(\kappa_0u^{n}u_x)_x'; SHOW = (('m', 'm'), ('a', 'a'))
    BOX = (-2.0, 2.0)
    def __init__(self, M=256, mean=0.2, amp=1.0, T=0.35, kappa0=0.04, n_exp=0.0, **kw):
        super().__init__(M=M, kappa0=kappa0, n_exp=n_exp, T=T, **kw); self.mean, self.amp = mean, amp
        self.SPEED_RANGE = (mean - amp, mean + amp)
    def u0(self): return self.mean + self.amp * np.sin(self.x)
    def phi(self, q): return q * q * q / 3.0
    def dphi(self, q): return q * q


NEW_FAMILIES = {'F7': FisherKPP1D, 'F8': BuckleyLeverett1D, 'F9': Zeldovich1D, 'F10': TrafficLWR1D, 'F11': CubicFlux1D}
