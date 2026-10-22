"""ml3d/fields3d.py -- the two per-cell coefficient fields the nets and the records need, from the 3-D state:
  kappa(u)  the DIFFUSIVITY of the heat operator L at u: kappa(T) / (rho c_v)  (the energy row of L is K(w / D), D = rho c_v,
            e6_core.EnergyRow; the 3-D analogue of the 1-D Equation.diffusivity, which enters x = h kappa sum_d 4/dx_d^2)
  speed(u)  |velocity| + c, c = sqrt(gamma p / rho)  (the 3-D convection speed; 1-D used |a(x, t)|)
and the grid spacings dx and the run's norm weights w.  The object implements the `fields` side of the scheme <-> ML
contract (scratchpad CONTRACT_3D_v1.md): .kappa(u), .speed(u), .dx, .w.

Two constructors:
  Fields.from_context(cx, w)       the E31 case context (production): cx.ops.sc is e6_core.ScalarAny (gamma .g, gas
                                   constant .R, c_v .cv, kappa(T) .kappa, temperature .temperature_pure, dx .dx, the
                                   temperature clamp .clamp) -- every constant read from the case, nothing re-derived
  Fields.from_constants(gamma, R, kappa_fn, dx, w=None, clamp=1e-30)   numpy fallback (laptop tests; kappa_fn(T) e.g.
                                   lambda T: kappa0 * T**3)
The temperature is the cell-centre T = (gamma - 1)(E - ke) / (rho R) (e6_core temperature), clamped as e6_core clamps the
face temperature (T <= 0 -> clamp) before kappa(T).  Neither field is ever used by the numerics of the step; the scheme
charges them under the ledger keys 'kappa' / 'speed'."""
import numpy as np

from .features3d import xp_of


class Fields:
    def __init__(self, gamma, R, kappa_fn, dx, w=None, clamp=1e-30, source='constants'):
        self.g, self.R = float(gamma), float(R)
        self.cv = self.R / (self.g - 1.0)
        self.kappa_fn = kappa_fn
        self.dx = tuple(float(d) for d in dx)
        assert len(self.dx) == 3, self.dx
        self.w = w
        self.clamp = float(clamp)
        self.source = source

    @classmethod
    def from_context(cls, cx, w=None):
        sc = cx.ops.sc
        if sc is None:
            raise RuntimeError('fields3d: the case context has no scalar heat term (cx.ops.sc is None: %s)'
                               % getattr(cx.ops, 'scalar_error', '?'))
        f = cls(sc.g, sc.R, sc.kappa, sc.dx, w=w, clamp=getattr(sc, 'clamp', 1e-30),
                source='e6_core.ScalarAny (%s)' % getattr(sc, 'kappa_src', '?'))
        assert abs(f.cv - float(sc.cv)) <= 1e-14 * abs(float(sc.cv)), (f.cv, sc.cv)
        return f

    @classmethod
    def from_constants(cls, gamma, R, kappa_fn, dx, w=None, clamp=1e-30):
        return cls(gamma, R, kappa_fn, dx, w=w, clamp=clamp)

    def temperature(self, u):
        xp = xp_of(u)
        rho = u[0]
        ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho
        T = (self.g - 1.0) * (u[4] - ke) / (rho * self.R)
        return xp.where(T <= 0.0, self.clamp, T)

    def kappa(self, u):
        """kappa(T) / (rho c_v), shape (N, N, N)"""
        return self.kappa_fn(self.temperature(u)) / (u[0] * self.cv)

    def speed(self, u):
        """|velocity| + sqrt(gamma p / rho), shape (N, N, N)"""
        xp = xp_of(u)
        rho = u[0]
        v2 = (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / (rho * rho)
        p = (self.g - 1.0) * (u[4] - 0.5 * rho * v2)
        return xp.sqrt(v2) + xp.sqrt(xp.maximum(self.g * p / rho, 0.0))

    def describe(self):
        w = None
        if self.w is not None and int(np.size(self.w)) <= 5:
            w = [float(x) for x in np.ravel(np.asarray(self.w))]
        return dict(gamma=self.g, R=self.R, cv=self.cv, dx=list(self.dx), clamp=self.clamp, source=self.source, w=w,
                    w_shape=None if self.w is None else list(np.shape(self.w)))


def synthetic_state(N, seed=0, rho0=1.0, T0=1.0, amp=0.05, gamma=5.0 / 3.0, R=1.0):
    """a smooth periodic admissible state (5, N, N, N) for tests (numpy)"""
    rng = np.random.default_rng(seed)
    x = np.arange(N) * 2 * np.pi / N
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    ph = rng.uniform(0, 2 * np.pi, 6)
    rho = rho0 * (1 + amp * np.sin(X + ph[0]) * np.cos(Y + ph[1]))
    vel = [amp * np.sin(Y + ph[2]), amp * np.sin(Z + ph[3]), amp * np.cos(X + ph[4])]
    T = T0 * (1 + amp * np.cos(Z + ph[5]))
    p = rho * R * T
    E = p / (gamma - 1.0) + 0.5 * rho * sum(v * v for v in vel)
    return np.stack([rho, rho * vel[0], rho * vel[1], rho * vel[2], E])
