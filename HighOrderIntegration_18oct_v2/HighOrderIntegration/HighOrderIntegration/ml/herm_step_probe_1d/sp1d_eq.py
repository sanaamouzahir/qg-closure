"""sp1d_eq.py -- the reaction-diffusion case of the HERM step probe, Part B (Sanaa, 8 Dec 2026): the bistable equation
WITHOUT its transport term.

    u_t = (kappa0 u^n u_x)_x + r (u - 1)(u - a)(2 - u)          (transport off)
    u_t + (u^2/2)_x = (kappa0 u^n u_x)_x + r (u - 1)(u - a)(2 - u)   (transport on: = equations/burgers.BistableBurgers1D, F4)

equations/burgers.BistableBurgers1D has no switch for its transport term, so this is a thin ADDITIVE subclass (no existing
file changes).  transport=True leaves every method of the parent in force (f is the parent's f, bit for bit; tested);
transport=False gives f = cond(u) + reaction(u) only (the conduction term the scheme's L linearises + the reaction).

Remainder tangent (rhem3 ndot path; unused under the 1-D lock: census counters nJrem = 0, kept exact anyway):
integrators/sanaa/remainder.ndot_mode keys the F4 'stencil' mode on `type(p) is BistableBurgers1D`, which a subclass fails;
NDOT_MODE = 'stencil' + remainder_tangent restore the same mode.  transport=True: the expression of remainder._remainder_tangent's
F4 branch, verbatim (bit-identical, tested); transport=False: the reaction diagonal r R'(u) f only.
Label: transport=False adds 'transport' to PARAMS (the run label differs from F4's); transport=True keeps F4's label."""
import numpy as np

from HighOrderIntegration.equations.burgers import BistableBurgers1D
from HighOrderIntegration.equations import operators as op

FAMILY_KEY = 'F4RD'          # the family key the probe's case table uses for this class (sp1d_cases.make_eq dispatches on it)


class BistableTransportSwitch1D(BistableBurgers1D):
    NDOT_MODE = 'stencil'

    def __init__(self, transport=True, **kw):
        super().__init__(**kw)
        self.transport = bool(transport)
        if not self.transport:
            self.name = 'bistable_rd'
            self.PARAMS = self.PARAMS + (('transport', 'transport'),)

    def f(self, u, t):
        if self.transport:
            return super().f(u, t)
        return self.cond(u) + self.reaction(u)

    def dreaction(self, u):
        return self.r * ((u - self.a) * (2.0 - u) + (u - 1.0) * (2.0 - u) - (u - 1.0) * (u - self.a))

    def remainder_tangent(self, u, f, t):
        if self.transport:      # remainder._remainder_tangent, F4 branch, verbatim
            F = op.face_upwind5(u) * op.face_upwind5(f); r = -(F - op.roll(F, -1)) / self.dx
            r = r + self.r * ((u - self.a) * (2.0 - u) + (u - 1.0) * (2.0 - u) - (u - 1.0) * (u - self.a)) * f
            return r
        return self.r * ((u - self.a) * (2.0 - u) + (u - 1.0) * (2.0 - u) - (u - 1.0) * (u - self.a)) * f
