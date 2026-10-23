"""integrators/sanaa/remainder.py — ML-3 (round 2, supervisor default R19, 20 Oct): the remainder's tangent (J - L) f of
Ndot = (J - L) f + f_t (rhem3.py G), EXACT and analytic. With L = J_cond(u) formed at the iterate (L_at='iterate', exact L),
J - L is the tangent of the remainder of f only:
  F1/F2  0 identically (the source does not depend on u)                        mode 'zero'
  F3     -(F_i - F_{i-1})/dx, F = c D5(f), c = D5(u)  (Burgers flux u^2/2, upw5 left-biased at every face)   'stencil'
  F4     F3 + r R'(u) f   (bistable reaction R = (u - 1)(u - a)(2 - u))                                      'stencil'
  F6     -(F_i - F_{i-1})/dx, F = a D5_sign(a)(f), a = A sin(x_f) e^{-nu t}  (prescribed velocity, upw5 by sign)  'stencil'
  F7-F11 (equations/reaction_transport.py) declare NDOT_MODE = 'stencil' and their own remainder_tangent (a reaction diagonal or
         an upw5 flux stencil; checked there against jvp - L f)                                              'stencil'
  else   (F5: global coupling; conv != 'upw5', e.g. T4 cen4; inexact L; L not at the iterate)              'exact'
These are the same discrete operators as equations/operators.py (the remainder of f differentiated by hand), so they equal
the complex-step jvp(u, f) - L f to round-off (tests/test_ndot.py). No net, no data, no training."""
import numpy as np
from ...equations import operators as op

def ndot_mode(p, L_at='iterate'):
    """'zero' | 'stencil' | 'exact' (module docstring)"""
    from ...equations import FAMILIES
    if L_at != 'iterate' or getattr(p, 'Lvar', 'exact') != 'exact': return 'exact'
    fam = next((k for k, cls in FAMILIES.items() if type(p) is cls), None)
    if fam in ('F1', 'F2'): return 'zero'
    if fam in ('F3', 'F4', 'F6') and getattr(p, 'conv', None) == 'upw5': return 'stencil'
    if getattr(type(p), 'NDOT_MODE', None) == 'stencil' and callable(getattr(p, 'remainder_tangent', None)): return 'stencil'
    return 'exact'

def remainder_tangent(p, u, f, t):
    """(J - L) f of the 'stencil' families, exact (module docstring). Cost lane: charged atomic 'jrem' on the active
    ledger (no-op without one), only when it evaluates (not when it raises)."""
    from ...benchmark import ledger as _ledger
    with _ledger.suppress(): r = _remainder_tangent(p, u, f, t)
    _ledger.charge('jrem'); return r

def _remainder_tangent(p, u, f, t):
    if getattr(type(p), 'NDOT_MODE', None) == 'stencil' and callable(getattr(p, 'remainder_tangent', None)):
        return p.remainder_tangent(u, f, t)              # a family that declares its own exact local remainder (equations/reaction_transport.py)
    from ...equations.burgers import BurgersConduction1D, BistableBurgers1D
    from ...equations.advection import Advection1D
    if isinstance(p, Advection1D):
        a = p.a_face(t); F = a * op.face_upwind5(f, np.sign(np.real(a)))
        return -(F - op.roll(F, -1)) / p.dx
    if isinstance(p, BurgersConduction1D):
        F = op.face_upwind5(u) * op.face_upwind5(f); r = -(F - op.roll(F, -1)) / p.dx
        if isinstance(p, BistableBurgers1D): r = r + p.r * ((u - p.a) * (2.0 - u) + (u - 1.0) * (2.0 - u) - (u - 1.0) * (u - p.a)) * f
        return r
    raise ValueError(f'remainder_tangent: no stencil form for {type(p).__name__} (ndot_mode gives {ndot_mode(p)!r})')
