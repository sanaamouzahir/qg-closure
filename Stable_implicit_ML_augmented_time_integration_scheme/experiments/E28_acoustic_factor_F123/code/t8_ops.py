"""E28 T8: variants of the T7 candidate-(a) acoustic operator (one named change each), on real 1D states.

Parent: t7_ops.LacA = -D6(Ahat x) + (1/(60 dx)) delta6(|Ahat| x), Ahat heat-consistent (T6), |Ahat| its own Roe matrix.
Variants (keyword -> change):
  diss_c = "c"      : T8 item 1.  The dissipation matrix keeps Ahat's (heat-consistent) eigenvectors but its acoustic
                      eigenvalues use the ADIABATIC sound speed c = sqrt(gamma p / rho) instead of the heat-consistent
                      c_e:  |Ahat|_c = R diag(|u + (lam - u) c / c_e|) R^-1  (lam = u, u +- c_e the eigenvalues of
                      Ahat; u = 0 for kind F1).  The central part is unchanged.  At rest: |Ahat0|_c = (c / c_e^2) Ahat0^2
                      (same structure as (a), so the F1 scalar elimination survives with a rescaled R).
                      [The other reading of item 1, J's own Euler |A| in the dissipation with heat-consistent central part,
                      is T7 candidate (b): catastrophic with heat; not rerun.]
  boost = "absu"    : T8 item 3, variant A.  The F2 Galilean boost (and the dissipation's velocity) uses |u| instead of u.
  boost = "off_sc"  : T8 item 3, variant B.  The boost is switched off (u -> 0, i.e. the F1 at-rest Ahat) in every cell
                      whose 7-point stencil neighbourhood (+-3 cells) contains a sign change of u; elsewhere unchanged.
float64; no clipping."""
import os
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t6_f2_elim as T6  # noqa: E402
import t7_ops as O  # noqa: E402

EH = T6.EH


def sign_change_mask(u, r=3):
    s = np.sign(u)
    m = np.zeros(u.size, bool)
    for k in range(-r, r + 1):
        for j in range(-r, r + 1):
            m |= (np.roll(s, k) * np.roll(s, j)) < 0
    return m


class LacA8(O.LacA):
    def __init__(self, U, dt, dx, kind, ws, kap0=0.0, w=None, diss_c="ce", boost="u"):
        self.U, self.dt, self.dx, self.kind, self.ws = U, float(dt), float(dx), kind, ws
        self.N = U.shape[1]
        self.diss_c, self.boost = diss_c, boost
        rho, u, p = EH.prim(U)
        if w is None:
            w = T6.w_heat(U, dx, dt, kap0)
        self.w = np.asarray(w, float) * np.ones(self.N)
        ub = u.copy()
        if kind == "F2" and boost == "absu":
            ub = np.abs(u)
        elif kind == "F2" and boost == "off_sc":
            ub = np.where(sign_change_mask(u), 0.0, u)
        self.u_boost = ub
        self.A = T6.ahat_cells(rho, ub, p, self.w, kind)
        lam, R = np.linalg.eig(self.A)
        lam = np.real(lam)
        self.eig_imag = 0.0
        if diss_c == "c":
            uu = ub if kind == "F2" else np.zeros(self.N)
            ce = np.max(np.abs(lam - uu[:, None]), axis=1)
            c = np.sqrt(EH.GAM * p / rho)
            lam = uu[:, None] + (lam - uu[:, None]) * (c / ce)[:, None]
        self.absA = np.real(np.einsum("nab,nb,nbc->nac", R, np.abs(lam), np.linalg.inv(R)))
        self._Dm = None
        self._Qm = None


def B_fn(kind, w0=False, **kw):
    def fn(step):
        return LacA8(step.un, step.dt, step.dx, kind, step.ws, kap0=step.kap0, w=0.0 if w0 else None, **kw).sparse()
    return fn
