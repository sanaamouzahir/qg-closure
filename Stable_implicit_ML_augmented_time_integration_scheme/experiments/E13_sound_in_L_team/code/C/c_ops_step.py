"""PART_C operator factories for the 1D step (Step1D needs .L(v) and .factor_solve(r, g, tol) -> (z, {"cg_its": n})).
  euler_sne    L = L_euler (velocity in L), factor by SNE-CG (c3_ops.sne_cg) to tol
  euler_base   L = L_euler, factor by E9's FGMRES + at-rest elimination (EulerLin.factor_solve)
  acmean_sne   hybrid L = L_ac + u_mean D (u_mean = domain-mean velocity; only u - u_mean left in N), SNE-CG factor
  *_tol<x>     the factor solved to a fixed tolerance x instead of the step's tau_cg (loose-factor variant)
Costs: each factor call records its c3_ops cost units in op.cost_log."""
import numpy as np

import c3_ops as O
import euler_lin as EL

GAM = O.GAM


class OpSNE:
    def __init__(self, bg, mode="euler", tol_override=None, solver="sne"):
        self.bg, self.mode, self.tol_override, self.solver = bg, mode, tol_override, solver
        self.el = EL.EulerLin(bg, None)
        self.u_sym = None
        if mode == "acmean":
            ub = float(np.mean(bg.u))
            A0 = np.array([[0 * bg.h, 0 * bg.h + 1, 0 * bg.h], [0 * bg.h, 0 * bg.h, 0 * bg.h + GAM - 1],
                           [0 * bg.h, bg.h, 0 * bg.h]])
            self.el.A = A0 + ub * np.eye(3)[:, :, None]
            self.u_sym = 0.0
            self.u_mean = ub
        self.L = self.el.L
        self.cache = {}
        self.cost_log = []

    def full_matrix(self, g):
        return self.el.full_matrix(g)

    def factor_solve(self, r, g, tol=1e-3):
        t = self.tol_override if self.tol_override is not None else tol
        O.reset()
        if self.solver == "base":
            z, info = self.el.factor_solve(r, g, tol=t)
            its = info["gmres_its"]
        else:
            key = round(g, 15)
            if key not in self.cache:
                self.cache = {key: O.Factor(self.bg, None, g, el=self.el, u_sym=self.u_sym)}
            z, info = O.sne_cg(self.cache[key], r, t)
            its = info["its"]
        self.cost_log.append(O.cost())
        return z, {"cg_its": its, "cg_rel": info.get("true")}


def factory(name):
    parts = name.split("_tol")
    base, tol = parts[0], (float(parts[1]) if len(parts) > 1 else None)
    if base == "euler_sne":
        return lambda bg: OpSNE(bg, "euler", tol, "sne")
    if base == "euler_base":
        return lambda bg: OpSNE(bg, "euler", tol, "base")
    if base == "acmean_sne":
        return lambda bg: OpSNE(bg, "acmean", tol, "sne")
    raise ValueError(name)
