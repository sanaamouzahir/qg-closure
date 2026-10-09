"""E13 PART_E task E1: verify the 1D f with heat.
 (1) heat term == lac1d.Lk(kf, T) with lac1d's Background kf (same stencil as the elimination's heat operator)
 (2) exact heat Jacobian vs central FD of the heat term (several step sizes), on every problem state + random velocity
 (3) LEE(w) == apply([0, 0, w])_E;  frozen-kappa production L_kappa == LEE without the kappa' part
 (4) conservation: sum_i heat_i = 0 (periodic flux form); RK3 march of the full f conserves mass, momentum, energy
 (5) frozen-weight f at u == full f at u (weights captured at u)
Writes results/E/e1_verify.json."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stepE as SE  # noqa: E402
import problems as PB  # noqa: E402

EH, LA, SF = SE.EH, SE.LA, SE.SF
RES = os.path.join(HERE, "..", "..", "results", "E")
rng = np.random.default_rng(7)
out = {"doc": __doc__, "rows": []}
for name in ("wave", "heater", "spot", "pulse"):
    P = PB.build(name, 128)
    U, dx, k0 = P["U0"].copy(), P["dx"], P["kap0"]
    rho, u, p = EH.prim(U)
    # add a random smooth velocity so that the m / rho coupling terms of dT are exercised
    U2 = EH.cons(rho, u + 0.05 * np.sqrt(EH.GAM * p / rho) * np.sin(2 * np.pi * np.arange(128) / 128 + 0.3), p)
    row = {"problem": name, "kap0": k0}
    bg = LA.Background(rho, u, p, dx, lambda T: k0 * T ** 3)
    row["heat_vs_lac1d_Lk_rel"] = float(np.linalg.norm(EH.heat_term(U, dx, k0) - LA.Lk(bg.kf, bg.T, dx))
                                        / np.linalg.norm(EH.heat_term(U, dx, k0)))
    for lab, UU in (("state", U), ("state+velocity", U2)):
        hj = EH.HeatJac(UU, dx, k0)
        v = rng.standard_normal(UU.shape) * np.abs(UU).max(axis=1, keepdims=True) * 1e-2
        Jv = hj.apply(v)[2]
        errs = {}
        for h in (1e-4, 1e-5, 1e-6, 1e-7):
            fd = (EH.heat_term(UU + h * v, dx, k0) - EH.heat_term(UU - h * v, dx, k0)) / (2 * h)
            errs["%g" % h] = float(np.linalg.norm(fd - Jv) / np.linalg.norm(Jv))
        row["jac_vs_central_FD_rel_" + lab] = errs
        w = v[2]
        row["LEE_vs_apply_rel_" + lab] = float(np.linalg.norm(hj.LEE(w) - hj.apply(np.stack([0 * w, 0 * w, w]))[2])
                                               / np.linalg.norm(hj.LEE(w)))
        kf_only = LA.Lk(hj.kf, w / hj.Dcv, dx)
        row["frozen_kappa_share_of_LEE_" + lab] = float(np.linalg.norm(hj.LEE(w) - kf_only) / np.linalg.norm(hj.LEE(w)))
        row["sum_heat_over_l1_" + lab] = float(abs(EH.heat_term(UU, dx, k0).sum())
                                               / np.abs(EH.heat_term(UU, dx, k0)).sum())
        row["frozenweight_f_vs_full_f_rel_" + lab] = float(
            np.linalg.norm(SE.f_frozen_h(UU, dx, SF.weights_at(UU), k0) - EH.f_full(UU, dx, k0))
            / np.linalg.norm(EH.f_full(UU, dx, k0)))
    # RK3 march conservation (20 steps at h_RK3)
    Um = U.copy()
    s0 = Um.sum(axis=1)
    s1 = np.abs(Um).sum(axis=1)
    for _ in range(20):
        Um = EH.rk3_full(Um, P["h_rk3"], dx, k0)
    row["rk3_20steps_conservation_rel_to_l1"] = [float(abs(a - b) / s) for a, b, s in zip(Um.sum(axis=1), s0, np.maximum(s1, np.abs(Um).sum(axis=1)))]
    row["h_ac"], row["h_heat"], row["h_rk3"], row["lambda_heat_max"] = P["h_ac"], P["h_heat"], P["h_rk3"], P["lambda_heat_max"]
    out["rows"].append(row)
    print(json.dumps(row))
json.dump(out, open(os.path.join(RES, "e1_verify.json"), "w"), indent=1)
