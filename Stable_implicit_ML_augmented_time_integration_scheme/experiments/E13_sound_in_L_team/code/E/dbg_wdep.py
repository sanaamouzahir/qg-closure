"""E13 PART_E (successor) DIAGNOSTIC: why does the definiteness of the exact sound-in-L factor depend on the chord weights
(relaxed: definite to acoustic CFL 11.5, E2.2; option B: indefinite at 11.5, Q4 addendum)?
All weight sets share E(x) (ECO); they differ in W1 = n_{n+1}(x) and Wd = n_d(x). For large X = dt L the preconditioned
chord with the exact factor F = I - gamma_E X is
   F^-5 A = F^-5 E(X) - dt F^-5 W1(X) Z - dt^2 F^-5 Wd(X) Z Jf,   Z = Jf - L (WENO-minus-central part at rest).
Ablations on the same matrices: 'E only' (Z terms dropped), 'E + W1 term', 'E + Wd term', full.
Problem: sound wave at rest with heat (heat binds h_RK3 by 30), N = 64 (dense 192 x 192), frozen initial state.
Writes results/E/dbg_wdep_wave_N64.json."""
import json
import os

import numpy as np

import e2_dense as D
import problems as PB

SE, EH, LA, W = D.SE, D.EH, D.LA, D.W
N = 64
P = PB.build("wave", N); U, dx, k0 = P["U0"], P["dx"], P["kap0"]
rho_, u_, p_ = EH.prim(U)
hj = EH.HeatJac(U, dx, k0)
Lh = D.dense(hj.apply, 3 * N, U.shape)
bg = LA.Background(rho_, u_, p_, dx, lambda T: k0 * T ** 3)
Lac = D.dense(lambda v: np.stack([-LA.D6(v[1], dx), -(EH.GAM - 1) * LA.D6(v[2], dx), -LA.D6(bg.h * v[1], dx)]), 3 * N, U.shape)
L = Lh + Lac
I3 = np.eye(3 * N)
out = {"doc": __doc__, "rows": []}
for wset in ("B", "relaxed", "q0"):
    SE.set_weights(wset)
    Jf = D.jac_frozen(U, dx, k0)
    Z = Jf - L
    for cfl in (0.97, 1.92, 2.88, 5.76, 11.5):
        dt = cfl * dx / P["smax"]
        X = dt * L
        Fi5 = np.linalg.matrix_power(np.linalg.inv(I3 - SE.B.GAMMA_W * X), 5)
        Ae = D.polym(W.ECO, X)
        A1 = -dt * D.polym(W.WNP1, X) @ Z
        Ad = -dt ** 2 * D.polym(W.WD, X) @ Z @ Jf
        row = {"weights": wset, "CFL": cfl, "x_heat": dt * P["lambda_heat_max"],
               "W1_lead": W.WNP1[-1], "Wd_lead": W.WD[-1]}
        for lab, A in (("E_only", Ae), ("E+W1", Ae + A1), ("E+Wd", Ae + Ad), ("full", Ae + A1 + Ad)):
            lam = np.linalg.eigvals(Fi5 @ A)
            row[lab] = [float(lam.real.min()), int((lam.real < 0).sum())]
        out["rows"].append(row)
        print(wset, "CFL %.2f" % cfl, {k: row[k] for k in ("E_only", "E+W1", "E+Wd", "full")}, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "E", "dbg_wdep_wave_N64.json"), "w"), indent=1)
