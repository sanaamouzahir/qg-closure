"""Preconditioner variants (dense, frozen state): eig(M^-1 A_chord) for
  heatonly_prod : (I - g Lk_EE)^5, E row only (production MHeat)
  heatonly_cpl  : (I - g Lc)^5, Lc v = (0, 0, Lk(kf, dT(v))) = frozen-kappa heat Jacobian WITH the rho/m -> E coupling
                  (exactly solvable by the energy-row reduction: one extra Lk per factor)
  heatonly_exact: (I - g L_heat_exact)^5 (incl. kappa')
  sil_prod      : (I - g (L_ac + K_sym on E))^5 (the elimination as coded)
  sil_cpl       : (I - g (L_ac + Lc))^5
  sil_exact     : (I - g (L_ac + L_heat_exact))^5"""
import sys, json, numpy as np
import e2_dense as D
import problems as PB
SE, EH, LA, W = D.SE, D.EH, D.LA, D.W
name, N = sys.argv[1], int(sys.argv[2]); Ms = [float(m) for m in sys.argv[3].split(",")]
P = PB.build(name, N); U, dx, k0 = P["U0"], P["dx"], P["kap0"]
Jf = D.jac_frozen(U, dx, k0)
rho_, u_, p_ = EH.prim(U); hj = EH.HeatJac(U, dx, k0); n3 = 3 * N
Lh = D.dense(hj.apply, n3, U.shape)
def lc(v):
    o = np.zeros_like(v); o[2] = LA.Lk(hj.kf, EH.dT_of(U, v), dx); return o
Lc = D.dense(lc, n3, U.shape)
bg = LA.Background(rho_, u_, p_, dx, lambda T: k0 * T ** 3); ac = LA.Acoustic(bg, "sym")
Lac = D.dense(lambda v: np.stack([-LA.D6(v[1], dx), -(EH.GAM - 1) * LA.D6(v[2], dx), -LA.D6(bg.h * v[1], dx)]), n3, U.shape)
Dd = rho_ * EH.CV
Kk = D.dense(lambda w: LA.Lk(hj.kf, w / Dd, dx), N, (N,))
I = np.eye(n3)
out = []
for M in Ms:
    dt = M * P["h_rk3"]; g = SE.B.GAMMA_W * dt
    for arm, wt, L in (("heatonly", "B", Lh), ("sil", "relaxed", Lh + Lac)):
        SE.set_weights(wt)
        X, Z = dt * L, Jf - L
        A = D.polym(W.ECO, X) - dt * D.polym(W.WNP1, X) @ Z - dt ** 2 * D.polym(W.WD, X) @ Z @ Jf
        if arm == "heatonly":
            F = I.copy(); F[2 * N:, 2 * N:] -= g * Kk
            vs = (("prod", F), ("cpl", I - g * Lc), ("exact", I - g * Lh))
        else:
            vs = (("prod", ac.full_matrix(g).toarray()), ("cpl", I - g * (Lac + Lc)), ("exact", I - g * (Lac + Lh)))
        for lab, F in vs:
            lam = np.linalg.eigvals(np.linalg.solve(np.linalg.matrix_power(F, 5), A))
            r = {"problem": name, "N": N, "M": M, "CFL": round(dt * P["smax"] / dx, 3), "x": round(dt * P["lambda_heat_max"], 1),
                 "arm": arm + "_" + lab, "minRe": round(float(lam.real.min()), 4), "nneg": int((lam.real < 0).sum()),
                 "maxabs": round(float(np.abs(lam).max()), 3)}
            out.append(r); print(json.dumps(r), flush=True)
json.dump({"doc": __doc__, "rows": out}, open("../../results/E/precvar_%s_N%d_r%g.json" % (name, N, PB.HEAT_RATIO), "w"), indent=1)
