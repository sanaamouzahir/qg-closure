"""E13 PART_E Q4 dense test of the coupled-elimination factors (frozen initial state, N cells, option-B weights for the
chord; heat ratio 30 except the heater).  For each M = dt/h_RK3:
  chord A of the sound-in-L step (L = L_ac + exact L_heat) as e2_precvar (f'' dropped, frozen-weight Jacobian);
  preconditioners (five factors, M^-1 = F^-5):
    'spec'  : lac1d elimination as specified ('sym' frozen-kappa heat; no coupling, no kappa')
    'exact' : (I - g(L_ac + L_heat exact)) = arm Sx; = the coupled scalar Schur solved exactly (arms Sxn/Sxj when converged)
    'herm'  : coupled elimination with the scalar solve replaced by the Hermitian part H = (Sx + Sx^T)/2 (arm Sxh)
  scalar diagnostics: min eig(H) (is CG on H defined?), min Re eig(Sx), and eig of S_sym^-1 Sx and D^-1 Sx (Jacobi), the
  operators the nested and flat Krylov solves see: min Re, max |.|, count Re < 0.
Writes results/E/qdense_<problem>_N<N>.json."""
import json
import sys

import numpy as np

import e2_dense as D
import factorN as FN
import problems as PB

SE, EH, LA, W = D.SE, D.EH, D.LA, D.W
name, N = sys.argv[1], int(sys.argv[2]); Ms = [float(m) for m in sys.argv[3].split(",")]
P = PB.build(name, N); U, dx, k0 = P["U0"], P["dx"], P["kap0"]
SE.set_weights("B")
Jf = D.jac_frozen(U, dx, k0)
rho_, u_, p_ = EH.prim(U); hj = EH.HeatJac(U, dx, k0); n3 = 3 * N
Lh = D.dense(hj.apply, n3, U.shape)
bg = LA.Background(rho_, u_, p_, dx, lambda T: k0 * T ** 3); ac = LA.Acoustic(bg, "sym")
Lac = D.dense(lambda v: np.stack([-LA.D6(v[1], dx), -(EH.GAM - 1) * LA.D6(v[2], dx), -LA.D6(bg.h * v[1], dx)]), n3, U.shape)
L = Lh + Lac
I3, I1 = np.eye(n3), np.eye(N)


def stats(lam):
    return {"minRe": float(lam.real.min()), "nneg": int((lam.real < 0).sum()), "maxabs": float(np.abs(lam).max())}


out = {"doc": __doc__, "problem": name, "N": N, "rows": []}
for M in Ms:
    dt = M * P["h_rk3"]; g = SE.B.GAMMA_W * dt
    X, Z = dt * L, Jf - L
    A = D.polym(W.ECO, X) - dt * D.polym(W.WNP1, X) @ Z - dt ** 2 * D.polym(W.WD, X) @ Z @ Jf
    s = FN.StepEn(U, U, EH.f_full(U, dx, k0), EH.f_full(U, dx, k0), dt, dx, k0, dict(SE.SIL, M="elim_sxh", weights="B"))
    cp = s.cp
    Sx = np.array([cp.Sx(I1[j], g) for j in range(N)]).T
    Hm = 0.5 * (Sx + Sx.T)
    Ss = ac.Smat(g).toarray()
    dg = np.diag(Sx)
    Hinv = np.linalg.inv(Hm)
    Fh_inv = np.zeros((n3, n3))
    for j in range(n3):
        e = I3[j].reshape(3, N)
        Fh_inv[:, j] = cp.back(e, Hinv @ cp.rhs(e, g), g).ravel()
    row = {"M": M, "CFL": dt * P["smax"] / dx, "x_heat": dt * P["lambda_heat_max"],
           "H_min_eig": float(np.linalg.eigvalsh(Hm).min()), "Sx": stats(np.linalg.eigvals(Sx)),
           "Ssym_inv_Sx": stats(np.linalg.eigvals(np.linalg.solve(Ss, Sx))), "Jacobi_inv_Sx": stats(np.linalg.eigvals(Sx / dg[:, None])),
           "Hinv_Sx": stats(np.linalg.eigvals(Hinv @ Sx))}
    for lab, Minv in (("spec", np.linalg.matrix_power(np.linalg.inv(ac.full_matrix(g).toarray()), 5)),
                      ("exact", np.linalg.matrix_power(np.linalg.inv(I3 - g * L), 5)),
                      ("herm", np.linalg.matrix_power(Fh_inv, 5))):
        row["MinvA_" + lab] = stats(np.linalg.eigvals(Minv @ A))
    out["rows"].append(row)
    print(json.dumps(row), flush=True)
    json.dump(out, open("../../results/E/qdense_%s_N%d.json" % (name, N), "w"), indent=1)
