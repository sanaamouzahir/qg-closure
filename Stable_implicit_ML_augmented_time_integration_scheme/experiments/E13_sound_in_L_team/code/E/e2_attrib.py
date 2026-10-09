"""Attribution of the inner-operator indefiniteness (dense, frozen state): eig(M^-1 A) with A as the chord, and with the
slope term's N L part removed (A_noNL = E - dt W1 N - dt^2 Wd N N), per arm; plus dominant wavenumber of the Re<0 modes."""
import sys, json, numpy as np
import e2_dense as D
import problems as PB
SE, EH, LA, W = D.SE, D.EH, D.LA, D.W
name, N = sys.argv[1], int(sys.argv[2]); Ms = [float(m) for m in sys.argv[3].split(",")]
P = PB.build(name, N); U, dx, k0 = P["U0"], P["dx"], P["kap0"]
Jf = D.jac_frozen(U, dx, k0)
rho_, u_, p_ = EH.prim(U); hj = EH.HeatJac(U, dx, k0); n3 = 3 * N
Lh = D.dense(hj.apply, n3, U.shape)
bg = LA.Background(rho_, u_, p_, dx, lambda T: k0 * T ** 3); ac = LA.Acoustic(bg, "sym")
Lac = D.dense(lambda v: np.stack([-LA.D6(v[1], dx), -(EH.GAM - 1) * LA.D6(v[2], dx), -LA.D6(bg.h * v[1], dx)]), n3, U.shape)
Dd = rho_ * EH.CV
Kk = D.dense(lambda w: LA.Lk(hj.kf, w / Dd, dx), N, (N,))
for M in Ms:
    dt = M * P["h_rk3"]
    for arm, wt in (("heatonly", "B"), ("sil", "relaxed")):
        SE.set_weights(wt)
        if arm == "sil":
            L = Lh + Lac; F1 = ac.full_matrix(SE.B.GAMMA_W * dt).toarray()
        else:
            L = Lh; F1 = np.eye(n3); F1[2 * N:, 2 * N:] -= SE.B.GAMMA_W * dt * Kk
        Mm = np.linalg.matrix_power(F1, 5)
        X, Z = dt * L, Jf - L
        E, W1, Wd = D.polym(W.ECO, X), D.polym(W.WNP1, X), D.polym(W.WD, X)
        for lab, A in (("chord", E - dt * W1 @ Z - dt ** 2 * Wd @ Z @ Jf), ("no_NL", E - dt * W1 @ Z - dt ** 2 * Wd @ Z @ Z),
                       ("exactE_prec", None)):
            if A is None:
                A = E - dt * W1 @ Z - dt ** 2 * Wd @ Z @ Jf; Mx = E
            else:
                Mx = Mm
            lam, V = np.linalg.eig(np.linalg.solve(Mx, A))
            neg = lam.real < 0
            ks = []
            for j in np.where(neg)[0][:200]:
                v = V[:, j].reshape(3, N); s = np.abs(np.fft.fft(v, axis=1)).sum(axis=0)[:N // 2 + 1]; ks.append(int(np.argmax(s)))
            print(json.dumps({"M": M, "CFL": round(dt * P["smax"] / dx, 3), "x": round(dt * P["lambda_heat_max"], 1), "arm": arm,
                              "A": lab, "minRe": round(float(lam.real.min()), 3), "nneg": int(neg.sum()),
                              "maxabs": round(float(np.abs(lam).max()), 2),
                              "k_of_neg_modes(min,median,max)": [min(ks), int(np.median(ks)), max(ks)] if ks else None}))
