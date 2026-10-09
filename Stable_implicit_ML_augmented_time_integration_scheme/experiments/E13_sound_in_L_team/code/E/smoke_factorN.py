"""Smoke/verification of factorN (N = 64): Sx^T is the transpose of Sx (dense); the scalar exact Schur solve reproduces
the 3-field exact factor (I - g(L_ac + L_heat)) z = r (direct dense solve); H is symmetric; min eig of H."""
import sys, numpy as np, json
import stepE as SE, problems as PB, factorN as FN
EH, LA = SE.EH, SE.LA
out = {}
for name in ("wave", "spot", "pulse", "heater"):
    P = PB.build(name, 64); U, dx, k0 = P["U0"], P["dx"], P["kap0"]
    M = 384.0 if name != "heater" else 16384.0
    dt = M * P["h_rk3"]; g = SE.B.GAMMA_W * dt
    SE.set_weights("B")
    s = FN.StepEn(U, U, EH.f_full(U, dx, k0), EH.f_full(U, dx, k0), dt, dx, k0, dict(SE.SIL, M="elim_sxn", weights="B"))
    cp = s.cp; N = 64
    S = np.array([cp.Sx(np.eye(N)[j], g) for j in range(N)]).T
    ST = np.array([cp.SxT(np.eye(N)[j], g) for j in range(N)]).T
    Hm = np.array([cp.H(np.eye(N)[j], g) for j in range(N)]).T
    n3 = 3 * N
    A3 = np.zeros((n3, n3))
    for j in range(n3):
        e = np.zeros(n3); e[j] = 1; v = e.reshape(3, N)
        A3[:, j] = (v - g * s.L(v)).ravel()
    r = np.random.default_rng(1).standard_normal((3, N))
    z_ref = np.linalg.solve(A3, r.ravel()).reshape(3, N)
    e = np.linalg.solve(S, cp.rhs(r, g)); z = cp.back(r, e, g)
    zs = cp.solve(r, g, 1e-10, "sxn"); zj = cp.solve(r, g, 1e-10, "sxj")
    d = cp.jdiag(g)
    row = {"transpose_err": float(np.abs(ST - S.T).max() / np.abs(S).max()), "H_sym_err": float(np.abs(Hm - Hm.T).max() / np.abs(Hm).max()),
           "schur_vs_3field": float(np.abs(z - z_ref).max() / np.abs(z_ref).max()),
           "sxn_vs_3field": float(np.abs(zs - z_ref).max() / np.abs(z_ref).max()),
           "sxj_vs_3field": float(np.abs(zj - z_ref).max() / np.abs(z_ref).max()),
           "diag_probe_err": float(np.abs(d - np.diag(S)).max() / np.abs(np.diag(S)).max()),
           "H_min_eig": float(np.linalg.eigvalsh(0.5 * (Hm + Hm.T)).min()), "Sx_min_Re_eig": float(np.linalg.eigvals(S).real.min()),
           "M": M, "CFL": dt * P["smax"] / dx}
    out[name] = row; print(name, {k: "%.2e" % v for k, v in row.items()}, flush=True)
json.dump(out, open("../../results/E/smoke_factorN.json", "w"), indent=1)
