"""E13 PART_E: dense linear prediction of both steps on a frozen state (independent diagnostic for the marches).
For a state U (N cells, 3N unknowns) and dt:
  Jf  = dense Jacobian of the frozen-weight f (+ exact heat) at U   (columns by central FD, h = 1e-7 relative)
  L   = dense L of the arm: 'heat' (exact heat Jacobian) or 'heat+ac' (+ L_ac at rest)
  M   = dense preconditioner: heat-only (I - g Lkappa_EE)^5 on the E row (rho, m pass through), or the elimination's
        (I - g (L_ac + K_sym))^5 (lac1d full_matrix), g = gamma_E dt
  A   = E(X) - dt W1(X)(Jf - L) - dt^2 Wd(X)(Jf - L) Jf       (the chord matrix at U, f'' dropped)
  rho = spectral radius of the 6N x 6N companion of the linearised scheme (frozen coefficients) = partC4.companion in
        dense form:  lhs u_{n+1} = (P + dt Wn Z) u_n + dt Wm1 Z u_{n-1},  lhs = E - dt W1 Z - dt^2 Wd Z Jf, Z = Jf - L
Outputs per dt: rho, |R|-free; eig(M^-1 A): min Re, max |.|, count Re < 0; condition proxy max|lam|/min|lam|."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stepE as SE  # noqa: E402
import problems as PB  # noqa: E402

EH, LA, SF, W = SE.EH, SE.LA, SE.SF, SE.W


def polym(cs, X):
    n = X.shape[0]
    acc = cs[-1] * np.eye(n)
    for c in cs[-2::-1]:
        acc = acc @ X + c * np.eye(n)
    return acc


def dense(op, n3, shape):
    M = np.zeros((n3, n3))
    for j in range(n3):
        e = np.zeros(n3); e[j] = 1.0
        M[:, j] = op(e.reshape(shape)).ravel()
    return M


def jac_frozen(U, dx, k0):
    w = SF.weights_at(U)
    sc = np.abs(U).max(axis=1)
    sc = np.where(sc > 0, sc, np.abs(U).max())          # zero field (momentum at rest): use the largest field scale

    def op(v):
        h = 1e-7 * sc[np.argmax(np.abs(v).sum(axis=1))]
        return (SE.f_frozen_h(U + h * v, dx, w, k0) - SE.f_frozen_h(U - h * v, dx, w, k0)) / (2 * h)
    return dense(op, U.size, U.shape)


def analyse(U, dx, k0, dt, arm, weights, Jf=None):
    SE.set_weights(weights)
    N = U.shape[1]
    n3 = 3 * N
    rho_, u_, p_ = EH.prim(U)
    hj = EH.HeatJac(U, dx, k0)
    Lh = dense(hj.apply, n3, U.shape)
    if arm == "sil":
        bg = LA.Background(rho_, u_, p_, dx, (lambda T: k0 * T ** 3) if k0 > 0 else None)
        ac = LA.Acoustic(bg, "sym" if k0 > 0 else None)
        Lac = dense(lambda v: np.stack([-LA.D6(v[1], dx), -(EH.GAM - 1) * LA.D6(v[2], dx), -LA.D6(bg.h * v[1], dx)]),
                    n3, U.shape)
        L = Lh + Lac
        F1 = ac.full_matrix(SE.B.GAMMA_W * dt).toarray()
    else:
        L = Lh
        D = rho_ * EH.CV
        Kk = dense(lambda w: LA.Lk(hj.kf, w / D, dx), N, (N,))
        F1 = np.eye(n3)
        F1[2 * N:, 2 * N:] -= SE.B.GAMMA_W * dt * Kk
    Mm = np.linalg.matrix_power(F1, 5)
    if Jf is None:
        Jf = jac_frozen(U, dx, k0)
    X, Z = dt * L, Jf - L
    E = polym(W.ECO, X)
    W1, Wn, Wm, Wd, P = (polym(W.WNP1, X), polym(W.WN, X), polym(W.WNM1, X), polym(W.WD, X), polym(W.PCO, X))
    A = E - dt * W1 @ Z - dt ** 2 * Wd @ Z @ Jf
    lam = np.linalg.eigvals(np.linalg.solve(Mm, A))
    A1 = np.linalg.solve(A, P + dt * Wn @ Z)
    A2 = np.linalg.solve(A, dt * Wm @ Z)
    C = np.block([[A1, A2], [np.eye(n3), np.zeros((n3, n3))]])
    mu = np.linalg.eigvals(C)
    return {"dt": dt, "arm": arm, "weights": weights, "rho_scheme": float(np.max(np.abs(mu))),
            "n_modes_rho_gt_1+1e-8": int(np.sum(np.abs(mu) > 1 + 1e-8)),
            "MinvA_min_Re": float(lam.real.min()), "MinvA_max_abs": float(np.abs(lam).max()),
            "MinvA_min_abs": float(np.abs(lam).min()), "MinvA_n_Re_neg": int(np.sum(lam.real < 0)),
            "MinvA_max_abs_minus_1": float(np.abs(lam - 1).max())}, Jf


if __name__ == "__main__":
    name = sys.argv[1]
    Ms = [float(m) for m in sys.argv[2].split(",")]
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else ["heatonly:B", "sil:relaxed"]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    P = PB.build(name, N)
    U, dx, k0 = P["U0"], P["dx"], P["kap0"]
    Jf = jac_frozen(U, dx, k0)
    out = {"doc": __doc__, "problem": name, "N": N, "heat_ratio": PB.HEAT_RATIO, "h_rk3": P["h_rk3"], "h_ac": P["h_ac"], "kap0": k0, "rows": []}
    for M in Ms:
        dt = M * P["h_rk3"]
        for a in arms:
            arm, wt = a.split(":")
            r, _ = analyse(U, dx, k0, dt, arm, wt, Jf)
            r.update({"M": M, "acoustic_CFL": dt * P["smax"] / dx, "x_heat": dt * P["lambda_heat_max"]})
            out["rows"].append(r)
            print(json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "..", "results", "E", "dense_%s_N%d_r%g.json" % (name, N, PB.HEAT_RATIO)), "w"), indent=1)
