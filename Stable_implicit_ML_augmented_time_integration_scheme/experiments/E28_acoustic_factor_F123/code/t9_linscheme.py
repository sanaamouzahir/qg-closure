"""E28 T9 independent diagnostic for the weight-set comparison in the marches: the step's LINEAR scheme, from dense
matrices, with no Krylov solver, no stop rule and no preconditioner.

Linearised about the uniform background of a wave state (rho 1, u = Mach c, p 0.6; f(Ubar) = 0), with J = the dense
Jacobian of the linear-weight f incl. heat (central FD columns, e28 Step28.Jdense), L = the exact heat Jacobian (dense),
X = dt L, K = dt (J - L), the implicit-slope step is exactly (e28_precond F8w / Lhs8w / A8w algebra):
    [E(X) - EW1(X) K - EWd(X) K (X + K)] u_{n+1} = [P(X) + EWn(X) K] u_n + EWnm1(X) K u_{n-1}
(ascending E-multiplied coefficients of the weight set; Horner = sum_k X^k (...)).
Run: u_0 = the wave perturbation U0 - Ubar, u_1 = expm(dt J) u_0 (exact start), then 30 steps; error at T = 31 dt
against expm(T J) u_0, measured with the march's own norm (E13 problems.rel_err on Ubar + u).
Also the Fourier analysis at the wave's mode (4 waves per domain, 32 cells per wavelength): the 3x3 symbol Jhat, the
6x6 two-step companion, its 3 principal roots vs exp(dt eig Jhat): amplitude ratio and phase error per mode.
If the marches' error difference between weight sets is a property of the weights, this reproduces it.
Usage: python t9_linscheme.py -> results/T9/T9_linscheme.json/.md"""
import json
import os
import sys

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import e28_weights as EW  # noqa: E402

EH, PB = P.EH, P.PB
RES = os.path.join(os.path.dirname(HERE), "results", "T9")
PE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")


def pm(cs, X, M):
    return EW.polymat_asc(cs, X, M)


def run(ws, name, cfl, nsteps=30):
    st = P.build_state(name)
    N, dx, k0 = st["N"], st["dx"], st["kap0"]
    dt = P.dt_of_cfl(st, cfl)
    Ub = EH.cons(np.ones(N), st["mach"] * np.ones(N), 0.6 * np.ones(N))
    s = P.Step28(Ub, Ub, P.f_lin(Ub, dx, k0), P.f_lin(Ub, dx, k0), dt, dx, k0, ws)
    J = s.Jdense()
    Ld = s.Ldense()
    n = 3 * N
    I = np.eye(n)
    X, K = dt * Ld, dt * (J - Ld)
    A = pm(ws.E, X, I) - pm(ws.Wnp1, X, K) - pm(ws.Wd, X, K @ (X + K))
    R0 = pm(ws.P, X, I) + pm(ws.Wn, X, K)
    R1 = pm(ws.Wnm1, X, K)
    lu = sla.lu_factor(A)
    u0 = (st["U0"] - Ub).ravel()
    E1 = sla.expm(dt * J)
    um, u = u0, E1 @ u0
    for _ in range(nsteps):
        um, u = u, sla.lu_solve(lu, R0 @ u + R1 @ um)
    uex = sla.expm((nsteps + 1) * dt * J) @ u0
    err = PB.rel_err(Ub + u.reshape(3, N), Ub + uex.reshape(3, N))
    # Fourier analysis at the wave mode
    kidx = N // 32
    ph = np.exp(-2j * np.pi * kidx * np.arange(N) / N)

    def sym(M):
        S = np.zeros((3, 3), complex)
        for a in range(3):
            for b in range(3):
                S[a, b] = M[a * N:(a + 1) * N, b * N] @ ph
        return S
    Jh, Lh = sym(J), sym(Ld)
    Xh, Kh = dt * Lh, dt * (Jh - Lh)
    I3 = np.eye(3)
    Ah = pm(ws.E, Xh, I3) - pm(ws.Wnp1, Xh, Kh) - pm(ws.Wd, Xh, Kh @ (Xh + Kh))
    C = np.zeros((6, 6), complex)
    Ai = np.linalg.inv(Ah)
    C[:3, :3] = Ai @ (pm(ws.P, Xh, I3) + pm(ws.Wn, Xh, Kh))
    C[:3, 3:] = Ai @ pm(ws.Wnm1, Xh, Kh)
    C[3:, :3] = I3
    lam = np.linalg.eigvals(dt * Jh)
    rts = np.linalg.eigvals(C)
    modes = []
    for z in lam:
        ex = np.exp(z)
        j = int(np.argmin(np.abs(rts - ex)))
        modes.append({"dtlam": [z.real, z.imag], "exact_abs": abs(ex), "root_abs": abs(rts[j]),
                      "amp_ratio": abs(rts[j]) / abs(ex), "phase_err": float(np.angle(rts[j] / ex))})
    return {"ws": ws.name, "state": name, "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "err_linear": err, "modes": modes,
            "x_heat_wave_mode": float(np.max(np.abs(np.linalg.eigvals(Xh))))}


def main():
    os.makedirs(RES, exist_ok=True)
    sets = [EW.WeightSet.from_json(PE), EW.WeightSet.option_b()]
    rows = []
    for name in ("wave_m03_h30", "wave_rest_h30", "wave_m03_h0"):
        for cfl in (2, 4, 8):
            for ws in sets:
                r = run(ws, name, cfl)
                rows.append(r)
                print(ws.name, name, cfl, "err %.3e" % r["err_linear"],
                      ["|%.4f| %+.3f" % (m["amp_ratio"], m["phase_err"]) for m in r["modes"]], flush=True)
    json.dump({"doc": __doc__, "rows": rows}, open(os.path.join(RES, "T9_linscheme.json"), "w"), indent=1)
    md = ["# T9 linear scheme from dense matrices (code/t9_linscheme.py): error at T = 31 dt, 30 steps after an exact start", "",
          "Mode columns: dt*lambda of the wave-mode symbol (3 modes), and for each the scheme root vs exp(dt lambda): amplitude ratio, phase error (rad).", "",
          "| state | CFL | M | ws | linear-scheme error at T | mode 1: dt lam / amp / phase | mode 2 | mode 3 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ms = ["%.2f%+.2fi / %.4f / %+.3f" % (m["dtlam"][0], m["dtlam"][1], m["amp_ratio"], m["phase_err"]) for m in r["modes"]]
        md.append("| %s | %g | %.0f | %s | %.3e | %s |" % (r["state"], r["cfl"], r["M"], r["ws"], r["err_linear"], " | ".join(ms)))
    open(os.path.join(RES, "T9_linscheme.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
