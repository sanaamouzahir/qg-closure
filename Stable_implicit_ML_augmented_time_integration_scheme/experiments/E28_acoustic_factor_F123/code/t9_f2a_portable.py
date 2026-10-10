"""E28 T9 task 2c/2d: a PORTABLE solve for the boosted F2(a) shifted system (B_a - r I) x = q with VARIABLE velocity,
to replace the 1D sparse LU (the open 3D item of T6/T7), and the one-solve mu^-1 inside F2(a).

Operator: B_a = dt L_ac^(a), L_ac^(a) x = -D6(Ahat x) + delta6(|Ahat| x)/(60 dx), Ahat the heat-consistent Doppler-boosted
cellwise 3x3 matrix (T6), |Ahat| its own Roe matrix (T7 candidate (a); t8_ops.LacA8 with the T8 defaults).
Route (portable, 3D-ready): right-preconditioned GMRES(30) on the full 3N system; conditioner = the EXACT inverse of the
same operator at the MEAN state (mean rho, u, p, w: constant coefficients -> block circulant; one 3x3 complex solve per
Fourier mode, i.e. in 3D one 5x5 per mode between a forward and an inverse FFT of the 5 fields).  Variant 'fft0' = the
conditioner alone (no Krylov).
Checks: (1) GMRES+FFT at tol 1e-13 vs a dense solve of (B_a - r1 I) (pass 1e-12); (2) iterations at tol 1e-3 / 1e-6 /
1e-12 = the cost per shifted solve in B_a matvecs + conditioner applications; (3) the conditioner alone: its error;
(4) mu^-1: one-solve Im[(B - r1)^-1 q]/(a2 Im r1) vs two-solve partial fractions vs a dense solve of mu(B) (normwise
backward error on mu(B)); (5) measured walls of one B_a matvec, one conditioner application, one f (loaded laptop).
States: the E28 1D states (N 128, dx 1/128) at their start-pair u_n, PLUS two variable-velocity states built here
(u = M c sin(2 pi x): Mach 0.3 / 0.7 amplitude, mean velocity 0, sign changes; rho 1, p 0.6; heat ratio 0 and 30) -
the 1D analogue of the 3D vortex flows where F2(a) has to be inverted.  CFL (c+|u|) dt/dx in {1, 4, 8, 16, 32}.
Usage: python t9_f2a_portable.py -> results/T9/T9_f2a_portable.json/.md"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t9_lib as L9  # noqa: E402
import e28_precond as P  # noqa: E402
import t8_ops as O8  # noqa: E402
import t6_f2_elim as T6  # noqa: E402

EH, PB = P.EH, P.PB
RES = os.path.join(os.path.dirname(HERE), "results", "T9")


def vel_state(mach, ratio, N=128):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    c0 = np.sqrt(EH.GAM * 0.6)
    U = EH.cons(np.ones(N), mach * c0 * np.sin(2 * np.pi * x), 0.6 * np.ones(N))
    kap0 = P._kap0_for_ratio(U, dx, ratio)
    h_ac, h_heat, h_rk3, lm = PB.steps(U, dx, kap0)
    nm = "velsin_m%02d_h%d" % (round(mach * 10), ratio)
    return {"name": nm, "desc": "variable velocity u = %.1f c sin(2 pi x) (mean 0, sign changes), rho 1, p 0.6, heat ratio %g" % (mach, ratio),
            "N": N, "dx": dx, "U0": U, "kap0": kap0, "heat_ratio": float(ratio), "mach": mach, "moving": True, "smax": PB.smax(U),
            "h_ac": h_ac, "h_heat": h_heat, "h_rk3": h_rk3, "lambda_heat_max": lm, "tau_in": 3e-3}


def gm(op, b, tol, C):
    return T6._gmres(op, b, tol, C, 30, 3000)


def cell(ws, st, cfl):
    dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt)
    dx, k0 = st["dx"], st["kap0"]
    s = P.Step28(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws)
    co = O8.LacA8(un, dt, dx, "F2", ws, kap0=k0)
    Bm = co.sparse().tocsr()
    n = Bm.shape[0]
    rho, u, p = EH.prim(un)
    r1, r2 = ws.mu_roots
    rng = np.random.default_rng(11)
    q = rng.standard_normal(n)
    Bd = Bm.toarray()
    I = np.eye(n)
    out = {"state": st["name"], "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "umin": float(u.min()), "umax": float(u.max()),
           "rho_range": [float(rho.min()), float(rho.max())], "w_mean": float(np.mean(co.w)), "ws": ws.name}
    xref = np.linalg.solve(Bd - r1 * I, q.astype(complex))
    C = L9.BlockFFT(s, r1)
    op = lambda x: Bm @ x - r1 * x  # noqa: E731
    x13, its13, rel13 = gm(op, q.astype(complex), 1e-13, C.apply)
    out["err_1e-13"] = float(np.linalg.norm(x13 - xref) / np.linalg.norm(xref))
    out["its_1e-13"] = its13
    for tol in (1e-3, 1e-6, 1e-12):
        x, its, rel = gm(op, q.astype(complex), tol, C.apply)
        out["its_%g" % tol] = its
        out["err_%g" % tol] = float(np.linalg.norm(x - xref) / np.linalg.norm(xref))
    out["err_fft0"] = float(np.linalg.norm(C.apply(q.astype(complex)) - xref) / np.linalg.norm(xref))
    xn, itsn, _ = gm(op, q.astype(complex), 1e-6, None)
    out["its_noC_1e-6"] = itsn
    # mu^-1: one-solve vs two-solve vs dense mu(B)
    muB = I - ws.a1 * Bd + ws.a2 * (Bd @ Bd)
    x2 = np.linalg.solve(Bd - r2 * I, q.astype(complex))
    z_two = np.real((xref - x2) / (ws.a2 * (r1 - r2)))
    z_one = np.imag(xref) / (ws.a2 * np.imag(r1))
    z_dense = np.linalg.solve(muB, q)
    nmu = np.linalg.norm(muB, 2)
    bwe = lambda z: float(np.linalg.norm(muB @ z - q) / (nmu * np.linalg.norm(z) + np.linalg.norm(q)))  # noqa: E731
    out.update(mu_one_vs_two=float(np.linalg.norm(z_one - z_two) / np.linalg.norm(z_two)),
               mu_one_vs_dense=float(np.linalg.norm(z_one - z_dense) / np.linalg.norm(z_dense)),
               bw_one=bwe(z_one), bw_two=bwe(z_two), bw_dense=bwe(z_dense), cond_muB=float(np.linalg.cond(muB)))
    # one-solve with the portable route at 1e-6 vs exact mu^-1
    xp6, _, _ = gm(op, q.astype(complex), 1e-6, C.apply)
    out["mu_one_portable6_vs_exact"] = float(np.linalg.norm(np.imag(xp6) / (ws.a2 * np.imag(r1)) - z_two) / np.linalg.norm(z_two))
    xp3, _, _ = gm(op, q.astype(complex), 1e-3, C.apply)
    out["mu_one_portable3_vs_exact"] = float(np.linalg.norm(np.imag(xp3) / (ws.a2 * np.imag(r1)) - z_two) / np.linalg.norm(z_two))
    # walls (loaded laptop; medians)
    def med(fn, reps=50):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    qc = q.astype(complex)
    tf = med(lambda: P.f_lin(un, dx, k0))
    out["w_Bmv_over_f"] = med(lambda: op(qc)) / tf
    out["w_fftc_over_f"] = med(lambda: C.apply(qc)) / tf
    out["t_f_s"] = tf
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    ws = P.get_ws()
    states = [P.build_state(nm) for nm in ("wave_rest_h30", "wave_m03_h30", "wave_m07_h30", "spot_rest_h30", "spot_m03_h30", "wave_m03_h0")]
    states += [vel_state(0.3, 0), vel_state(0.3, 30), vel_state(0.7, 0), vel_state(0.7, 30)]
    rows = []
    fn = os.path.join(RES, "T9_f2a_portable_%s.json" % ws.name)
    for st in states:
        for cfl in (1, 4, 8, 16, 32):
            r = cell(ws, st, cfl)
            rows.append(r)
            print(st["name"], cfl, "err13 %.1e its 1e-3/1e-6/1e-12 %d/%d/%d noC %d fft0 %.1e mu1-vs-2 %.1e" % (
                r["err_1e-13"], r["its_0.001"], r["its_1e-06"], r["its_1e-12"], r["its_noC_1e-6"], r["err_fft0"], r["mu_one_vs_two"]), flush=True)
            json.dump({"doc": __doc__, "ws": ws.name, "rows": rows, "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}, open(fn, "w"), indent=1)
    md = ["# T9 portable F2(a) shifted solve, variable velocity (code/t9_f2a_portable.py), weights %s" % ws.name, "",
          "(B_a - r1 I) x = q, q white noise, N 128. GMRES(30) right-preconditioned by the exact mean-state block-FFT inverse. "
          "Iterations = B_a matvecs = conditioner applications per shifted solve. Walls loaded.", "",
          "| state | u range | CFL | M | err vs dense at 1e-13 (its) | its 1e-3 / 1e-6 / 1e-12 | its no conditioner 1e-6 | conditioner alone err | one-solve vs two-solve mu^-1 | backward err one / two / dense LU | one-solve with GMRES 1e-3 / 1e-6 vs exact | wall B_a mv / f | wall cond / f |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| %s | %.2f..%.2f | %g | %.0f | %.1e (%d) | %d / %d / %d | %d | %.1e | %.1e | %.1e / %.1e / %.1e | %.1e / %.1e | %.2f | %.2f |" % (
            r["state"], r["umin"], r["umax"], r["cfl"], r["M"], r["err_1e-13"], r["its_1e-13"], r["its_0.001"], r["its_1e-06"], r["its_1e-12"],
            r["its_noC_1e-6"], r["err_fft0"], r["mu_one_vs_two"], r["bw_one"], r["bw_two"], r["bw_dense"],
            r["mu_one_portable3_vs_exact"], r["mu_one_portable6_vs_exact"], r["w_Bmv_over_f"], r["w_fftc_over_f"]))
    open(os.path.join(RES, "T9_f2a_portable_%s.md" % ws.name), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
