"""E28 T7: verification of candidate (a)'s operator, its F1 scalar elimination and mu^-1 by partial fractions; extra
cost per M^-1 application.  No march.
Runs: T6's verification states (random smooth rest / Mach ~0.7, random rough Mach ~0.3, E13 spot Mach 0.3, smooth wave
Mach 0.3, E13 heater) at N = 64, 128; CFL (c+|u|) {0.5, 2, 8, 16, 32}; kinds F1 / F2, w heat-consistent (r_h 30; heater
kap0 0.216) and adiabatic.  Checks:
  sym      : on a uniform state, sparse B applied to Fourier modes == the t7_symbols candidate-(a) symbol;
  absA     : at rest |Ahat0| == Ahat0^2 / c_e cellwise (the structure the elimination uses);
  shift    : F1 elimination (direct scalar S) vs dense 3N x 3N complex solve (pass <= 1e-12); GMRES on S (tol 1e-13);
             F2 direct sparse LU vs dense;
  mu       : mu(B)^-1 by the two shifts + partial fractions vs a dense solve of mu(B) (labelled reference);
  pf       : the scalar partial-fraction identity on a complex grid incl. the B spectrum (target 1e-14).
Cost (N = 128, spot Mach 0.3 at rest-frame F1 kinds and the wave at rest): wall of one S matvec for F1(a) vs T6's
central F1 S vs one linear-weight f; GMRES iterations per shift on S for F1(a) and central F1 at tau 1e-6, with no
conditioner and with the FFT inverse of S at mean coefficients.
Usage: python t7_elim_check.py -> results/T7/T7_elim.json + .md"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t6_f2_elim as T6  # noqa: E402
import t7_ops as O  # noqa: E402
import t7_symbols as T7S  # noqa: E402
import t0_symbols as T0  # noqa: E402
import e28_weights as WTS  # noqa: E402

EH = T6.EH
E28 = os.path.dirname(HERE)
RES = os.path.join(E28, "results", "T7")


def sym_check(ws):
    """uniform state (rho 1, p 0.6, u = Mach), N = 64: Fourier symbol of sparse B vs Sym7 'a'."""
    N, dx = 64, 1.0 / 64
    worst = 0.0
    for mach in (0.0, 0.3, 0.7):
        U = EH.cons(np.ones(N), mach * np.ones(N), 0.6 * np.ones(N))
        for kind, w in (("F1", 0.4), ("F2", 0.4), ("F2", 0.0)):
            dt = 8 * dx / (1 + mach)
            co = O.LacA(U, dt, dx, kind, ws, w=w)
            Bm = co.sparse().toarray()
            th = 2 * np.pi * np.arange(1, N // 2 + 1) / N
            off = (np.arange(N) + N // 2) % N - N // 2
            ph = np.exp(1j * th[:, None] * off[None, :])
            S = np.zeros((th.size, 3, 3), complex)
            for a in range(3):
                for b in range(3):
                    S[:, a, b] = ph @ Bm[a * N, b * N:(b + 1) * N]
            st = T7S.Sym7(mach, 0)
            st.cand = "a"
            # Sym7 at the same w: build directly
            Ah = T6.ahat_cells(np.array([1.0]), np.array([mach]), np.array([0.6]), np.array([w]), kind)[0]
            Sy = dt * (-(1j * T0.s6(th) / dx)[:, None, None] * Ah - (T0.d6(th) / dx)[:, None, None] * T0.absA(Ah))
            worst = max(worst, float(np.max(np.abs(S - Sy)) / np.max(np.abs(Sy))))
    return worst


def fft_cond(co, r, dt):
    """FFT inverse of the F1(a) scalar S at mean coefficients: S_hat = -R - dt^2 c^2 (s6/dx)^2 / R,
    R = r + dt c d6/dx (c = mean c_e)."""
    N, dx = co.N, co.dx
    th = 2 * np.pi * np.fft.fftfreq(N)
    c = float(np.mean(co.ce))
    R = r + dt * c * T0.d6(th) / dx
    Sh = -R - (dt * c * T0.s6(th) / dx) ** 2 / R
    return lambda v: np.fft.ifft(np.fft.fft(v) / Sh)


def fft_cond_central(co6, r, dt):
    """FFT inverse of T6's central F1 S (= I - g^2 D(al D + be D et)) at mean coefficients."""
    N, dx = co6.N, co6.dx
    th = 2 * np.pi * np.fft.fftfreq(N)
    c2 = float(np.mean(co6.a(1, 0) + co6.a(1, 2) * co6.a(2, 1)))
    g = dt / r
    Sh = 1.0 + g * g * c2 * (T0.s6(th) / dx) ** 2
    return lambda v: np.fft.ifft(np.fft.fft(v) / Sh)


def med_time(fn, reps=200):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    t00 = time.perf_counter()
    ws = WTS.WeightSet.from_env()
    r1, r2 = ws.mu_roots
    rng = np.random.default_rng(20261009)
    res = {"doc": __doc__, "weights": ws.name, "cells": []}
    res["sym_check_a"] = sym_check(ws)
    print("sym", res["sym_check_a"], flush=True)
    worst = {"absA": 0.0, "shift_F1": 0.0, "gmres_F1": 0.0, "shift_F2": 0.0, "mu": 0.0, "eig_imag": 0.0}
    for N in (64, 128):
        dx = 1.0 / N
        for sname, (U, rh) in T6.states(N, rng).items():
            rho, u, p = EH.prim(U)
            smax = float(np.max(np.abs(u) + np.sqrt(EH.GAM * p / rho)))
            kap0 = 0.216 if rh is None else T6.kap0_for_rh(U, dx, rh)
            for cfl in (0.5, 2.0, 8.0, 16.0, 32.0):
                dt = cfl * dx / smax
                for kind in ("F1", "F2"):
                    for wm in ("hc", "ad"):
                        co = O.LacA(U, dt, dx, kind, ws, kap0=kap0 if wm == "hc" else 0.0)
                        Bs = co.sparse()
                        Bd = Bs.toarray()
                        n = 3 * N
                        I3 = np.eye(n)
                        q = rng.standard_normal((3, N))
                        cell = {"N": N, "state": sname, "cfl": cfl, "kind": kind, "w": wm, "w_mean": float(co.w.mean())}
                        cell["Bmv_err"] = float(np.linalg.norm(co.matvec(q).ravel() - Bd @ q.ravel()) / np.linalg.norm(Bd @ q.ravel()))
                        worst["eig_imag"] = max(worst["eig_imag"], co.eig_imag)
                        if kind == "F1":
                            A0sq = np.einsum("nab,nbc->nac", co.A, co.A) / co.ce[:, None, None]
                            e = float(np.max(np.abs(A0sq - co.absA)) / np.max(np.abs(co.absA)))
                            cell["absA_err"] = e
                            worst["absA"] = max(worst["absA"], e)
                        sh = []
                        for rn, r in (("r1", r1), ("r2", r2)):
                            xd = np.linalg.solve(Bd - r * I3, q.ravel().astype(complex))
                            if kind == "F1":
                                s = O.ShiftF1A(co, r)
                                xe, _ = s.solve(q, "direct")
                                e = float(np.linalg.norm(xe.ravel() - xd) / np.linalg.norm(xd))
                                cell["shift_err_" + rn] = e
                                worst["shift_F1"] = max(worst["shift_F1"], e)
                                if rn == "r1":
                                    xk, its = s.solve(q, "krylov", tol=1e-13)
                                    ek = float(np.linalg.norm(xk.ravel() - xd) / np.linalg.norm(xd))
                                    cell["gmres_err_r1"], cell["gmres_its_r1"] = ek, its
                                    worst["gmres_F1"] = max(worst["gmres_F1"], ek)
                            else:
                                s = O.ShiftDirect(Bs, r)
                                xe, _ = s.solve(q)
                                e = float(np.linalg.norm(xe.ravel() - xd) / np.linalg.norm(xd))
                                cell["shift_err_" + rn] = e
                                worst["shift_F2"] = max(worst["shift_F2"], e)
                            sh.append(s)
                        muB = I3 - ws.a1 * Bd + ws.a2 * (Bd @ Bd)
                        zd = np.linalg.solve(muB, q.ravel())
                        z = O.mu_inv(sh, q, ws) if kind == "F2" else O.mu_inv(sh, q, ws, inner="direct")
                        em = float(np.linalg.norm(z.ravel() - zd) / np.linalg.norm(zd))
                        cell["mu_err"] = em
                        if N == 64:
                            cell["cond_muB"] = float(np.linalg.cond(muB))
                            ev = np.linalg.eigvals(Bd)
                            pf = ws.mu_inv_pf(ev) * ws.mu_of(ev) - 1.0
                            cell["pf_identity_on_specB"] = float(np.max(np.abs(pf)))
                        worst["mu"] = max(worst["mu"], em)
                        res["cells"].append(cell)
            print("N=%d %s done %s" % (N, sname, {k: "%.1e" % v for k, v in worst.items()}), flush=True)
    res["worst"] = worst
    zg = np.linspace(-40, 40, 161) + 1j * np.linspace(-40, 40, 161)[:, None]
    res["pf_identity_grid"] = float(np.max(np.abs(ws.mu_inv_pf(zg) * ws.mu_of(zg) - 1.0)))
    res["pf_identity_specB_max"] = max(c.get("pf_identity_on_specB", 0.0) for c in res["cells"])
    res["mu_err_cond_ratio_max"] = max(c["mu_err"] / (c["cond_muB"] * 2.2e-16) for c in res["cells"] if "cond_muB" in c)

    # ------------------------------------------------------------------------------------------ cost + iterations
    import e28_precond as P
    cost = []
    for sname, cfls in (("wave_rest_h30", (1, 4, 8, 12, 16, 24, 32)), ("spot_rest_h30", (1, 4, 8, 16, 32)),
                        ("wave_rest_h0", (1, 4, 8, 16, 32))):
        st = P.build_state(sname)
        U, dx, k0 = st["U0"], st["dx"], st["kap0"]
        tf = med_time(lambda: P.f_lin(U, dx, k0), 200)
        for cfl in cfls:
            dt = P.dt_of_cfl(st, cfl)
            co = O.LacA(U, dt, dx, "F1", ws, kap0=k0)
            co6 = T6.build_lac(U, dt, dx, "F1", ws, kap0=k0)
            sA = O.ShiftF1A(co, r1)
            s6 = T6._Shift(co6, r1)
            m = rng.standard_normal(st["N"]).astype(complex)
            q = rng.standard_normal((3, st["N"]))
            row = {"state": sname, "cfl": cfl, "dt": dt, "M_dt_rk3": dt / st["h_rk3"], "t_f": tf,
                   "t_S_a": med_time(lambda: sA.S(m)), "t_S_c6": med_time(lambda: s6.S(m)),
                   "t_Rinv": med_time(lambda: sA.Rinv(m)),
                   "t_rhs_back_a": med_time(lambda: sA.back(q, sA.rhs(q)), 100),
                   "t_rhs_back_c6": med_time(lambda: s6.back(q, s6.rhs(q)), 100)}
            for lab, sobj, cond in (("a_none", sA, None), ("a_fft", sA, fft_cond(co, r1, dt)),
                                    ("c6_none", s6, None), ("c6_fft", s6, fft_cond_central(co6, r1, dt))):
                b = sobj.rhs(q.astype(complex))
                _, its, rel = T6._gmres(sobj.S, b, 1e-6, cond, 30, 3000)
                row["its_" + lab] = int(its)
            row["w_S_a"] = row["t_S_a"] / tf
            row["w_S_c6"] = row["t_S_c6"] / tf
            cost.append(row)
            print("cost", sname, cfl, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                                       if k.startswith(("its", "w_"))}, flush=True)
    res["cost"] = cost
    res["wall_s"] = time.perf_counter() - t00
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(os.path.join(RES, "T7_elim.json"), "w"), indent=1)
    md = ["# T7 elimination / partial fractions / cost (code/t7_elim_check.py), weights %s" % ws.name, "",
          "Symbol of the sparse candidate-(a) B on uniform states vs t7_symbols: %.1e" % res["sym_check_a"],
          "Worst over %d cells: %s" % (len(res["cells"]), json.dumps({k: "%.2e" % v for k, v in worst.items()})),
          "Partial-fraction identity |mu^-1_pf(z) mu(z) - 1|: grid [-40,40]^2 %.1e; on every eigenvalue of B (N=64 cells) %.1e"
          % (res["pf_identity_grid"], res["pf_identity_specB_max"]),
          "mu^-1 (two shifts + pf) vs dense mu(B) solve, max of err / (cond(mu(B)) eps): %.2f" % res["mu_err_cond_ratio_max"], "",
          "| N | state | CFL | kind | w | shift err r1/r2 | GMRES err (its) | mu err | cond mu(B) |", "|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        md.append("| %d | %s | %g | %s | %s | %.1e / %.1e | %s | %.1e | %s |" % (
            c["N"], c["state"], c["cfl"], c["kind"], c["w"], c["shift_err_r1"], c["shift_err_r2"],
            ("%.1e (%d)" % (c["gmres_err_r1"], c["gmres_its_r1"])) if "gmres_err_r1" in c else "-", c["mu_err"],
            ("%.1e" % c["cond_muB"]) if "cond_muB" in c else "-"))
    md += ["", "## Cost per shifted solve, F1(a) vs central F1 (N = 128, shift r1, GMRES to 1e-6)", "",
           "| state | CFL | M x dt_RK3 | w_S(a) | w_S(c6) | R^-1 wall / f | rhs+back (a) / f | rhs+back (c6) / f | its a none / fft | its c6 none / fft |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cost:
        md.append("| %s | %g | %.1f | %.2f | %.2f | %.2f | %.2f | %.2f | %d / %d | %d / %d |" % (
            r["state"], r["cfl"], r["M_dt_rk3"], r["w_S_a"], r["w_S_c6"], r["t_Rinv"] / r["t_f"],
            r["t_rhs_back_a"] / r["t_f"], r["t_rhs_back_c6"] / r["t_f"], r["its_a_none"], r["its_a_fft"],
            r["its_c6_none"], r["its_c6_fft"]))
    open(os.path.join(RES, "T7_elim.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("done %.1f s" % res["wall_s"])


if __name__ == "__main__":
    main()
