"""L-A5 step 0: consistency / exactness controls BEFORE any verdict.
  C1 weights: W_{n+1}(x), W_d(x) at x = 0, -1, -6, -10 for pe_pfloor and pe_run (spec quotes pe_run 0.44/0.16/0.10, -0.008)
  C2 state table: kappa_bar, |x|_max, theta*, |x_k|/|B_k| at the critical mode (|B_k| = 2) per CFL
  C3 exactness on the uniform states (unif_m03_h30, unif_m03_r5), CFL 1/2/4/8, both weight sets:
     - J_hi vs E28's Jdense (2-point) difference; non-circulance of the dense chord A
     - code symbol vs the spec-appendix (Roe) symbol: dispersive / dissipative / heat parts separately
     - rank-one identity q(xh) = q(0) I + (q(lam) - q(0))/lam xh on the analytic heat row
     - per-mode inverse (code symbol): |M_F^-1 A - I|; GCRO iteration count (random right side)
     - product recovered from Ahat by q(lam) -> q(0) and dropping Kh xh (spec check) vs the dense product symbol
Usage: python a5_checks.py  -> results/A5/checks.json (+ printed summary)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import la_lib1d as L  # noqa: E402

OUT = os.path.join(L.RES, "A5")
os.makedirs(OUT, exist_ok=True)


def main():
    rep = {"C1": {}, "C2": {}, "C3": []}
    for wn in ("pe_pfloor", "pe_run"):
        ws = L.weights(wn)
        rep["C1"][wn] = {"a1": ws.a1, "a2": ws.a2, "mu_roots": [[r.real, r.imag] for r in ws.mu_roots],
                         "W": {str(x): {"Wnp1": float(np.real(ws.W("Wnp1", x))), "Wd": float(np.real(ws.W("Wd", x)))}
                               for x in (0.0, -1.0, -6.0, -10.0)}}
        print(wn, json.dumps(rep["C1"][wn]["W"]))
    for nm in ("wave_rest_h30", "wave_m03_h30", "wave_rest_r5", "unif_m03_h30", "unif_m03_r5", "tvar27_r5",
               "uvar035_r5"):
        st = L.build(nm)
        rep["C2"][nm] = L.state_info(st)
        pc = rep["C2"][nm]["per_cfl"]
        print(nm, "kap0 %.4g kratio %.2f u/c %.2f" % (st["kap0"], rep["C2"][nm]["kappa_ratio"], rep["C2"][nm]["u_over_c_max"]),
              {c: ("x_max %.1f ratio %s x_crit %s" % (d["x_max_heat"], ("%.2f" % d["ratio_xB"]) if "ratio_xB" in d else "-",
                                                     ("%.2f" % d["x_crit"]) if "x_crit" in d else "-")) for c, d in pc.items()})
    rng = np.random.default_rng(11)
    for nm in ("unif_m03_h30", "unif_m03_r5"):
        st = L.build(nm)
        N, dx, k0 = st["N"], st["dx"], st["kap0"]
        U = st["U0"]
        J = L.jdense_hi(U, dx, k0)
        dt0 = L.P.dt_of_cfl(st, 1.0)
        s0 = L.P.Step28(U, U, L.P.f_lin(U, dx, k0), L.P.f_lin(U, dx, k0), dt0, dx, k0, L.weights("pe_pfloor"))
        J2 = s0.Jdense()
        jdiff = float(np.max(np.abs(J - J2)) / np.max(np.abs(J)))
        Lm = L.ldense(U, dx, k0)
        ub = L.mean_state(U)
        for wn in ("pe_pfloor", "pe_run"):
            ws = L.weights(wn)
            for cfl in (1, 2, 4, 8):
                dt = L.P.dt_of_cfl(st, cfl)
                X, K = dt * Lm, dt * (J - Lm)
                A = L.chord(ws, X, K)
                SA = L.circ_symbol(A, N)
                Ac = L.circ_dense(SA)
                noncirc = float(np.max(np.abs(A - Ac)) / np.max(np.abs(A)))
                Kh, Xh, _, _, _ = L.code_symbols(ub, N, dx, k0, dt)
                Ah = L.sym_chord(ws, Xh, Kh)
                Kr, Xr, lam = L.roe_symbols(ub, N, dx, k0, dt)
                Ar = L.sym_chord(ws, Xr, Kr)
                # dispersive / dissipative split of Kh: even (real) part vs odd (imag) part in theta
                sc = np.max(np.abs(Kr))
                d_disp = float(np.max(np.abs(Kh.imag - Kr.imag)) / sc)
                d_diss = float(np.max(np.abs(Kh.real - Kr.real)) / sc)
                d_heat = float(np.max(np.abs(Xh - Xr)) / max(np.max(np.abs(Xr)), 1e-300))
                d_A = float(np.max(np.abs(Ah - Ar)) / np.max(np.abs(Ar)))
                d_Adense = float(np.max(np.abs(Ah - SA)) / np.max(np.abs(SA)))
                # rank-one identity on the analytic heat row
                r1err = 0.0
                for cs in (ws.E, ws.Wnp1, ws.Wd):
                    q = L.sym_poly(cs, Xr)
                    q0 = cs[0]
                    ql = L.EW.polyval_asc(cs, lam)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        coef = np.where(np.abs(lam) > 0, (ql - q0) / np.where(lam == 0, 1, lam), 0)
                    q1 = q0 * np.eye(3)[None] + coef[:, None, None] * Xr
                    r1err = max(r1err, float(np.max(np.abs(q - q1)) / np.max(np.abs(q))))
                # per-mode inverse exactness
                MFi = L.circ_dense(np.linalg.inv(Ah))
                R = MFi @ A
                exact_err = float(np.max(np.abs(R - np.eye(R.shape[0]))))
                lamR = np.linalg.eigvals(R)
                b = rng.standard_normal((3, N))
                w = s0.w
                g = L.gcro_count(A, MFi, b, w, st["tau_in"], cap=100, tc="restart")
                g8 = L.gcro_count(A, MFi, b, w, 1e-8, cap=100, tc="restart")
                Jnc = float(np.max(np.abs(J - L.circ_dense(L.circ_symbol(J, N)))) / np.max(np.abs(J)))
                # product recovered from Ahat (q(lam)->q(0), drop Kh xh) vs E(X) mu0(B) symbol with B -> Kh (spec check)
                Wq = [L.sym_poly(cs, Xh) for cs in (ws.E, ws.Wnp1, ws.Wd)]
                Ex = Wq[0]
                rec = Ex - ws.Wnp1[0] * Ex @ Kh - ws.Wd[0] * Ex @ Kh @ Kh       # q(lam)->q(0) inside W = EW/E, drop Kh xh
                prod = Ex @ (np.eye(3)[None] - ws.a1 * Kh + ws.a2 * (Kh @ Kh))
                d_prod = float(np.max(np.abs(rec - prod)) / np.max(np.abs(prod)))
                row = {"state": nm, "weights": wn, "cfl": cfl, "dt": dt, "J_hi_vs_Jdense2pt": jdiff,
                       "A_noncirculance": noncirc, "code_vs_roe": {"dispersive": d_disp, "dissipative": d_diss,
                                                                   "heat": d_heat, "Ahat": d_A},
                       "Ahat_code_vs_dense_symbol": d_Adense, "rank_one_err": r1err,
                       "MFinvA_minus_I_max": exact_err, "MFinvA_eig_dev": float(np.max(np.abs(lamR - 1))),
                       "cond_Ahat_max": float(np.max(np.linalg.cond(Ah))), "eps_cond": float(2.2e-16 * np.max(np.linalg.cond(Ah))), "gcro_tau_in": g, "gcro_tol1e-8": g8, "J_noncirculance": Jnc, "product_recovery_err": d_prod}
                rep["C3"].append(row)
                print("cond %.1e eps*cond %.1e" % (row["cond_Ahat_max"], row["eps_cond"]), end=" ")
                print(nm, wn, cfl, "Jdiff %.1e noncirc %.1e disp %.1e diss %.1e heat %.1e Ahat %.1e r1 %.1e |MFiA-I| %.1e eigdev %.1e gcro %d (%s, true %.1e) gcro1e-8 %d (%s, true %.1e) Jnc %.1e prodrec %.1e"
                      % (jdiff, noncirc, d_disp, d_diss, d_heat, d_A, r1err, exact_err, float(np.max(np.abs(lamR - 1))), g["its"], g["status"],
                         g["true_rel"], g8["its"], g8["status"], g8["true_rel"], Jnc, d_prod), flush=True)
    json.dump(L.jsonable(rep), open(os.path.join(OUT, "checks.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
