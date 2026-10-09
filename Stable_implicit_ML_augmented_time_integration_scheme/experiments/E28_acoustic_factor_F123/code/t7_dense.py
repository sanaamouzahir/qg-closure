"""E28 T7: dense check of candidate (a) on real 1D states (T0's dense-check protocol, candidate B swapped in).
Case: N = 64 periodic, dx = 1/64; states uniform at rest (identity check) and the smooth wave rho = 1 + a cos,
u = Mach + a cos, p = 0.6 + a cos (a = 1e-2, 2 wavelengths) at Mach 0 / 0.3 / 0.7; r_h 0 and 30 (T0's kappa);
dt = CFL dx / max(c + |u|), CFL {1, 4, 8, 16, 24, 32}.  Dense J = central-FD columns of the real linear-weight f, dense
heat = E13 HeatJac, chord A = E(X) - dt W1(X) J - dt^2 Wd(X) J (J + L).  Forms (B = candidate (a), t7_ops.LacA; base =
T6 central-6): F1, F2 (products, cellwise heat-consistent w), F3ad/F1, F3ad/F2 (A_lin^-1 exact, w = 0).  Number: min Re
eig(M^-1 A) (3N x 3N) and count of negative real parts, beside the t7_symbols value at the mean state, same dt.
Also: |B_(a), F2, w=0 - dt J_dense| / |dt J_dense| (how far the analytic frozen-coefficient (a) is from the real
linear J on a non-uniform state).
Usage: python t7_dense.py -> results/T7/T7_dense.json + .md"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t0_symbols as T0  # noqa: E402
import t6_f2_elim as T6  # noqa: E402
import t7_ops as O  # noqa: E402
import t7_symbols as T7S  # noqa: E402
import e28_weights as WTS  # noqa: E402

EH = T6.EH
E28 = os.path.dirname(HERE)
RES = os.path.join(E28, "results", "T7")
FORMS = ("F1", "F2", "F3/F1", "F3/F2")


def main():
    t00 = time.perf_counter()
    ws = WTS.WeightSet.from_env()
    N = 64
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    ph = np.cos(2 * np.pi * 2 * x)
    rows, jdiff = [], []
    for name, mach, amp in (("uniform rest", 0.0, 0.0), ("wave 1e-2 rest", 0.0, 1e-2),
                            ("wave 1e-2 Mach 0.3", 0.3, 1e-2), ("wave 1e-2 Mach 0.7", 0.7, 1e-2)):
        U = EH.cons(1 + amp * ph, mach + amp * ph, 0.6 + amp * ph)
        n = U.size
        Jm = np.zeros((n, n))
        for j in range(n):
            dv = np.zeros(n); dv[j] = 1e-6
            dv = dv.reshape(U.shape)
            Jm[:, j] = ((EH.f_euler(U + dv, dx, EH.linear5_left) - EH.f_euler(U - dv, dx, EH.linear5_left)) / 2e-6).ravel()
        rho, u, p = EH.prim(U)
        smax = float(np.max(np.abs(u) + np.sqrt(EH.GAM * p / rho)))
        Ba0 = O.LacA(U, dx / smax, dx, "F2", ws, w=0.0).sparse().toarray()
        jdiff.append({"state": name, "rel_diff_Ba_vs_dtJ": float(np.linalg.norm(Ba0 - (dx / smax) * Jm) / np.linalg.norm((dx / smax) * Jm))})
        for r_h in (0, 30):
            stm = T7S.Sym7(mach, r_h)
            kap0 = stm.kappa / stm.T ** 3 if r_h else 0.0
            Hm = np.zeros((n, n))
            if r_h:
                hj = EH.HeatJac(U, dx, kap0)
                for j in range(n):
                    dv = np.zeros(n); dv[j] = 1.0
                    Hm[:, j] = hj.apply(dv.reshape(U.shape)).ravel()
            I = np.eye(n)
            for cfl in (1, 4, 8, 16, 24, 32):
                dt = cfl * dx / smax
                X = dt * Hm
                E, W1, Wd = (WTS.polymat_asc(cs, X, I) for cs in (ws.E, ws.Wnp1, ws.Wd))
                A = E - dt * W1 @ Jm - dt * dt * Wd @ Jm @ (Jm + Hm)
                cfl_sym = dt * (stm.c + abs(stm.u)) / dx
                for cand in ("base", "a"):
                    stm.cand = cand
                    for f in FORMS:
                        kind = "F1" if f in ("F1", "F3/F1") else "F2"
                        w = 0.0 if f.startswith("F3") else None
                        if cand == "a":
                            Bd = O.LacA(U, dt, dx, kind, ws, kap0=kap0, w=w).sparse().toarray()
                        else:
                            Bd = T6.B_sparse(T6.build_lac(U, dt, dx, kind, ws, kap0=kap0, w=w)).toarray()
                        if f.startswith("F3"):
                            P = np.linalg.solve(E - W1 @ Bd - Wd @ Bd @ (X + Bd), A)
                        else:
                            mu = I - ws.a1 * Bd + ws.a2 * Bd @ Bd
                            P = np.linalg.solve(mu, np.linalg.solve(E, A))
                        ev = np.linalg.eigvals(P)
                        evs, _ = stm.eigs(cfl_sym, f)
                        rows.append({"state": name, "mach": mach, "r_h": r_h, "cfl": cfl, "cand": cand, "form": f,
                                     "dense_minre": float(ev.real.min()), "dense_n_neg": int(np.sum(ev.real < 0)),
                                     "dense_maxabs": float(np.abs(ev).max()), "sym_minre": float(evs.real.min()),
                                     "sym_maxabs": float(np.abs(evs).max())})
        print("dense", name, "done %.0f s" % (time.perf_counter() - t00), flush=True)
    out = {"doc": __doc__, "weights": ws.name, "rows": rows, "Ba_vs_dtJ": jdiff, "wall_s": time.perf_counter() - t00}
    json.dump(out, open(os.path.join(RES, "T7_dense.json"), "w"), indent=1)
    md = ["# T7 dense check (code/t7_dense.py), weights %s" % ws.name, "",
          "Analytic (a) at w = 0 (F2) vs dt x dense linear-weight J at dt = CFL-1: " +
          "; ".join("%s %.1e" % (d["state"], d["rel_diff_Ba_vs_dtJ"]) for d in jdiff), "",
          "| state | r_h | CFL | form | base dense (n<0) / symbol | (a) dense (n<0) / symbol |", "|---|---|---|---|---|---|"]
    key = {}
    for r in rows:
        key[(r["state"], r["r_h"], r["cfl"], r["form"], r["cand"])] = r
    for (s, rh, c, f, cd), r in key.items():
        if cd != "base":
            continue
        a = key[(s, rh, c, f, "a")]
        md.append("| %s | %g | %g | %s | %s (%d) / %s | %s (%d) / %s |" % (
            s, rh, c, f, T0.fmt(r["dense_minre"]), r["dense_n_neg"], T0.fmt(r["sym_minre"]),
            T0.fmt(a["dense_minre"]), a["dense_n_neg"], T0.fmt(a["sym_minre"])))
    open(os.path.join(RES, "T7_dense.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("done %.1f s" % out["wall_s"])


if __name__ == "__main__":
    main()
