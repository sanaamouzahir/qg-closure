"""E28 T8 item 3 (+ item 1 dense confirmation): dense min Re eig(M^-1 A) (3N x 3N, N = 64, real linear-weight J by FD
columns, E13 heat Jacobian, production chord with the WeightSet) for the F2(a) product variants:
  F2(a)            parent (T7 candidate (a), boost with u)
  F2(a)-absu       item 3 variant A: boost with |u|
  F2(a)-off_sc     item 3 variant B: boost off (u -> 0) in cells whose +-3 neighbourhood has a sign change of u
  F2(a)-ac         item 1: adiabatic c in the dissipation's eigenvalues
  F1(a)            reference: boost off everywhere
States (T7 probes): 'ripple' rho = 1, p = 0.6, u = 1e-2 cos (2 wavelengths); 'wave rest' 1e-2 wave at rest; 'wave M0.3'.
Heat r_h 30 (T0 kappa); dt = CFL dx / max(c+|u|), CFL {8, 16, 32}.  Usage: python t8_dense_probe.py -> results/T8/T8_dense_probe.json/.md"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import t6_f2_elim as T6, t7_ops as O, t8_ops as O8, t7_symbols as T7S, e28_weights as W, t0_symbols as T0  # noqa
EH = T6.EH
RES = os.path.join(os.path.dirname(HERE), "results", "T8"); os.makedirs(RES, exist_ok=True)
ws = W.WeightSet.from_env()
N = 64; dx = 1 / N; x = (np.arange(N) + 0.5) * dx; ph = np.cos(4 * np.pi * x); a = 1e-2
STATES = {"ripple": EH.cons(1 + 0 * ph, a * ph, 0.6 + 0 * ph), "wave rest": EH.cons(1 + a * ph, a * ph, 0.6 + a * ph),
          "wave M0.3": EH.cons(1 + a * ph, 0.3 + a * ph, 0.6 + a * ph)}
VARS = {"F2(a)": ("F2", {}), "F2(a)-absu": ("F2", {"boost": "absu"}), "F2(a)-off_sc": ("F2", {"boost": "off_sc"}),
        "F2(a)-ac": ("F2", {"diss_c": "c"}), "F1(a)": ("F1", {})}
rows = []
t0 = time.perf_counter()
for sn, U in STATES.items():
    n = U.size
    Jm = np.zeros((n, n))
    for j in range(n):
        dv = np.zeros(n); dv[j] = 1e-6; dv = dv.reshape(U.shape)
        Jm[:, j] = ((EH.f_euler(U + dv, dx, EH.linear5_left) - EH.f_euler(U - dv, dx, EH.linear5_left)) / 2e-6).ravel()
    mach = 0.3 if "M0.3" in sn else 0.0
    stm = T7S.Sym7(mach, 30); kap0 = stm.kappa / stm.T ** 3
    hj = EH.HeatJac(U, dx, kap0); Hm = np.zeros((n, n))
    for j in range(n):
        dv = np.zeros(n); dv[j] = 1.0; Hm[:, j] = hj.apply(dv.reshape(U.shape)).ravel()
    rho, u, p = EH.prim(U); smax = float(np.max(np.abs(u) + np.sqrt(EH.GAM * p / rho))); I = np.eye(n)
    for cfl in (8, 16, 32):
        dt = cfl * dx / smax; X = dt * Hm
        E, W1, Wd = (W.polymat_asc(cs, X, I) for cs in (ws.E, ws.Wnp1, ws.Wd))
        A = E - dt * W1 @ Jm - dt * dt * Wd @ Jm @ (Jm + Hm)
        stm.cand = "a"
        sym = float(stm.eigs(dt * (stm.c + abs(stm.u)) / dx, "F2")[0].real.min())
        for vn, (kind, kw) in VARS.items():
            Bd = O8.LacA8(U, dt, dx, kind, ws, kap0=kap0, **kw).sparse().toarray()
            mu = I - ws.a1 * Bd + ws.a2 * Bd @ Bd
            ev = np.linalg.eigvals(np.linalg.solve(mu, np.linalg.solve(E, A)))
            rows.append({"state": sn, "cfl": cfl, "form": vn, "minre": float(ev.real.min()), "n_neg": int(np.sum(ev.real < 0)),
                         "sym_F2a": sym})
    print(sn, "done %.0f s" % (time.perf_counter() - t0), flush=True)
json.dump({"doc": __doc__, "weights": ws.name, "rows": rows}, open(os.path.join(RES, "T8_dense_probe.json"), "w"), indent=1)
md = ["# T8 dense probe (code/t8_dense_probe.py), weights %s; r_h 30, N 64" % ws.name, "",
      "| state | CFL | symbol F2(a) | " + " | ".join(VARS) + " |", "|---|---|---|" + "---|" * len(VARS)]
for sn in STATES:
    for cfl in (8, 16, 32):
        rr = {r["form"]: r for r in rows if r["state"] == sn and r["cfl"] == cfl}
        md.append("| %s | %g | %s | " % (sn, cfl, T0.fmt(rr["F2(a)"]["sym_F2a"])) + " | ".join("%s (%d)" % (T0.fmt(rr[v]["minre"]), rr[v]["n_neg"]) for v in VARS) + " |")
open(os.path.join(RES, "T8_dense_probe.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
