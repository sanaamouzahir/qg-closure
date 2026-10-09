"""E28 T7: backward error of mu(B)^-1 by the two shifts + partial fractions, candidate (a), every T7_elim state/CFL/kind/w
(independent of the dense reference solve, whose own backward error is also printed).  Written after the CONTRADICTION
of 2026-10-09 (see LOG): mu err 3e-10 vs dense on a cond-6 mu(B) was the dense LAPACK solve, not the elimination.
Usage: python t7_backerr.py -> results/T7/T7_backerr.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import t6_f2_elim as T6, t7_ops as O, e28_weights as W  # noqa
EH = T6.EH
ws = W.WeightSet.from_env(); r1, r2 = ws.mu_roots
rng = np.random.default_rng(11)
rows = []
for N in (64, 128):
    dx = 1.0 / N
    for sname, (U, rh) in T6.states(N, np.random.default_rng(20261009)).items():
        rho, u, p = EH.prim(U); smax = float(np.max(np.abs(u) + np.sqrt(EH.GAM * p / rho)))
        kap0 = 0.216 if rh is None else T6.kap0_for_rh(U, dx, rh)
        for cfl in (0.5, 2.0, 8.0, 16.0, 32.0):
            dt = cfl * dx / smax
            for kind in ("F1", "F2"):
                for wm in ("hc", "ad"):
                    co = O.LacA(U, dt, dx, kind, ws, kap0=kap0 if wm == "hc" else 0.0)
                    Bs = co.sparse(); Bd = Bs.toarray(); I = np.eye(3 * N)
                    q = rng.standard_normal((3, N))
                    sh = [O.ShiftF1A(co, r) for r in (r1, r2)] if kind == "F1" else [O.ShiftDirect(Bs, r) for r in (r1, r2)]
                    z = O.mu_inv(sh, q, ws, inner="direct") if kind == "F1" else O.mu_inv(sh, q, ws)
                    muB = I - ws.a1 * Bd + ws.a2 * (Bd @ Bd)
                    zd = np.linalg.solve(muB, q.ravel())
                    n = np.linalg.norm
                    rows.append({"N": N, "state": sname, "cfl": cfl, "kind": kind, "w": wm,
                                 "backerr_pf": float(n(muB @ z.ravel() - q.ravel()) / (n(muB, 2) * n(z) + n(q))),
                                 "backerr_dense": float(n(muB @ zd - q.ravel()) / (n(muB, 2) * n(zd) + n(q))),
                                 "resid_pf": float(n(muB @ z.ravel() - q.ravel()) / n(q))})
out = {"doc": __doc__, "weights": ws.name, "rows": rows,
       "max_backerr_pf": max(r["backerr_pf"] for r in rows), "max_backerr_dense": max(r["backerr_dense"] for r in rows),
       "max_resid_pf": max(r["resid_pf"] for r in rows)}
json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "T7", "T7_backerr.json"), "w"), indent=1)
print({k: v for k, v in out.items() if k.startswith("max")})
