"""E-a factor solve with the Galilean-split preconditioner (uniform flow and heater profile with flow, heat off),
vs direct.  Cost model per FGMRES iteration (3D, L_kappa units): L_euler 5 + vector 0.5; per preconditioner call:
advection line solves 5 components x 3 sweeps ~ 3 units (assumed: one banded line solve per component and axis ~ 0.2),
acoustic CG (n_CG + 1) x 2.3, transforms 1."""
import json, os
import numpy as np
import scipy.sparse.linalg as spla
import euler_lin as EL
from euler_lin import LA, EU
RES = os.path.join(EL.ewlib.B.E9, "results", "partE")
rng = np.random.default_rng(5)
rows = []
for kind in ("uniform", "heater"):
    for Ma in (0.05, 0.3, 0.9):
        for N in (128, 256):
            dx = 1.0 / N; x = (np.arange(N) + 0.5) * dx
            if kind == "uniform":
                rho_, p_ = np.ones(N), 0.6 * np.ones(N)
            else:
                T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2); p_ = 6e-4 * np.ones(N); rho_ = p_ / (EU.RGAS * T)
            cl = np.sqrt(EU.GAM * p_ / rho_)
            u_ = Ma * cl.min() * np.ones(N)
            el = EL.EulerLinSplit(LA.Background(rho_, u_, p_, dx))
            cmax = float(cl.max())
            for tc in (1.0, 5.0, 20.0, 50.0):
                g = tc * dx / cmax
                r = rng.standard_normal((3, N))
                xd = spla.spsolve(el.full_matrix(g), r.ravel()).reshape(3, N)
                row = {"background": kind, "Mach": Ma, "N": N, "theta_CFL_ac": tc}
                for tol, pt, key in ((1e-3, 1e-3, "tol1e-3"), (1e-12, 1e-11, "tol1e-12")):
                    xe, info = el.factor_solve(r, g, tol=tol, prec_tol=pt)
                    row["gmres_its_" + key] = info["gmres_its"]; row["status_" + key] = info["gmres_status"]
                    row["relerr_vs_direct_" + key] = float(np.linalg.norm(xe - xd) / np.linalg.norm(xd))
                    row["pc_cg_total_" + key] = info["pc_cg_its_total"]
                    row["cost_units_" + key] = info["gmres_its"] * 5.5 + info["n_pc"] * (3.0 + 1.0) + \
                        (info["pc_cg_its_total"] + info["n_pc"]) * 2.3
                rows.append(row)
                print(kind, Ma, N, tc, row["gmres_its_tol1e-3"], row["gmres_its_tol1e-12"],
                      "%.1e" % row["relerr_vs_direct_tol1e-12"], "cost %.0f" % row["cost_units_tol1e-3"], flush=True)
json.dump({"doc": __doc__, "rows": rows}, open(os.path.join(RES, "partE_a_factor_split.json"), "w"), indent=1, default=str)
