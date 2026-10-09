"""E9 Part E-a: derivation checks and the factor solve with velocity in L (1D, CPU).
(1) sympy: uniform-state symbol of (I - g L_euler) in primitive variables; determinant and the exact scalar p equation.
(2) numeric: L_euler(u=0) == L_ac; L_euler spectrum on a uniform flow == i (u, u +- c) sigma6 / dx.
(3) block solve vs direct 3N x 3N: FGMRES preconditioned by the at-rest elimination, Mach {0.05, 0.3, 0.9},
    theta CFL_ac {1, 5, 20, 50}, uniform flow and heater profile with flow (heat off / symmetrised heat on).
(4) uniform-flow scalar p route: GMRES on S_p preconditioned by CG on its SPD part, + the advection inverse.
Cost model (3D, units of one frozen-kappa L_kappa application): L_euler = 5 (+1 with heat); one preconditioner call =
3 + (n_CG + 1)(2.3 [+1 heat]); FGMRES vector work ~0.5 per iteration."""
import json
import os

import numpy as np
import scipy.sparse.linalg as spla
import sympy as sy

import euler_lin as EL
from euler_lin import LA, EU

RES = os.path.join(EL.ewlib.B.E9, "results", "partE")
out = {"doc": __doc__}

# (1) symbolic
g, k, u, rho, c = sy.symbols("g k u rho c", positive=True)
Ap = sy.Matrix([[u, rho, 0], [0, u, 1 / rho], [0, rho * c ** 2, u]])
M = sy.eye(3) + g * k * Ap          # k = symbol of D (i * sigma6 / dx), kept formal
det = sy.factor(M.det())
target = sy.factor((1 + g * u * k) * ((1 + g * u * k) ** 2 - g ** 2 * c ** 2 * k ** 2))
rr, ru, rp = sy.symbols("r_rho r_u r_p")
sol = M.LUsolve(sy.Matrix([rr, ru, rp]))
p_expr = sy.simplify(sol[2] * ((1 + g * u * k) ** 2 - g ** 2 * c ** 2 * k ** 2) - ((1 + g * u * k) * rp - g * rho * c ** 2 * k * ru))
out["symbolic"] = {"det(I + g k A_prim)": str(det), "equals (1+guk)((1+guk)^2 - g^2c^2k^2)": bool(sy.simplify(det - target) == 0),
                   "scalar p equation exact (residual)": str(p_expr),
                   "S_p expanded": str(sy.expand((1 + g * u * k) ** 2 - g ** 2 * c ** 2 * k ** 2))}
print(out["symbolic"])

# (2) numeric operator checks
N = 128
dx = 1.0 / N
rng = np.random.default_rng(3)
x = (np.arange(N) + 0.5) * dx
T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
ph, rh = 6e-4 * np.ones(N), 6e-4 / (EU.RGAS * T)
bg0 = LA.Background(rh, 0 * rh, ph, dx)
v = rng.standard_normal((3, N))
e0 = EL.EulerLin(bg0)
out["L_euler(u=0) vs L_ac rel diff"] = float(np.linalg.norm(e0.L(v) - EL._Acoustic(bg0).L(v)) / np.linalg.norm(e0.L(v)))
Ma = 0.3
bgu = LA.Background(np.ones(N), Ma * np.ones(N), 0.6 * np.ones(N), dx)
eu = EL.EulerLin(bgu)
Lm = np.zeros((3 * N, 3 * N))
for j in range(3 * N):
    ee = np.zeros(3 * N); ee[j] = 1
    Lm[:, j] = eu.L(ee.reshape(3, N)).ravel()
lam = np.linalg.eigvals(Lm)
th = 2 * np.pi * np.fft.fftfreq(N)
s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
pred = np.sort(np.concatenate([-(Ma) * s6, -(Ma + 1) * s6, -(Ma - 1) * s6]) / dx)
out["L_euler uniform Mach 0.3: max |Re lambda| / max |lambda|"] = float(np.abs(lam.real).max() / np.abs(lam).max())
out["L_euler uniform Mach 0.3: max |Im lambda - predicted| * dx"] = float(np.max(np.abs(np.sort(lam.imag) - pred)) * dx)
print({k_: v_ for k_, v_ in out.items() if k_.startswith("L_euler")})


# (3) block solve
def cost(rec_gm, cg_total, n_pc, heat):
    per_L = 5.0 + (1.0 if heat else 0.0)
    return rec_gm * (per_L + 0.5) + n_pc * 3.0 + (cg_total + n_pc) * (2.3 + (1.0 if heat else 0.0))


rows = []
for kind in ("uniform", "heater"):
    for heat in ((None,) if kind == "uniform" else (None, "sym")):
        for Ma in (0.05, 0.3, 0.9):
            for N in (128, 256):
                dx = 1.0 / N
                x = (np.arange(N) + 0.5) * dx
                if kind == "uniform":
                    rho_, p_ = np.ones(N), 0.6 * np.ones(N)
                    kap = None
                else:
                    T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
                    p_ = 6e-4 * np.ones(N); rho_ = p_ / (EU.RGAS * T)
                    kap = (lambda T: 0.216 * T ** 3) if heat else None
                cl = np.sqrt(EU.GAM * p_ / rho_)
                u_ = Ma * cl.min() * np.ones(N)
                bg = LA.Background(rho_, u_, p_, dx, kap)
                el = EL.EulerLin(bg, heat)
                cmax = float(cl.max())
                for tc in (1.0, 5.0, 20.0, 50.0):
                    gg = tc * dx / cmax
                    r = rng.standard_normal((3, N))
                    Af = el.full_matrix(gg)
                    xd = spla.spsolve(Af, r.ravel()).reshape(3, N)
                    row = {"background": kind, "heat": heat or "none", "Mach": Ma, "N": N, "theta_CFL_ac": tc,
                           "convective theta CFL (max)": float(tc * np.abs(u_).max() / cmax)}
                    for tol, ptol, key in ((1e-3, 1e-3, "tol1e-3"), (1e-12, 1e-11, "tol1e-12")):
                        xe, info = el.factor_solve(r, gg, tol=tol, prec_tol=ptol)
                        row["gmres_its_" + key] = info["gmres_its"]
                        row["status_" + key] = info["gmres_status"]
                        row["pc_cg_total_" + key] = info["pc_cg_its_total"]
                        row["relerr_vs_direct_" + key] = float(np.linalg.norm(xe - xd) / np.linalg.norm(xd))
                        row["cost_Lkappa_units_" + key] = cost(info["gmres_its"], info["pc_cg_its_total"], info["n_pc"],
                                                               heat is not None)
                    # at-rest factor cost on the same g (reference): one elimination at tol 1e-3
                    _, i0 = el.pre.factor_solve(r, gg, tol=1e-3)
                    row["at_rest_factor_cost_units"] = 3.0 + (i0["cg_its"] + 1) * (2.3 + (1.0 if heat else 0.0))
                    rows.append(row)
                    print(kind, heat, Ma, N, tc, row["gmres_its_tol1e-3"], row["gmres_its_tol1e-12"],
                          "%.1e" % row["relerr_vs_direct_tol1e-12"], "cost %.0f vs at-rest %.0f" % (
                              row["cost_Lkappa_units_tol1e-3"], row["at_rest_factor_cost_units"]), flush=True)
out["block_solve"] = rows

# (4) scalar p route
sp_rows = []
for Ma in (0.05, 0.3, 0.9):
    for tc in (1.0, 5.0, 20.0, 50.0):
        sp_rows.append(EL.scalar_p_route(128, Ma, tc, rng))
        print("scalar p", sp_rows[-1], flush=True)
out["scalar_p_route_uniform"] = sp_rows
json.dump(out, open(os.path.join(RES, "partE_a_factor.json"), "w"), indent=1, default=str)
print("done")
