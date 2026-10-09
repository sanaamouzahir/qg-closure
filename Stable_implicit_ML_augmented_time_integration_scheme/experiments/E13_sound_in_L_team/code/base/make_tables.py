"""Builds the markdown tables of the parts B/C report from the result JSONs (results/partBC/*.json) -> tables.md."""
import json
import os

import bc_common as B

R = B.RES
L = []


def J(n):
    p = os.path.join(R, n)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=4):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4):
        return "%.2e" % x
    return ("%." + str(d) + "g") % x


b = J("partB_results.json")
L.append("## B1 expected vs computed\n\n| quantity | y | expected | computed | relative difference |\n|---|---|---|---|---|")
for r in b["B1"]["absR_table"]:
    L.append("| abs R(iy) | %g | %s | %s | %s |" % (r["y"], r["expected"], f(r["computed"]), f(r["rel_diff"], 2)))
for r in b["B1"]["W_imag_axis_expected_table"]:
    nm = {"Wnp1": "abs W_{n+1}(iy)", "Wd": "abs W_d(iy)"}[r["weight"]]
    L.append("| %s | %g | %s | %s | %s |" % (nm, r["y"], r["expected"], f(r["computed"]), f(r["rel_diff"], 2)))
L.append("\n## B1 weight scans (sup over y in [0, 200], value at y = 1, 5, 10, 50, 200; decay after peak)\n")
L.append("| shift d | weight | sup | y at sup | y=1 | y=5 | y=10 | y=50 | y=200 | monotone decay after peak |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for dk, ent in b["B1"]["W_scans"].items():
    for k, e in ent.items():
        a = e["at_y"]
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            dk, k, f(e["sup"]), f(e["y_at_sup"]), f(a["1.0"]), f(a["5.0"]), f(a["10.0"]), f(a["50.0"]),
            f(a["200.0"]), f(e["monotone_decay_after_peak"])))
h = J("partB_halves.json")
L.append("\n## B2/B3 by half-plane of z_N (union of linear and log grids)\n")
L.append("| z_N set | max rho | fraction rho>1 | min Schur-Cohn m1 | min Schur-Cohn m2 (away from origin) | min abs a | "
         "fraction abs a<1 | min Re mu | where (x_h, y_ac, z_N) of min Re mu |")
L.append("|---|---|---|---|---|---|---|---|---|")
for k, v in h.items():
    w = v["min_Re_mu"]
    L.append("| %s | %s | %s | %s | %s | %s | %s | %s | (%g, %.3g, %s) |" % (
        k, f(v["max_rho"]["value"]), f(v["frac_rho_gt_1"]), f(v["min_SC_m1_away"]["value"]),
        f(v["min_SC_m2_away"]["value"]), f(v["min_abs_a"]["value"]), f(v["frac_abs_a_lt_1"]), f(w["value"]),
        w["x_h"], w["y_ac"], w["zN"]))
rg = J("partB_region.json")
L.append("\n## rho > 1 region (opposite-sign half), x_h = 0\n")
L.append("| y_ac | smallest abs z_N with rho>1 (imag axis) | (sector) | rho at z_N = -0.3 i y_ac | rho at z_N = -i | "
         "rho at z_N = -2i |\n|---|---|---|---|---|---|")
for t in rg["table_xh0"]:
    L.append("| %g | %s | %s | %s | %s | %s |" % (t["y_ac"], f(t["scrit_imag_axis"]), f(t["scrit_sector"]),
                                                  f(t["rho_at_zN=-0.3y_i (Mach 0.3 Doppler)"], 6),
                                                  f(t["rho_at_zN=-1i"], 6), f(t["rho_at_zN=-2i"], 6)))
L.append("\nrho > 1 occurs (|z_N| <= 3) only for x_h > -2: per x_h: " + "; ".join(
    "x_h=%s: %s" % (k, ("y_ac in %s, min |z_N| %s" % (v["y_range_unstable"], v["min_scrit"])) if v[
        "y_range_unstable"] else "none") for k, v in rg["summary"].items()))
wn = J("partB_wenoN.json")
L.append("\n## Sound-wave locus with WENO5 dissipation left in N (z_L = -i sigma6 C, z_N = -Re G C)\n")
L.append("First acoustic CFL with Re mu <= 0: %s; first with rho > 1: %s\n" % (wn["first_CFL_ac_with_Re_mu_le_0"],
                                                                        wn["first_CFL_ac_with_rho_gt_1"]))
L.append("| CFL_ac | min Re mu | cells/wavelength at min | z_L there | z_N there | min abs a | max rho |\n"
         "|---|---|---|---|---|---|---|")
for t in wn["table"]:
    L.append("| %s | %s | %s | %si | %s | %s | %s |" % (f(t["CFL_ac"]), f(t["min_Re_mu"]), f(t["n_at_min"]),
                                                     f(t["zL_at_min"]), f(t["zN_at_min"]), f(t["min_abs_a"]),
                                                     f(t["max_rho"])))

c = J("partC_C1_C2_C3_C5.json")
L.append("\n## C2 dispersion (frequency x dx / c of the right-going sound wave)\n")
L.append("| n | sigma6 (L_ac) | 5th-order upwind Im (stencil) | 1D f, linear weights, Im | 1D f, WENO5-Z, Im | "
         "WENO5-Z Im / sigma6 - 1 | 5th-order upwind Re | WENO5-Z Re | 2nd-order / sigma6 - 1 |")
L.append("|---|---|---|---|---|---|---|---|---|")
for r in c["C2"]["rows"]:
    L.append("| %d | %.6f | %.6f | %.6f | %.6f | %s | %s | %s | %s |" % (
        r["n"], r["sigma6"], r["upwind5_Im"], r["f1d_linearweights_Im"], r["f1d_wenoz_Im"],
        f(r["wenoz_Im_over_sigma6_minus_1"], 3), f(r["upwind5_Re"], 3), f(r["f1d_wenoz_Re"], 3),
        f(r["2nd_order_mismatch_rel"], 3)))
L.append("\nmax |Im upwind5 - sigma6| = %s; max |Im (1D f, linear weights) - sigma6| = %s; max |Im (1D f, WENO5-Z) - "
         "sigma6| = %s" % (f(c["C2"]["max_abs_upwind5_Im_minus_sigma6"]), f(c["C2"]["max_abs_f1d_linear_Im_minus_sigma6"]),
                           f(c["C2"]["max_abs_f1d_wenoz_Im_minus_sigma6"])))
L.append("\n## C3 elimination + Jacobi-CG vs direct 3N x 3N solve\n")
L.append("| background | heat term | N | theta CFL_ac | CG its (tol 1e-3) | CG its (tol 1e-14) | rel. error vs direct "
         "(tol 1e-14) | S symmetry error | min eig of sym. part of S | max energy-norm amplification | "
         "checkerboard dE: solution - rhs |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for r in c["C3"]["rows"]:
    if r["heat"] == "prod":
        continue
    L.append("| %s | %s | %d | %g | %d | %d | %s | %s | %s | %s | %s |" % (
        r["background"], {"none": "none", "sym": "frozen kappa, symmetrised"}[r["heat"]], r["N"], r["theta_CFL_ac"],
        r["cg_its_tau1e-3"], r["cg_its_tau1e-14"], f(r["relerr_vs_direct_tau1e-14"]), f(r["S_sym_err_rel"]),
        f(r["S_symmetric_part_min_eig"]), f(r["max_W_amplification"]), f(r["checkerE_solution_minus_rhs_rel"])))
L.append("\n### production-form heat term K(dE / rho c_v) inside the scalar equation\n")
L.append("| background | N | theta CFL_ac | elimination (direct scalar) vs full direct | S symmetry error | min eig of "
         "sym. part | min Re eig S | CG its (tol 1e-3) | CG rel. error vs direct (tol 1e-14) |\n"
         "|---|---|---|---|---|---|---|---|---|")
for r in c["C3"]["rows"]:
    if r["heat"] != "prod":
        continue
    L.append("| %s | %d | %g | %s | %s | %s | %s | %s | %s |" % (
        r["background"], r["N"], r["theta_CFL_ac"], f(r["elim_direct_vs_full_direct_relerr"]), f(r["S_sym_err_rel"]),
        f(r["S_symmetric_part_min_eig"]), f(r.get("S_min_Re_eig")), r["cg_its_tau1e-3"],
        f(r["relerr_vs_direct_tau1e-14"])))
L.append("\n### symmetrised factor as preconditioner for the production-form factor (heater profile)\n")
L.append("| N | theta CFL_ac | GMRES its to 1e-10 | max abs(eig - 1) | min Re eig |\n|---|---|---|---|---|")
for r in c["C3"]["sym_factor_as_preconditioner_for_prod"]:
    L.append("| %d | %g | %d | %s | %s |" % (r["N"], r["theta_CFL_ac"], r["gmres_its_to_1e-10"],
                                             f(r["max_abs_eig_minus_1"]), f(r["min_Re_eig"])))
L.append("\nnull space of the acoustic part -(gamma-1) D h D (N = 64): " + "; ".join(
    "%s: %d null vectors, checkerboard residual %s, constant residual %s, symmetry error %s" % (
        k, v["n_null"], f(v["checker_in_null_residual"]), f(v["constant_in_null_residual"]), f(v["sym_err"]))
    for k, v in c["C3"]["null_space_of_-(g-1)DhD"].items()))
L.append("\nC1 discrete spectrum: " + json.dumps(c["C1"]["discrete_spectrum"]))
L.append("\nC5 1D timing ratios: " + json.dumps(c["C5"]["timing_1D_numpy_N4096_s"]))

for fn in ("partC4_results.json", "partC4b_results.json"):
    c4 = J(fn)
    if not c4:
        continue
    for name, rows in c4["runs"].items():
        L.append("\n## C4 %s\n" % name)
        L.append("| y | CFL_ac | status | steps | amp. ratio (mean, steps 6-20) | abs R(iy) | ratio/absR - 1 | "
                 "linear prediction (companion) | companion spectral radius | total growth | inner its/pass mean (max) | "
                 "passes mean (max) | capped steps | CG its/factor |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            rat = r["ratios"]
            bad = [i for i, q in enumerate(rat) if not (q == q) or q == 0.0]
            if r["status"] == "ok" and bad:
                r["status"] = "nonfinite residual at step %d (detected post hoc)" % (bad[0] + 1)
                fin = [q for q in rat[5:bad[0]]]
                r["ratio_mean_steps6-20"] = sum(fin) / len(fin) if fin else None
                r["ratio_vs_absR_rel_mean"] = (r["ratio_mean_steps6-20"] / r["absR_iy"] - 1) if fin else None
                r["amp_growth_total"] = None
                r["steps_done"] = bad[0]
            L.append("| %g | %.3g | %s | %d | %s | %s | %s | %s | %s | %s | %s (%s) | %s (%s) | %d | %s |" % (
                r["y"], r["CFL_ac"], r["status"], r["steps_done"], f(r["ratio_mean_steps6-20"], 5), f(r["absR_iy"], 5),
                f(r["ratio_vs_absR_rel_mean"], 2), f(r["pred_companion_ratio_mean_steps6-20"], 5),
                f(r["companion_spectral_radius"], 5), f(r["amp_growth_total"], 3), f(r["inner_its_per_pass_mean"], 3),
                r["inner_its_per_pass_max"], f(r["passes_mean"], 3), r["passes_max"], r["capped_steps"],
                f(r["cg_its_mean_per_factor"], 3)))
c4c = J("partC4c_results.json")
if c4c:
    for name, rows in c4c["runs"].items():
        L.append("\n## C4 %s, Mach 0.3\n" % name)
        L.append("| convective CFL | acoustic CFL | status | steps | inner its/pass mean (max) | passes mean | capped | "
                 "rho error vs exact | max abs(p - p0)/p0 | inner its per step |\n|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            L.append("| %g | %.3g | %s | %d | %s (%d) | %s | %d | %s | %s | %s |" % (
                r["CFL_conv"], r["CFL_ac"], r["status"], r["steps_done"], f(r["inner_its_per_pass_mean"], 3),
                r["inner_its_per_pass_max"], f(r["passes_mean"], 3), r["capped_steps"],
                f(r["rho_err_rel_L2_vs_exact"]), f(r["max_abs_p_minus_p0_over_p0"]), r["inner_its_per_step"]))
open(os.path.join(R, "tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
