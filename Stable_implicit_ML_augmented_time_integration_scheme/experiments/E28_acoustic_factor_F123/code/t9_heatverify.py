"""E28 T9 first task: every heat-block path with COMPLEX heat factors (pe_pfloor: 2 complex pole pairs + 1 real pole,
factors (I - g_j L), g_j = dt / p_j) checked against the DENSE exact inverse, side by side with option B (real repeated
pole) at the same state and dt.

What is run (no march, no Krylov outer solve; one step object per cell, as T8's t8_heatblock.py):
  case    E28 1D states (N = 128, dx = 1/128, gamma 5/3, R 0.6, periodic), the state u_n = SSP-RK3 start over dt;
  dt      acoustic CFL (c+|u|) dt/dx in {2, 4, 8} (M = dt/h_RK3 in the table);
  L       the exact heat Jacobian at u_n (E13 HeatJac; acts on T(rho, m, E); only the E row is non-zero);
  dense   Ld = 3N x 3N matrix of L; factor F_j = I - g_j Ld; E(X) = prod_j F_j (checked against the E polynomial).
Checks (each one isolates one piece):
  C0  prod_j (I - g_j X) == E(X) (Horner on the weight set's E coefficients), relative Frobenius.
  C1  frozen-kappa E-row operator S_g = diag(D_cv) - g Lk (Lk = backward-difference of kf * 4th-order face gradient):
      its non-symmetry ||Lk - Lk^T|| / ||Lk|| (COCG assumes complex SYMMETRIC; Lk is symmetric only for uniform kf);
      the production cg_heat (Jacobi COCG: non-conjugated r^T z) at tol 1e-14 against a dense solve of S_g;
      and a plain Hermitian CG (conjugated inner products) as the INVALID control.
  C2  one factor, temperature form with an EXACT E-row solve (dense LU of I - g LEE): the block-triangular algebra
      (rho, m kept; dE = M_EE^-1 (r_E - e_T) + e_T) against the dense F_j^-1 r  -> must be round-off.
  C3  one factor, the paths actually used in the step: production 6c (e28_precond.Step28.factor_6c) and the
      temperature form TH (t8_heatblock.tform_factor), heat CG 1e-3 (production) and 1e-12, forward error vs dense.
  C4  the whole block (all factors in the weight set's pole order), same paths + the exact-E-row TH, against the dense
      E(X)^-1 v computed as the SEQUENCE of dense factor solves (well conditioned; the dense LU of E(X) itself is kept as
      a labelled comparison with its normwise backward error, since cond E(X) reaches 1e22 at heat 1000); ||Im z|| / ||Re z|| BEFORE the real part is taken (the library's heat_inv takes np.real at the end).
  C5  conjugate pair applied to a REAL vector: F(p)^-1 then F(conj p)^-1 (exact E-row TH, and the production-tol TH),
      ||Im|| / ||Re|| of the result (exact algebra: real).
Errors in the step's scaled norm (v = noise / w, error measured as ||(z - z_ref) w|| / ||z_ref w||), fixed seed.
Usage: python t9_heatverify.py -> results/T9/T9_heatverify.json/.md"""
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import e28_weights as EW  # noqa: E402
import t8_heatblock as HB  # noqa: E402

EH, LA = P.EH, P.LA
RES = os.path.join(os.path.dirname(HERE), "results", "T9")
PE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")


def rel(a, b, w):
    return float(np.linalg.norm((a - b) * w) / max(np.linalg.norm(b * w), 1e-300))


def imr(z):
    if not np.iscomplexobj(z):
        return 0.0
    return float(np.linalg.norm(z.imag) / max(np.linalg.norm(z.real), 1e-300))


def hermitian_cg(s, b, g, tol, maxit=3000):
    """INVALID control: plain (Hermitian) Jacobi-CG with conjugated inner products on the complex-symmetric S_g."""
    D, kf, dx = s.Dcv, s.kf, s.dx
    S = lambda y: D * y - g * LA.Lk(kf, y, dx)  # noqa: E731
    dS = D - g * s.dK
    y = np.zeros(b.shape, complex); r = b - S(y); z = r / dS; p = z.copy(); rz = np.vdot(r, z)
    bn = np.linalg.norm(b); k = 0
    while k < maxit and np.linalg.norm(r) > tol * bn and np.isfinite(np.linalg.norm(r)):
        q = S(p); al = rz / np.vdot(p, q); y = y + al * p; r = r - al * q; z = r / dS
        rz2 = np.vdot(r, z); p = z + (rz2 / rz) * p; rz = rz2; k += 1
    return y, k


def cell(ws, name, cfl, rng_seed=5):
    st = P.build_state(name)
    dt = P.dt_of_cfl(st, cfl)
    un1, un, _ = P.start_pair(st, dt)
    dx, k0 = st["dx"], st["kap0"]
    s = P.Step28(un, un1, P.f_lin(un, dx, k0), P.f_lin(un1, dx, k0), dt, dx, k0, ws)
    N = un.shape[1]; n = 3 * N; w = s.w
    Ld = s.Ldense(); X = dt * Ld; I = np.eye(n)
    gs = P.heat_factor_shifts(ws, dt)
    out = {"ws": ws.name, "state": name, "cfl": cfl, "dt": dt, "M": dt / st["h_rk3"], "x_heat": dt * st["lambda_heat_max"],
           "g": [[complex(g).real, complex(g).imag] for g in gs]}
    # C0
    Prod = I.copy()
    for g in gs:
        Prod = (I - g * Ld) @ Prod
    Ex = EW.polymat_asc(ws.E, X, I)
    out["C0_prod_vs_E"] = float(np.linalg.norm(Prod - Ex) / np.linalg.norm(Ex))
    out["condE"] = float(np.linalg.cond(Ex))
    # C1: frozen-kappa E-row operator
    Lk = LA.Lkmat(s.kf, N, dx).toarray()
    out["C1_Lk_nonsym"] = float(np.linalg.norm(Lk - Lk.T) / np.linalg.norm(Lk))
    rng = np.random.default_rng(rng_seed)
    b = rng.standard_normal(N)
    c1 = []
    for g in sorted(set(gs), key=lambda z: (complex(z).real, complex(z).imag)):
        Sd = np.diag(s.Dcv) - g * Lk
        yref = np.linalg.solve(Sd.astype(complex), b.astype(complex))
        s.cg_its.clear()
        y14 = s.cg_heat(b.astype(complex), g, 1e-14); it14 = s.cg_its[-1]
        y3 = s.cg_heat(b.astype(complex), g, 1e-3); it3 = s.cg_its[-1]
        yh, ith = hermitian_cg(s, b.astype(complex), g, 1e-14)
        nr = np.linalg.norm(yref)
        c1.append({"g": [complex(g).real, complex(g).imag], "cocg_its_1e-14": it14, "cocg_err_1e-14": float(np.linalg.norm(y14 - yref) / nr),
                   "cocg_its_1e-3": it3, "cocg_err_1e-3": float(np.linalg.norm(y3 - yref) / nr),
                   "hermCG_its": ith, "hermCG_err": float(np.linalg.norm(yh - yref) / nr) if np.all(np.isfinite(yh)) else None,
                   "condS": float(np.linalg.cond(Sd))})
    out["C1"] = c1
    # exact E-row operator (dense) for the exact-E-row temperature form
    LEEd = np.zeros((N, N))
    for j in range(N):
        e = np.zeros(N); e[j] = 1.0; LEEd[:, j] = s.hj.LEE(e)

    def th_exact(r, g):
        z = r.astype(complex).copy()
        eT = HB.e_T(s, z)
        z[2] = np.linalg.solve(np.eye(N) - g * LEEd, z[2] - eT) + eT
        return z
    v = rng.standard_normal(un.shape) / w
    # C2 / C3 per distinct factor
    c23 = []
    for g in gs:
        F = I - g * Ld
        zr = np.linalg.solve(F.astype(complex), v.ravel().astype(complex)).reshape(v.shape)
        row = {"g": [complex(g).real, complex(g).imag], "condF": float(np.linalg.cond(F))}
        row["C2_TH_exactErow"] = rel(th_exact(v, g), zr, w)
        for tol in (1e-3, 1e-12):
            row["C3_6c_%g" % tol] = rel(s.factor_6c(v.astype(complex), g, tol), zr, w)
            row["C3_TH_%g" % tol] = rel(HB.tform_factor(s, v.astype(complex), g, tol), zr, w)
        c23.append(row)
    out["C23"] = c23
    # C4 whole block
    # reference = the dense factor solves in sequence (each F_j has cond ~ x_heat; E(X) itself has cond ~ x^5, up to
    # 1e22 at heat 1000, where a dense LU of E(X) is NOT a usable forward reference: see the LOG CONTRADICTION entry)
    zs = v.ravel().astype(complex)
    for g in gs:
        zs = np.linalg.solve((I - g * Ld).astype(complex), zs)
    out["ref_seq_imag"] = imr(zs)
    zref = np.real(zs).reshape(v.shape)
    zLU = np.linalg.solve(Ex, v.ravel()).reshape(v.shape)
    bw = lambda z: float(np.linalg.norm(Ex @ z.ravel() - v.ravel()) / (np.linalg.norm(Ex, 2) * np.linalg.norm(z) + np.linalg.norm(v)))  # noqa: E731
    out["bw_seq"], out["bw_denseLU"] = bw(zref), bw(zLU)
    out["denseLU_vs_seq"] = rel(zLU, zref, w)
    c4 = {}
    paths = {"TH_exactErow": lambda z, g: th_exact(z, g)}
    for tol in (1e-3, 1e-12):
        paths["6c_%g" % tol] = (lambda tl: (lambda z, g: s.factor_6c(z, g, tl)))(tol)
        paths["TH_%g" % tol] = (lambda tl: (lambda z, g: HB.tform_factor(s, z, g, tl)))(tol)
    for lab, fn in paths.items():
        z = v.astype(complex)
        s.cg_its.clear()
        t0 = time.perf_counter()
        for g in gs:
            z = fn(z, g)
        c4[lab] = {"err_complex": rel(z, zref, w), "err_real": rel(np.real(z), zref, w), "imag_ratio": imr(z),
                   "cg_its_total": int(sum(s.cg_its)), "wall_s": time.perf_counter() - t0}
    out["C4"] = c4
    # C5 conjugate pairs on a real vector
    c5 = []
    if ws.poles is not None:
        ps = list(ws.poles)
        for i, p in enumerate(ps):
            if p.imag > 0:
                g1, g2 = dt / p, dt / np.conj(p)
                za = th_exact(th_exact(v, g1), g2); zb = th_exact(th_exact(v, g2), g1)
                zt = HB.tform_factor(s, HB.tform_factor(s, v.astype(complex), g1, 1e-3), g2, 1e-3)
                F12 = (I - g1 * Ld) @ (I - g2 * Ld)
                out_pair = {"pole": [p.real, p.imag], "imag_exact_pq": imr(za), "imag_exact_qp": imr(zb),
                            "order_diff": rel(za, zb, w), "imag_TH_1e-3": imr(zt),
                            "pair_matrix_imag": float(np.linalg.norm(F12.imag) / np.linalg.norm(F12.real)) if np.iscomplexobj(F12) else 0.0}
                c5.append(out_pair)
    out["C5"] = c5
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    sets = [EW.WeightSet.from_json(PE), EW.WeightSet.option_b()]
    print("pe_pfloor check:", json.dumps(sets[0].check())[:400], flush=True)
    rows = []
    for name in ("wave_rest_h30", "wave_m03_h30", "spot_rest_h30", "spot_m03_h30", "wave_rest_h1000"):
        for cfl in (2, 4, 8):
            for ws in sets:
                r = cell(ws, name, cfl)
                rows.append(r)
                print(ws.name, name, cfl, "C0 %.1e C2max %.1e C4 %s" % (r["C0_prod_vs_E"], max(x["C2_TH_exactErow"] for x in r["C23"]),
                      {k: "%.1e/%.1e" % (v["err_real"], v["imag_ratio"]) for k, v in r["C4"].items()}), flush=True)
    doc = {"doc": __doc__, "weights": [ws.name for ws in sets], "pe_pfloor_check": sets[0].check(), "rows": rows,
           "stamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(doc, open(os.path.join(RES, "T9_heatverify.json"), "w"), indent=1, default=str)
    md = ["# T9 heat-block verification with complex heat factors (code/t9_heatverify.py)", "",
          "Forward errors in the step's scaled norm, against the dense exact inverse. pe = pe_pfloor (complex poles), B = option B (real).", "",
          "## C0 / C2 / C4: whole block E(X)^-1 v (error after the real part is taken; imag ratio before)", "",
          "| state | CFL | M | ws | cond E(X) | backward err: seq ref / dense LU of E(X) | dense LU vs seq | C0 prod vs E | C2 TH exact E-row (max over factors) | TH exact E-row block | TH CG 1e-12 | TH CG 1e-3 | 6c CG 1e-12 | 6c CG 1e-3 | imag ratio TH 1e-3 | imag ratio 6c 1e-3 | CG its TH 1e-3 / 6c 1e-3 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["C4"]
        md.append("| %s | %g | %.0f | %s | %.1e | %.1e / %.1e | %.1e | %.1e | %.1e | %.1e | %.1e | %.1e | %.1e | %.1e | %.1e | %.1e | %d / %d |" % (
            r["state"], r["cfl"], r["M"], "pe" if r["ws"] == "pe_pfloor" else "B", r["condE"], r["bw_seq"], r["bw_denseLU"], r["denseLU_vs_seq"], r["C0_prod_vs_E"],
            max(x["C2_TH_exactErow"] for x in r["C23"]), c["TH_exactErow"]["err_real"], c["TH_1e-12"]["err_real"],
            c["TH_0.001"]["err_real"], c["6c_1e-12"]["err_real"], c["6c_0.001"]["err_real"], c["TH_0.001"]["imag_ratio"],
            c["6c_0.001"]["imag_ratio"], c["TH_0.001"]["cg_its_total"], c["6c_0.001"]["cg_its_total"]))
    md += ["", "## C1: E-row COCG (production cg_heat) vs dense solve of diag(D_cv) - g Lk; Hermitian CG = invalid control", "",
           "| state | CFL | ws | Lk non-symmetry | g | cond S_g | COCG its / err at 1e-14 | COCG its / err at 1e-3 | Hermitian CG its / err |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for c in r["C1"]:
            md.append("| %s | %g | %s | %.1e | %.3g%+.3gi | %.1e | %d / %.1e | %d / %.1e | %d / %s |" % (
                r["state"], r["cfl"], "pe" if r["ws"] == "pe_pfloor" else "B", r["C1_Lk_nonsym"], c["g"][0], c["g"][1], c["condS"],
                c["cocg_its_1e-14"], c["cocg_err_1e-14"], c["cocg_its_1e-3"], c["cocg_err_1e-3"], c["hermCG_its"],
                "%.1e" % c["hermCG_err"] if c["hermCG_err"] is not None else "non-finite"))
    md += ["", "## C3: one factor, paths used in the step (pe_pfloor rows only)", "",
           "| state | CFL | g | cond F | TH exact E-row | TH 1e-12 | TH 1e-3 | 6c 1e-12 | 6c 1e-3 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["ws"] != "pe_pfloor":
            continue
        for c in r["C23"]:
            md.append("| %s | %g | %.3g%+.3gi | %.1e | %.1e | %.1e | %.1e | %.1e | %.1e |" % (
                r["state"], r["cfl"], c["g"][0], c["g"][1], c["condF"], c["C2_TH_exactErow"], c["C3_TH_1e-12"], c["C3_TH_0.001"],
                c["C3_6c_1e-12"], c["C3_6c_0.001"]))
    md += ["", "## C5: conjugate pair on a real vector (pe_pfloor)", "",
           "| state | CFL | pole | imag ratio exact (p then conj p) | (conj p then p) | order difference | imag ratio TH CG 1e-3 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        for c in r["C5"]:
            md.append("| %s | %g | %.3f%+.3fi | %.1e | %.1e | %.1e | %.1e |" % (r["state"], r["cfl"], c["pole"][0], c["pole"][1],
                                                                          c["imag_exact_pq"], c["imag_exact_qp"], c["order_diff"], c["imag_TH_1e-3"]))
    open(os.path.join(RES, "T9_heatverify.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
