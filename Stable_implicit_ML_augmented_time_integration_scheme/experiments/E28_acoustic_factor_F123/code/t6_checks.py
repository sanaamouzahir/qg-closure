"""E28 T6 (no runs): (1) partial fractions for mu^-1 to 1e-14 (scalar over a complex grid; dense matrices vs the direct
dense inverse of mu(B)); (2) the nabla_D symbol check (D6 inside L_ac vs i k, its modified wavenumber, and the flux-
derivative symbol in J; consequence for M^-1 A at grid scale).
Usage: python t6_checks.py -> results/T6/t6_checks.json + .md.  float64 / complex128."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
import t6_f2_elim as T6  # noqa: E402
import t0_symbols as T0  # noqa: E402
import e28_weights as WTS  # noqa: E402

EH, LA = T6.EH, T6.LA
E28 = os.path.dirname(HERE)
RES = os.path.join(E28, "results", "T6")
EPS = np.finfo(float).eps


def _mp_inv_mu(ws, z):
    """1/mu(z) in 40-digit arithmetic with the float coefficients a1, a2 taken exactly (the exact reference)."""
    import mpmath as mp
    mp.mp.dps = 40
    a1, a2 = mp.mpf(ws.a1), mp.mpf(ws.a2)
    out = np.empty(z.shape, complex)
    for i, zz in np.ndenumerate(z):
        w = mp.mpc(zz.real, zz.imag)
        out[i] = complex(1 / (1 - a1 * w + a2 * w * w))
    return out


def pf_scalar(ws):
    """PF (float roots) and the direct float 1/mu, both against the 40-digit reference.  kappa(z) = (1 + |a1 z| +
    |a2 z^2|)/|mu(z)| is the condition number of 1/mu w.r.t. its coefficients: near a root NO float formula can beat
    eps*kappa, so errors are also reported normalised by eps*kappa."""
    r1, r2 = ws.mu_roots
    out = {}
    grids = {"box |Re z|,|Im z| <= 5": (np.linspace(-5, 5, 161), np.linspace(-5, 5, 161)),
             "box <= 50": (np.linspace(-50, 50, 161), np.linspace(-50, 50, 161)),
             "strip |Re z| <= 1, |Im z| <= 60 (spectrum of B = dt L_ac, CFL <= 16)": (np.linspace(-1, 1, 21),
                                                                                      np.linspace(-60, 60, 1201)),
             "box <= 1000": (np.linspace(-1e3, 1e3, 81), np.linspace(-1e3, 1e3, 81))}
    for name, (xr, xi) in grids.items():
        z = xr[None, :] + 1j * xi[:, None]
        ref = _mp_inv_mu(ws, z)
        kap = (1 + np.abs(ws.a1 * z) + np.abs(ws.a2 * z * z)) / np.abs(ws.mu_of(z))
        e_pf = np.abs(ws.mu_inv_pf(z) - ref) / np.abs(ref)
        e_dir = np.abs(1.0 / ws.mu_of(z) - ref) / np.abs(ref)
        well = kap < 10
        out[name] = {"n": int(z.size), "pf_max_rel": float(e_pf.max()), "direct_max_rel": float(e_dir.max()),
                     "pf_max_rel_where_kappa<10": float(e_pf[well].max()) if well.any() else None,
                     "pf_max_over_eps_kappa": float((e_pf / (EPS * kap)).max()), "kappa_max": float(kap.max())}
    d = np.logspace(-6, -1, 11)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    z = np.concatenate([r + dd * np.exp(1j * ang) for r in (r1, r2) for dd in d])
    ref = _mp_inv_mu(ws, z)
    kap = (1 + np.abs(ws.a1 * z) + np.abs(ws.a2 * z * z)) / np.abs(ws.mu_of(z))
    e_pf = np.abs(ws.mu_inv_pf(z) - ref) / np.abs(ref)
    out["near the roots (distance 1e-6..1e-1)"] = {
        "n": int(z.size), "pf_max_rel": float(e_pf.max()),
        "direct_max_rel": float((np.abs(1 / ws.mu_of(z) - ref) / np.abs(ref)).max()),
        "pf_max_rel_where_kappa<10": None, "pf_max_over_eps_kappa": float((e_pf / (EPS * kap)).max()),
        "kappa_max": float(kap.max())}
    return out


def pf_dense_mp(ws):
    """Small dense problems (3N = 48, 96) against a 40-digit inverse of mu(B) (B rounded to float, then exact)."""
    import mpmath as mp
    mp.mp.dps = 40
    rng = np.random.default_rng(11)
    r1, r2 = ws.mu_roots
    rows = []
    for N in (16, 32):                       # N = 32 (3N = 96) limited to one state: the 40-digit inverse is slow
        dx = 1.0 / N
        sts = T6.states(N, rng)
        for sname in (("random_rest", "random_flow0.7", "random_rough") if N == 16 else ("random_flow0.7",)):
            U, rh = sts[sname]
            rho, u, p = EH.prim(U)
            smax = float(np.max(np.abs(u) + np.sqrt(EH.GAM * p / rho)))
            kap0 = T6.kap0_for_rh(U, dx, rh)
            for kind in ("F1", "F2"):
                for cfl in (0.5, 4.0, 16.0):
                    dt = cfl * dx / smax
                    co = T6.build_lac(U, dt, dx, kind, ws, kap0=kap0)
                    Bd = T6.B_sparse(co).toarray()
                    n = Bd.shape[0]
                    I = np.eye(n)
                    Bm = mp.matrix(Bd.tolist())
                    muM = mp.eye(n) - mp.mpf(ws.a1) * Bm + mp.mpf(ws.a2) * (Bm * Bm)
                    Zref = np.array((muM ** -1).tolist(), dtype=float)
                    X1 = np.linalg.solve(Bd - r1 * I, I.astype(complex))
                    X2 = np.linalg.solve(Bd - r2 * I, I.astype(complex))
                    Zpf = ((X1 - X2) / (ws.a2 * (r1 - r2))).real
                    Zc = np.imag(X1) / (ws.a2 * np.imag(r1))
                    muB = I - ws.a1 * Bd + ws.a2 * Bd @ Bd
                    Zdir = np.linalg.solve(muB, I)
                    nz = np.linalg.norm(Zref, 2)
                    rows.append({"N": N, "state": sname, "kind": kind, "cfl": cfl, "normB": float(np.linalg.norm(Bd, 2)),
                                 "cond_muB": float(np.linalg.cond(muB)),
                                 "pf_vs_exact": float(np.linalg.norm(Zpf - Zref, 2) / nz),
                                 "onesolve_vs_exact": float(np.linalg.norm(Zc - Zref, 2) / nz),
                                 "direct_vs_exact": float(np.linalg.norm(Zdir - Zref, 2) / nz)})
            print("pf mp N=%d %s done" % (N, sname), flush=True)
    return rows


def pf_dense(ws):
    rng = np.random.default_rng(7)
    r1, r2 = ws.mu_roots
    rows = []
    for N in (32, 64, 128):
        dx = 1.0 / N
        sts = T6.states(N, rng)
        for sname in ("random_rest", "random_flow0.7", "spot_mach0.3", "heater_rest"):
            U, rh = sts[sname]
            rho, u, p = EH.prim(U)
            smax = float(np.max(np.abs(u) + np.sqrt(EH.GAM * p / rho)))
            kap0 = 0.216 if rh is None else T6.kap0_for_rh(U, dx, rh)
            for kind in ("F1", "F2"):
                for cfl in (0.5, 2.0, 8.0, 16.0):
                    dt = cfl * dx / smax
                    co = T6.build_lac(U, dt, dx, kind, ws, kap0=kap0)
                    Bd = T6.B_sparse(co).toarray()
                    n = Bd.shape[0]
                    I = np.eye(n)
                    muB = I - ws.a1 * Bd + ws.a2 * Bd @ Bd
                    Zdir = np.linalg.solve(muB, I)
                    X1 = np.linalg.solve(Bd - r1 * I, I.astype(complex))
                    X2 = np.linalg.solve(Bd - r2 * I, I.astype(complex))
                    Zpf = (X1 - X2) / (ws.a2 * (r1 - r2))
                    Zc = np.imag(X1) / (ws.a2 * np.imag(r1))
                    nz = np.linalg.norm(Zdir, 2)
                    e_pf = np.linalg.norm(Zpf - Zdir, 2) / nz
                    e_c = np.linalg.norm(Zc - Zdir, 2) / nz
                    imag = np.max(np.abs(Zpf.imag)) / np.max(np.abs(Zdir))
                    bw = np.linalg.norm(muB @ Zpf.real - I, 2) / (np.linalg.norm(muB, 2) * np.linalg.norm(Zpf.real, 2))
                    bw_dir = np.linalg.norm(muB @ Zdir - I, 2) / (np.linalg.norm(muB, 2) * nz)
                    cond = float(np.linalg.cond(muB))
                    rows.append({"N": N, "state": sname, "kind": kind, "cfl": cfl, "normB": float(np.linalg.norm(Bd, 2)),
                                 "cond_muB": cond, "fwd_pf": float(e_pf), "fwd_conj": float(e_c),
                                 "imag_residue": float(imag), "backward_pf": float(bw), "backward_direct": float(bw_dir),
                                 "fwd_over_eps_cond": float(e_pf / (EPS * cond))})
        print("pf dense N=%d done" % N, flush=True)
    return rows


def nabla_check(ws):
    N = 64
    dx = 1.0 / N
    j = np.arange(N)
    out = {"D6_symbol": [], "J_parts": {}, "grid_scale": {}}
    ks = np.arange(1, N // 2 + 1)
    err = 0.0
    for k in ks:
        th = 2 * np.pi * k / N
        v = np.exp(1j * th * j)
        Dv = LA.D6(v, dx)
        sym = Dv[0] / v[0]
        err = max(err, abs(sym - 1j * T0.s6(th) / dx) / (T0.s6(1.0) / dx))
        if k in (1, 2, 4, 8, 11, 16, 21, 24, 28, 32):
            out["D6_symbol"].append({"theta_over_pi": float(th / np.pi), "theta": float(th), "s6": float(T0.s6(th)),
                                     "mod_wavenumber_rel_err": float(T0.s6(th) / th - 1.0), "d6": float(T0.d6(th))})
    out["D6_vs_i_s6_over_dx_max"] = float(err)
    th = np.linspace(0, np.pi, 200001)
    s = T0.s6(th)
    out["s6_max"] = float(s.max())
    out["theta_at_s6_max_over_pi"] = float(th[np.argmax(s)] / np.pi)
    pos = th > 0
    out["theta_1pct_over_pi"] = float(th[pos][np.argmax(np.abs(s[pos] / th[pos] - 1) > 0.01)] / np.pi)
    # J parts: the Hermitian-like split of the (FD of the real f) symbol at rest and at Mach 0.3, 0.7
    for mach in (0.0, 0.3, 0.7):
        st = T0.Sym(mach, 0)
        U = EH.cons(np.ones(N), st.u * np.ones(N), 0.6 * np.ones(N))
        n = U.size
        Jm = np.zeros((n, n))
        for jj in range(n):
            dv = np.zeros(n); dv[jj] = 1e-6
            dv = dv.reshape(U.shape)
            Jm[:, jj] = ((EH.f_euler(U + dv, dx, EH.linear5_left) - EH.f_euler(U - dv, dx, EH.linear5_left)) / 2e-6).ravel()
        thb = 2 * np.pi * ks / N
        off = (np.arange(N) + N // 2) % N - N // 2
        ph = np.exp(1j * thb[:, None] * off[None, :])
        S = np.zeros((thb.size, 3, 3), complex)
        for a in range(3):
            for b in range(3):
                S[:, a, b] = ph @ Jm[a * N, b * N:(b + 1) * N]
        # odd part in theta (dispersive) = (S(t) - S(-t))/2 = i Im(S) for a real stencil; even part = Re(S)
        disp = 1j * S.imag
        diss = S.real
        e_disp = np.max(np.abs(disp - (-(1j * T0.s6(thb) / dx)[:, None, None] * st.A[None]))) / np.max(np.abs(disp))
        e_diss = np.max(np.abs(diss - (-(T0.d6(thb) / dx)[:, None, None] * st.aA[None]))) / np.max(np.abs(diss))
        # L_ac (F2, w = 0) dispersive symbol = -(i s6/dx) Ahat = J's dispersive part exactly
        Ah = T6.ahat_cells(np.array([1.0]), np.array([st.u]), np.array([0.6]), np.array([0.0]), "F2")[0]
        e_lac = np.max(np.abs(-(1j * T0.s6(thb) / dx)[:, None, None] * Ah[None] - disp)) / np.max(np.abs(disp))
        out["J_parts"][str(mach)] = {"disp_vs_i_s6_A": float(e_disp), "diss_vs_d6_absA": float(e_diss),
                                     "Lac_F2_w0_vs_J_disp": float(e_lac)}
    # grid-scale consequence: at rest, r_h = 0, F1: M^-1 A has the scalar symbol mu(z)/mu(b) per acoustic eigenvalue,
    # b = -i s6 y, z = b - d6 y, y = CFL (|lambda| = c, dt = CFL dx/c); min over theta of Re
    th = np.linspace(1e-6, np.pi, 20001)
    gs = {}
    for cfl in (4, 8, 10, 12, 14, 16):
        b = -1j * T0.s6(th) * cfl
        z = b - T0.d6(th) * cfl
        rat = ws.mu_of(z) / ws.mu_of(b)
        k = np.argmin(rat.real)
        gs[str(cfl)] = {"min_re": float(rat.real[k]), "theta_over_pi": float(th[k] / np.pi),
                        "s6_there": float(T0.s6(th[k])), "d6_there": float(T0.d6(th[k])),
                        "re_mu_b_there": float(ws.mu_of(b[k]).real), "sym_F1_table": float(T0.Sym(0, 0).number(cfl, "F1")["minre"])}
    out["grid_scale"] = gs
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    ws = WTS.WeightSet.from_env()
    out = {"weights": ws.name, "mu_roots": [[r.real, r.imag] for r in ws.mu_roots], "a1": ws.a1, "a2": ws.a2}
    out["pf_scalar"] = pf_scalar(ws)
    print(json.dumps(out["pf_scalar"], indent=1), flush=True)
    out["pf_dense_mp"] = pf_dense_mp(ws)
    out["pf_dense"] = pf_dense(ws)
    out["nabla"] = nabla_check(ws)
    json.dump(out, open(os.path.join(RES, "t6_checks.json"), "w"), indent=1)
    md = ["# T6 checks: partial fractions and the nabla_D symbol (code/t6_checks.py; no runs)", "",
          "Weight set %s: mu(z) = 1 - %.16g z + %.16g z^2, roots %.16f +- %.16fi." % (
              ws.name, ws.a1, ws.a2, ws.mu_roots[0].real, ws.mu_roots[0].imag), "",
          "## 1a. Partial fractions, scalar: 1/mu(z) = [1/(z - r1) - 1/(z - r2)] / (a2 (r1 - r2)), vs a 40-digit reference",
          "", "kappa(z) = (1 + |a1 z| + |a2 z^2|)/|mu(z)| = condition number of 1/mu w.r.t. its coefficients (no float "
          "formula can beat eps*kappa near a root).", "",
          "| region | points | PF max rel err | direct float 1/mu max rel err | PF max where kappa < 10 | PF max / (eps kappa) | kappa max |",
          "|---|---|---|---|---|---|---|"]
    for k, v in out["pf_scalar"].items():
        md.append("| %s | %d | %.2e | %.2e | %s | %.2f | %.1e |" % (
            k, v["n"], v["pf_max_rel"], v["direct_max_rel"],
            "-" if v["pf_max_rel_where_kappa<10"] is None else "%.2e" % v["pf_max_rel_where_kappa<10"],
            v["pf_max_over_eps_kappa"], v["kappa_max"]))
    md += ["", "## 1b. Partial fractions on small dense matrices vs a 40-digit inverse of mu(B)", "",
           "| N | state | form | CFL | ||B|| | cond mu(B) | PF (two solves) | PF one-solve | direct float solve of mu(B) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in out["pf_dense_mp"]:
        md.append("| %d | %s | %s | %g | %.1f | %.1f | %.1e | %.1e | %.1e |" % (
            r["N"], r["state"], r["kind"], r["cfl"], r["normB"], r["cond_muB"], r["pf_vs_exact"], r["onesolve_vs_exact"],
            r["direct_vs_exact"]))
    md += ["", "Worst vs exact: PF %.2e, one-solve %.2e, direct float %.2e." % (
        max(r["pf_vs_exact"] for r in out["pf_dense_mp"]), max(r["onesolve_vs_exact"] for r in out["pf_dense_mp"]),
        max(r["direct_vs_exact"] for r in out["pf_dense_mp"])), ""]
    md += ["", "## 1c. Partial fractions on dense matrices: Z_pf = [(B - r1)^-1 - (B - r2)^-1]/(a2 (r1 - r2)) vs "
               "Z = mu(B)^-1 by direct dense solve (2-norm relative); also the one-solve form Im[(B - r1)^-1]/(a2 Im r1)", "",
           "B = dt L_ac from t6_f2_elim on states random smooth (rest / Mach 0.7), E13 spot (Mach 0.3), E13 heater; heat-"
           "consistent w (r_h 30; heater kap0 0.216); CFL (c+|u|) 0.5 / 2 / 8 / 16; N = 32 / 64 / 128.", "",
           "| N | state | form | CFL | ||B|| | cond mu(B) | fwd err pf | fwd err one-solve | imag residue | backward err pf / direct | fwd / (eps cond) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["pf_dense"]:
        md.append("| %d | %s | %s | %g | %.1f | %.1f | %.1e | %.1e | %.1e | %.1e / %.1e | %.2f |" % (
            r["N"], r["state"], r["kind"], r["cfl"], r["normB"], r["cond_muB"], r["fwd_pf"], r["fwd_conj"],
            r["imag_residue"], r["backward_pf"], r["backward_direct"], r["fwd_over_eps_cond"]))
    fw = [r["fwd_pf"] for r in out["pf_dense"]]
    md += ["", "Worst forward error %.2e; worst backward error (pf) %.2e; cells with forward error > 1e-14: %d of %d." % (
        max(fw), max(r["backward_pf"] for r in out["pf_dense"]), sum(f > 1e-14 for f in fw), len(fw)), ""]
    nb = out["nabla"]
    md += ["## 2. nabla_D symbol check", "",
           "D6 (lac1d.D6, the derivative inside L_ac) applied to Fourier modes vs i s6(theta)/dx: max error %.1e "
           "(relative to s6(1)/dx)." % nb["D6_vs_i_s6_over_dx_max"],
           "Modified wavenumber s6(theta) = (45 sin t - 9 sin 2t + sin 3t)/30: max %.4f at theta = %.3f pi; "
           "1 %% error reached at theta = %.3f pi; s6(pi) = 0 (the odd-even mode is invisible to D6)." % (
               nb["s6_max"], nb["theta_at_s6_max_over_pi"], nb["theta_1pct_over_pi"]), "",
           "| theta/pi | s6 | s6/theta - 1 | d6 (J's dissipation weight) |", "|---|---|---|---|"]
    for r in nb["D6_symbol"]:
        md.append("| %.4f | %.4f | %.2e | %.4f |" % (r["theta_over_pi"], r["s6"], r["mod_wavenumber_rel_err"], r["d6"]))
    md += ["", "Flux-derivative symbol of J (FD columns of the real 1D f, linear weights + HLLC), split into its "
               "dispersive (odd) and dissipative (even) parts:", "",
           "| Mach | dispersive part vs -(i s6/dx) A | dissipative part vs -(d6/dx)|A| | L_ac (F2, w = 0) vs J's dispersive part |",
           "|---|---|---|---|"]
    for m, v in nb["J_parts"].items():
        md.append("| %s | %.1e | %.1e | %.1e |" % (m, v["disp_vs_i_s6_A"], v["diss_vs_d6_absA"], v["Lac_F2_w0_vs_J_disp"]))
    md += ["", "Consequence at grid scale (at rest, r_h = 0, F1): per acoustic eigenvalue M^-1 A = mu(z)/mu(b), "
               "b = -i s6 CFL, z = b - d6 CFL; min over theta of Re:", "",
           "| CFL | min Re mu(z)/mu(b) | at theta/pi | s6 there | d6 there | Re mu(b) there | T0 table F1 |",
           "|---|---|---|---|---|---|---|"]
    for c, v in nb["grid_scale"].items():
        md.append("| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (c, v["min_re"], v["theta_over_pi"], v["s6_there"],
                                                                  v["d6_there"], v["re_mu_b_there"], v["sym_F1_table"]))
    open(os.path.join(RES, "t6_checks.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[-12:]))


if __name__ == "__main__":
    main()
