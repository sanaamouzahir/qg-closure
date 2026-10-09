"""E9 Part C1, C2, C3, C5 (CPU, numpy/scipy/sympy).
C1  derivation check: symbolic (sympy) Euler flux Jacobian at zero velocity == L_ac; propagation speed; numeric
    spectrum of the discrete L_ac (uniform: +-i c sigma6/dx exactly; heater profile: purely imaginary).
C2  dispersion: sigma6 (L_ac) vs the WENO5 linear symbol computed independently (5th-order upwind stencil Fourier
    symbol) and measured from the 1D WENO5-Z/HLLC f (euler1d, a declared mirror of the lane's flux) on a smooth sound
    wave of amplitude 1e-4, n = 3..32.  Also the 2nd-order central symbol (not used) for reference.
C3  elimination + Jacobi-CG vs a direct sparse solve of the full 3N x 3N system; CG iterations vs theta*CFL_ac;
    checkerboard mode; SPD checks; heat (energy-row frozen-kappa) term included.
C5  cost model of one factor solve in units of L_kappa applications + a 1D timing ratio."""
import time

import numpy as np
import scipy.sparse.linalg as spla
import sympy as sy

import bc_common as B
import euler1d as EU
import lac1d as LA

out = {"provenance_sha256": B.PROV, "slope": "FD (c = 1e-7), production; mirrored in C4",
       "flux_deviation": EU.__doc__}

# ======================================================================= C1
g_, rho_, m_, E_, h_ = sy.symbols("gamma rho m E h", positive=True)
p_ = (g_ - 1) * (E_ - m_ ** 2 / (2 * rho_))
F = sy.Matrix([m_, m_ ** 2 / rho_ + p_, (E_ + p_) * m_ / rho_])
A = F.jacobian(sy.Matrix([rho_, m_, E_])).subs(m_, 0)
A = sy.simplify(A)
hsym = sy.simplify(((E_ + p_) / rho_).subs(m_, 0))
Lac_sym = sy.Matrix([[0, 1, 0], [0, 0, g_ - 1], [0, hsym, 0]])
ev = A.eigenvals()
c2_from_ev = sy.simplify(max(ev.keys(), key=lambda e: sy.default_sort_key(e)) ** 2)
pE = sy.symbols("p", positive=True)
h_of_p = g_ * pE / ((g_ - 1) * rho_)
c1 = {"jacobian_at_m0": str(A), "expected_Lac_matrix": str(Lac_sym),
      "jacobian_equals_Lac": bool(sy.simplify(A - Lac_sym) == sy.zeros(3, 3)),
      "eigenvalues": [str(k) for k in ev.keys()],
      "c2_equals_(gamma-1)h": bool(sy.simplify(c2_from_ev - (g_ - 1) * hsym) == 0),
      "(gamma-1)h_with_h=gamma p/((gamma-1) rho) equals gamma p/rho": bool(sy.simplify((g_ - 1) * h_of_p
                                                                                       - g_ * pE / rho_) == 0)}
# 3D, uniform h, Fourier: d2/dt2 m = (gamma-1) grad(div(h m)) -> -(gamma-1) h k (k.m): longitudinal speed^2 (gamma-1)h
kx, ky, kz = sy.symbols("k_x k_y k_z", real=True)
k = sy.Matrix([kx, ky, kz])
M3 = -(g_ - 1) * h_ * (k * k.T)
evs3 = M3.eigenvals()
c1["3D_wave_operator_eigs"] = [str(sy.simplify(e)) for e in evs3]
c1["3D_longitudinal_speed2_is_(gamma-1)h"] = any(sy.simplify(e + (g_ - 1) * h_ * (kx ** 2 + ky ** 2 + kz ** 2)) == 0
                                                 for e in evs3)
# numeric spectrum of the discrete operator
num = {}
for name, prof in (("uniform", "u"), ("heater", "h")):
    N = 128
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    if prof == "u":
        rho = np.ones(N); p = 0.6 * np.ones(N)
    else:
        T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
        p = 6e-4 * np.ones(N); rho = p / (EU.RGAS * T)
    bg = LA.Background(rho, 0 * rho, p, dx)
    ac = LA.Acoustic(bg)
    Lm = np.zeros((3 * N, 3 * N))
    for j in range(3 * N):
        e = np.zeros(3 * N); e[j] = 1.0
        Lm[:, j] = ac.L(e.reshape(3, N)).ravel()
    lam = np.linalg.eigvals(Lm)
    ent = {"max_abs_Re_lambda_over_max_abs_lambda": float(np.max(np.abs(lam.real)) / np.max(np.abs(lam))),
           "max_abs_Im_lambda_times_dx_over_cmax": float(np.max(np.abs(lam.imag)) * dx / np.sqrt(bg.c2.max()))}
    if prof == "u":
        th = 2 * np.pi * np.fft.fftfreq(N) * 1.0
        sig = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
        pred = np.sort(np.concatenate([sig, -sig, np.zeros(N)]) / dx)    # + N entropy zeros (drho row)
        got = np.sort(lam.imag)
        ent["max_err_vs_pm_i_c_sigma6_over_dx"] = float(np.max(np.abs(got - pred)) * dx)
        ent["max_sigma6"] = float(sig.max())
    num[name] = ent
c1["discrete_spectrum"] = num
out["C1"] = c1


# ======================================================================= C2
def sigma6(t):
    return (np.sin(3 * t) - 9 * np.sin(2 * t) + 45 * np.sin(t)) / 30.0


def upwind5_symbol(t):
    """Independent: semi-discrete u_t + u_x = 0 with the 5th-order upwind-biased face value
    u_{i+1/2} = (2u_{i-2} - 13u_{i-1} + 47u_i + 27u_{i+1} - 3u_{i+2})/60; returns G with du/dt = -(1/dx) G u on e^{i j t}
    (exact: G = i t)."""
    c = {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60}
    face = sum(v * np.exp(1j * k * t) for k, v in c.items())
    return face * (1 - np.exp(-1j * t))


def measured_symbol(n, amp=1e-4, recon=EU.weno5z_left, per=4):
    """lambda dx / c of the right-going acoustic wave from the 1D f (FFT projection on the wave's own mode)."""
    N = n * per
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    rho0, p0 = 1.0, 0.6
    c = np.sqrt(EU.GAM * p0 / rho0)
    kx = 2 * np.pi * per
    ph = np.cos(kx * x)
    # right-going acoustic eigenvector (primitive): drho = a ph, du = a c/rho ph, dp = a c^2 ph
    U0 = EU.cons(rho0 * np.ones(N), 0 * x, p0 * np.ones(N))
    U = EU.cons(rho0 + amp * ph, amp * c / rho0 * ph, p0 + amp * c * c * ph)
    dfv = (EU.f_euler(U, dx, recon) - EU.f_euler(U0, dx, recon)) / amp
    dU = (U - U0) / amp
    def alpha_plus(dV):    # l_+ on the linearised primitive perturbation at rest
        drho, dm, dE = dV
        du = dm / rho0
        dp = (EU.GAM - 1.0) * dE
        return rho0 / (2 * c) * du + dp / (2 * c * c)
    bin_ = per
    num = np.fft.fft(alpha_plus(dfv))[bin_]
    den = np.fft.fft(alpha_plus(dU))[bin_]
    return num / den * dx / c


rows = []
for n in range(3, 33):
    t = 2 * np.pi / n
    s6 = sigma6(t)
    G = upwind5_symbol(t)
    lw = -G                        # lambda dx / c for the linear scheme, right-going
    mz = measured_symbol(n)
    ml = measured_symbol(n, recon=EU.linear5_left)
    rows.append({"n": n, "theta": t, "sigma6": s6, "sin_theta_2nd_order": float(np.sin(t)), "exact_theta": t,
                 "upwind5_Im": float(-lw.imag), "upwind5_Re": float(lw.real),
                 "upwind5_Im_minus_sigma6": float(-lw.imag - s6),
                 "f1d_linearweights_Im": float(-ml.imag), "f1d_linearweights_Re": float(ml.real),
                 "f1d_wenoz_Im": float(-mz.imag), "f1d_wenoz_Re": float(mz.real),
                 "wenoz_Im_over_sigma6_minus_1": float(-mz.imag / s6 - 1.0) if abs(s6) > 1e-14 else None,
                 "residual_Im_wenoz_minus_sigma6": float(-mz.imag - s6),
                 "2nd_order_mismatch_rel": float(np.sin(t) / s6 - 1.0) if abs(s6) > 1e-14 else None})
out["C2"] = {"convention": "lambda dx / c of the right-going acoustic mode e^{i k x}; L_ac gives -i sigma6; the "
                           "flux gives Re + i Im with Im reported as the frequency (sign flipped to compare with "
                           "sigma6).  Residual sound left in N per step at acoustic CFL C: y_N = C * |Im - sigma6|.",
             "rows": rows,
             "max_abs_upwind5_Im_minus_sigma6": max(abs(r["upwind5_Im_minus_sigma6"]) for r in rows),
             "max_abs_f1d_linear_Im_minus_sigma6": max(abs(r["f1d_linearweights_Im"] - r["sigma6"]) for r in rows),
             "max_abs_f1d_wenoz_Im_minus_sigma6": max(abs(r["residual_Im_wenoz_minus_sigma6"]) for r in rows)}

# ======================================================================= C3
def make_bg(kind, N, heat):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    kap = (lambda T: 0.216 * T ** 3) if heat else None
    if kind == "uniform":
        rho = np.ones(N); p = 0.6 * np.ones(N)
    else:
        T = 1e-3 + 0.5 * np.exp(-((x - 0.5) / 0.08) ** 2)
        p = 6e-4 * np.ones(N); rho = p / (EU.RGAS * T)
    return LA.Background(rho, 0 * rho, p, dx, kap)


rng = np.random.default_rng(0)
c3 = []
for kind in ("uniform", "heater"):
    for heat in (None, "sym", "prod"):
        for N in (64, 128, 256):
            bg = make_bg(kind, N, heat is not None)
            ac = LA.Acoustic(bg, heat)
            cmax = float(np.sqrt(bg.c2.max()))
            Kasym = None
            if heat is not None:
                Km = ac.Kmat().toarray()
                Kasym = float(np.linalg.norm(Km - Km.T) / np.linalg.norm(Km))
            for tc in (1.0, 5.0, 20.0, 50.0):
                g = tc * bg.dx / cmax
                r = rng.standard_normal((3, N))
                Af = ac.full_matrix(g)
                xd = spla.spsolve(Af, r.ravel()).reshape(3, N)
                row = {"background": kind, "heat": heat or "none", "N": N, "theta_CFL_ac": tc, "g=theta*dt": g,
                       "K_asym_rel": Kasym}
                if heat is not None:
                    row["heat_number_max g*kf/(Dcv dx^2)"] = float(np.max(g * bg.kf / bg.Dcv / bg.dx ** 2))
                if heat == "prod":
                    xe, _ = ac.factor_solve(r, g, scalar="direct")
                    row["elim_direct_vs_full_direct_relerr"] = float(np.linalg.norm(xe - xd) / np.linalg.norm(xd))
                # CG on the scalar (prod: attempted anyway, to show what CG does on the non-symmetric form)
                for tol, key in ((1e-3, "tau1e-3"), (1e-14, "tau1e-14")):
                    xe, info = ac.factor_solve(r, g, tol=tol)
                    row["cg_its_" + key] = info["cg_its"]
                    row["cg_rel_" + key] = info["cg_rel"]
                    row["relerr_vs_direct_" + key] = float(np.linalg.norm(xe - xd) / np.linalg.norm(xd))
                    row["full_residual_" + key] = float(np.linalg.norm(Af @ xe.ravel() - r.ravel())
                                                        / np.linalg.norm(r))
                # SPD / symmetry of S (dense) for N <= 256
                S = ac.Smat(g).toarray()
                row["S_sym_err_rel"] = float(np.linalg.norm(S - S.T) / np.linalg.norm(S))
                Ssym = 0.5 * (S + S.T)
                ev = np.linalg.eigvalsh(Ssym)
                row["S_symmetric_part_min_eig"] = float(ev.min())
                row["S_symmetric_part_max_eig"] = float(ev.max())
                row["S_cond_symmetric_part"] = float(ev.max() / ev.min())
                if heat == "prod":
                    row["S_min_Re_eig"] = float(np.linalg.eigvals(S).real.min())
                if heat == "prod":
                    c3.append(row)
                    print(kind, heat, N, tc, row["cg_its_tau1e-3"], "elim(direct) vs full %.1e"
                          % row["elim_direct_vs_full_direct_relerr"], "symerr %.1e" % row["S_sym_err_rel"],
                          "min eig sym part %.3g" % row["S_symmetric_part_min_eig"])
                    continue
                # checkerboard (2-cell) mode.  D6 annihilates it exactly, so S cb = cb - g Kterm(cb).
                cb = (-1.0) ** np.arange(N)
                row["S_cb_minus_cb_rel (heat off -> 0)"] = float(np.linalg.norm(ac.S(cb, g) - cb) / np.linalg.norm(cb))
                xE, ic = ac.factor_solve(np.stack([0 * cb, 0 * cb, cb]), g, tol=1e-14)
                row["checkerE_solution_minus_rhs_rel"] = float(np.linalg.norm(xE - np.stack([0 * cb, 0 * cb, cb]))
                                                               / np.linalg.norm(cb))
                row["checkerE_ratio |dE|/|rE|"] = float(np.linalg.norm(xE[2]) / np.linalg.norm(cb))
                row["checkerE_cg_its"] = ic["cg_its"]

                # energy norm in which L_ac (m, E block) is skew: |v|_W^2 = sum h m^2 + (gamma-1) sum E^2
                def wn(v):
                    return float(np.sqrt(np.sum(bg.h * v[1] ** 2) + (EU.GAM - 1.0) * np.sum(v[2] ** 2)))
                amp = {}
                for nm, rr in (("m_checker", np.stack([0 * cb, cb, 0 * cb])), ("E_checker", np.stack([0 * cb, 0 * cb, cb])),
                               ("mE_checker", np.stack([0 * cb, cb, cb])), ("random", r)):
                    xx, _ = ac.factor_solve(rr, g, tol=1e-14)
                    amp[nm] = {"W_norm_amplification": wn(xx) / wn(rr),
                               "euclid_amplification_m_E": float(np.linalg.norm(xx[1:]) / np.linalg.norm(rr[1:]))}
                row["amplification"] = amp
                row["max_W_amplification"] = max(v["W_norm_amplification"] for v in amp.values())
                c3.append(row)
                print(kind, heat, N, tc, row["cg_its_tau1e-3"], row["cg_its_tau1e-14"],
                      "%.1e" % row["relerr_vs_direct_tau1e-14"], "sym %.1e" % row["S_sym_err_rel"],
                      "mineig %.3g" % row["S_symmetric_part_min_eig"], "cbE %.2e" % row["checkerE_solution_minus_rhs_rel"],
                      "maxW %.4f" % row["max_W_amplification"])
# preconditioner quality: the SPD factor (sym heat) as preconditioner for the production-form heat factor (prod)
pq = []
for N in (64, 128, 256):
    for tc in (1.0, 5.0, 20.0, 50.0):
        bg = make_bg("heater", N, True)
        a_s, a_p = LA.Acoustic(bg, "sym"), LA.Acoustic(bg, "prod")
        g = tc * bg.dx / float(np.sqrt(bg.c2.max()))
        Ss, Sp = a_s.Smat(g).tocsc(), a_p.Smat(g).tocsc()
        lu = spla.splu(Ss)
        ev = np.linalg.eigvals(np.linalg.solve(Ss.toarray(), Sp.toarray()))
        b = rng.standard_normal(N)
        its = [0]
        def cb_(_):
            its[0] += 1
        xg, info = spla.gmres(Sp, b, M=spla.LinearOperator((N, N), lu.solve), rtol=1e-10, restart=50, maxiter=200,
                              callback=cb_, callback_type="pr_norm")
        pq.append({"N": N, "theta_CFL_ac": tc, "max_abs_eig_minus_1": float(np.max(np.abs(ev - 1))),
                   "min_Re_eig": float(ev.real.min()), "gmres_its_to_1e-10": its[0], "gmres_info": int(info),
                   "true_relres": float(np.linalg.norm(Sp @ xg - b) / np.linalg.norm(b))})
        print("pq", pq[-1])
# null space of the acoustic Laplacian part (uniform and heater, N = 64)
nulls = {}
for kind in ("uniform", "heater"):
    bg = make_bg(kind, 64, False)
    Dm = LA.D6mat(64, bg.dx).toarray()
    Aac = -(EU.GAM - 1.0) * Dm @ np.diag(bg.h) @ Dm
    ev, V = np.linalg.eigh(0.5 * (Aac + Aac.T))
    nz = ev < 1e-10 * ev.max()
    cb = (-1.0) ** np.arange(64) / 8.0
    one = np.ones(64) / 8.0
    Vn = V[:, nz]
    nulls[kind] = {"n_null": int(nz.sum()), "min_eig": float(ev.min()), "max_eig": float(ev.max()),
                   "checker_in_null_residual": float(np.linalg.norm(cb - Vn @ (Vn.T @ cb))),
                   "constant_in_null_residual": float(np.linalg.norm(one - Vn @ (Vn.T @ one))),
                   "sym_err": float(np.linalg.norm(Aac - Aac.T) / np.linalg.norm(Aac))}
out["C3"] = {"rows": c3, "null_space_of_-(g-1)DhD": nulls, "sym_factor_as_preconditioner_for_prod": pq,
             "heater_profile": "T = 1e-3 + 0.5 exp(-((x-0.5)/0.08)^2), p = 6e-4 uniform, rho = p/(R T); "
                               "kappa = 0.216 T^3 (the weak-heater law); gamma = 5/3, R = 0.6; domain [0, 1]",
             "uniform": "rho = 1, p = 0.6 (c = 1, T = 1, kappa(T=1) = 0.216 when heat on)",
             "CFL_ac": "theta*CFL_ac = g c_max / dx"}

# ======================================================================= C5 (cost model + 1D timing)
N = 4096
bg = make_bg("heater", N, True)
ac = LA.Acoustic(bg, "sym")
v = rng.standard_normal(N)
g = 5.0 * bg.dx / np.sqrt(bg.c2.max())


def tm(fn, n=300):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n


t_lk = tm(lambda: LA.Lk(bg.kf, v, bg.dx))
t_d6 = tm(lambda: LA.D6(v, bg.dx))
t_S_noheat = tm(lambda: v - g * g * (EU.GAM - 1.0) * LA.D6(bg.h * LA.D6(v, bg.dx), bg.dx))
t_S_heat = tm(lambda: ac.S(v, g))
out["C5"] = {
    "stencil_model_3D": {
        "L_kappa (frozen kf)": "per axis: 4-point face gradient x kf, 2-point difference = 6 point-reads/axis, "
                               "18 per cell in 3D  -> 1 unit",
        "one D6 derivative along one axis": "6 point-reads -> 1/3 unit; a full 3D gradient or divergence -> 1 unit",
        "acoustic Laplacian -(gamma-1) sum_a D_a h D_a": "2 D6 per axis -> 2 units",
        "per CG iteration": "acoustic Laplacian (2) + heat Lk (1, when heat is on) + Jacobi + 2 dots + 3 axpys "
                            "(vector work ~0.3 unit, memory-bound estimate)",
        "fixed per factor": "div(h r_m) (1) + grad dE for m (1) + div m for drho (1) = 3 units",
        "formula": "cost(factor) ~= 3 + (n_CG + 1) * (2.3 + [1 if heat])  units of L_kappa; "
                   "M = five factors"},
    "timing_1D_numpy_N4096_s": {"Lk": t_lk, "D6": t_d6, "S_no_heat": t_S_noheat, "S_with_heat": t_S_heat,
                                "S_no_heat_over_Lk": t_S_noheat / t_lk, "S_with_heat_over_Lk": t_S_heat / t_lk,
                                "D6_over_Lk": t_d6 / t_lk}}
B.dump("partC_C1_C2_C3_C5.json", out)

# ---- plot: dispersion
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
nn = np.array([r["n"] for r in rows])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(nn, [r["sigma6"] for r in rows], "k-", label="6th-order central (L_ac)")
ax[0].plot(nn, [r["upwind5_Im"] for r in rows], "o", mfc="none", label="5th-order upwind, Im (stencil)")
ax[0].plot(nn, [r["f1d_wenoz_Im"] for r in rows], "x", label="1D WENO5-Z/HLLC f, Im (measured)")
ax[0].plot(nn, [r["sin_theta_2nd_order"] for r in rows], "--", label="2nd-order central")
ax[0].plot(nn, [r["theta"] for r in rows], ":", label="exact")
ax[0].set_xlabel("cells per wavelength n"); ax[0].set_ylabel("frequency x dx / c"); ax[0].legend(fontsize=8)
ax[1].semilogy(nn, [abs(r["upwind5_Im_minus_sigma6"]) + 1e-17 for r in rows], "o", mfc="none",
               label="|Im upwind5 - sigma6|")
ax[1].semilogy(nn, [abs(r["residual_Im_wenoz_minus_sigma6"]) + 1e-17 for r in rows], "x",
               label="|Im WENO5-Z f - sigma6|")
ax[1].semilogy(nn, [abs(r["f1d_wenoz_Re"]) for r in rows], "s", mfc="none", label="|Re WENO5-Z f| (dissipation)")
ax[1].semilogy(nn, [abs(r["sin_theta_2nd_order"] - r["sigma6"]) + 1e-17 for r in rows], "--",
               label="|2nd order - sigma6|")
ax[1].set_xlabel("cells per wavelength n"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(B.RES + "/partC_C2_dispersion.png", dpi=130); plt.close(fig)
print("C done")
