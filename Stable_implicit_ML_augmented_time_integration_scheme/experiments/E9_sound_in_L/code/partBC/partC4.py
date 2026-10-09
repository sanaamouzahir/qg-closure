"""E9 C4 driver: 1D marches of the prototype step (c4_step.Step1D), 20 steps each, laptop CPU.
 (a) sound wave at rest, n = 16 cells per wavelength, N = 64, amplitude 1e-4, y = 0.35 .. 18 (acoustic CFL 0.9 .. 46):
     per-step amplitude ratio vs |R(iy)| (B1) and vs the exact linear prediction of this step on the 3x3 Fourier symbols
     (6x6 companion matrix built from J^ (FD of the 1D f) and L^_ac (exact)).
 (b) ADDED (follows from the Part B finding): the same wave in a uniform Mach-0.3 flow, travelling with and against it.
 (c) advected entropy spot at Mach 0.3 (N = 128), convective CFL 0.5, 1, 2: inner iterations, passes, error vs exact
     translation, spurious pressure.
History: u_{n-1} = the exact solution at t = -dt (linear acoustics / pure advection)."""
import time

import numpy as np

import bc_common as B
import c4_step as CS
import euler1d as EU
import lac1d as LA

T0 = time.time()
NSTEP = 20
WALL = 180          # per (run, y) wall limit, s: failing cases cap every pass (10 x 100 iterations)
rho0, p0 = 1.0, 0.6
c0 = float(np.sqrt(EU.GAM * p0 / rho0))      # = 1


def pm(cs, X):
    acc = cs[-1] * np.eye(3, dtype=complex)
    for c in cs[-2::-1]:
        acc = acc @ X + c * np.eye(3)
    return acc


def symbols(U0, dx, kbin, ac, amp=1e-4, recon=EU.weno5z_left):
    N = U0.shape[1]
    x = (np.arange(N) + 0.5) * dx
    cosk = np.cos(2 * np.pi * kbin * x)
    den = np.fft.fft(cosk)[kbin]
    f0 = EU.f_euler(U0, dx, recon)
    J = np.zeros((3, 3), complex)
    Lh = np.zeros((3, 3), complex)
    for j in range(3):
        e = np.zeros((3, N)); e[j] = cosk
        J[:, j] = np.fft.fft((EU.f_euler(U0 + amp * e, dx, recon) - f0) / amp, axis=1)[:, kbin] / den
        Lh[:, j] = np.fft.fft(ac.L(e), axis=1)[:, kbin] / den
    return J, Lh


def companion(J, Lh, dt):
    W = B.W
    X, ZN, ZJ = dt * Lh, dt * (J - Lh), dt * J
    lhs = pm(W.ECO, X) - pm(W.WNP1, X) @ ZN - pm(W.WD, X) @ ZN @ ZJ
    A1 = np.linalg.solve(lhs, pm(W.PCO, X) + pm(W.WN, X) @ ZN)
    A2 = np.linalg.solve(lhs, pm(W.WNM1, X) @ ZN)
    C = np.block([[A1, A2], [np.eye(3), np.zeros((3, 3))]])
    return C


def wave_state(N, dx, t, Uflow, direction, amp, n_per):
    x = (np.arange(N) + 0.5) * dx
    k = 2 * np.pi * (N // n_per)
    s = Uflow + direction * c0
    ph = np.cos(k * (x - s * t))
    return EU.cons(rho0 + amp * ph, Uflow + direction * amp * c0 / rho0 * ph, p0 + amp * c0 * c0 * ph)


def march_wave(y, Uflow=0.0, direction=+1, n_per=16, N=64, amp=1e-4, recon=EU.weno5z_left, mfloor=None):
    dx = 1.0 / N
    kbin = N // n_per
    th = 2 * np.pi / n_per
    s6 = (np.sin(3 * th) - 9 * np.sin(2 * th) + 45 * np.sin(th)) / 30.0
    cfl = y / s6
    dt = cfl * dx / c0
    Ubg = EU.cons(rho0 * np.ones(N), Uflow * np.ones(N), p0 * np.ones(N))
    un1 = wave_state(N, dx, -dt, Uflow, direction, amp, n_per)
    un = wave_state(N, dx, 0.0, Uflow, direction, amp, n_per)
    fn1, fn = EU.f_euler(un1, dx, recon), EU.f_euler(un, dx, recon)
    # prediction on the Fourier symbols
    rho, u, p = EU.prim(Ubg)
    ac = LA.Acoustic(LA.Background(rho, u, p, dx))
    J, Lh = symbols(Ubg, dx, kbin, ac, amp=amp, recon=recon)
    C = companion(J, Lh, dt)
    xi = np.linalg.eigvals(C)
    vec = np.concatenate([np.fft.fft(un - Ubg, axis=1)[:, kbin], np.fft.fft(un1 - Ubg, axis=1)[:, kbin]])
    pred_amp = [np.linalg.norm(vec[:3])]
    v = vec.copy()
    for _ in range(NSTEP):
        v = C @ v
        pred_amp.append(np.linalg.norm(v[:3]))
    amps = [np.linalg.norm(np.fft.fft(un - Ubg, axis=1)[:, kbin])]
    rows = []
    status = "ok"
    tw = time.time()
    for n in range(NSTEP):
        if time.time() - tw > WALL:
            status = "wall limit (%d s) after %d steps" % (WALL, n)
            break
        if amps[-1] > 1e3 * amps[0]:
            status = "amplitude grew > 1e3x after %d steps" % n
            break
        st = CS.Step1D(un, un1, fn, fn1, dt, dx, recon=recon, mfloor=mfloor)
        u1, f1, info = st.run()
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (n + 1)
            rows.append(info)
            break
        amps.append(np.linalg.norm(np.fft.fft(u1 - Ubg, axis=1)[:, kbin]))
        rows.append(info)
        un1, fn1, un, fn = un, fn, u1, f1
    amps = np.array(amps)
    pred_amp = np.array(pred_amp)
    ratios = amps[1:] / amps[:-1]
    pratios = pred_amp[1:] / pred_amp[:-1]
    R = abs(B.weights(1j * y)["R"])
    zL = -1j * direction * y if Uflow == 0 else None
    inner = [i for r in rows for i in r["inner_its_per_pass"]]
    k0 = min(5, len(ratios) - 1)
    return {"recon": recon.__name__, "amp": amp, "mfloor": mfloor, "y": y, "CFL_ac": cfl, "dt": dt, "Mach": Uflow / c0, "direction": "with flow" if direction > 0 else
            "against flow", "status": status, "steps_done": len(rows),
            "absR_iy": float(R), "ratio_mean_steps6-20": float(np.mean(ratios[k0:])) if len(ratios) > k0 else None,
            "ratio_min": float(ratios.min()), "ratio_max": float(ratios.max()),
            "ratio_vs_absR_rel_mean": float(np.mean(ratios[k0:]) / R - 1.0) if len(ratios) > k0 else None,
            "ratio_vs_absR_rel_max": float(np.max(np.abs(ratios / R - 1.0))),
            "pred_companion_ratio_mean_steps6-20": float(np.mean(pratios[k0:])),
            "measured_vs_companion_rel_max": float(np.max(np.abs(ratios / pratios[:len(ratios)] - 1.0))),
            "companion_spectral_radius": float(np.max(np.abs(xi))),
            "amp_growth_total": float(amps[-1] / amps[0]),
            "zN_acoustic_Fourier": [[float(z.real), float(z.imag)] for z in np.linalg.eigvals(dt * (J - Lh))],
            "inner_its_per_pass_mean": float(np.mean(inner)) if inner else None,
            "inner_its_per_pass_max": int(max(inner)) if inner else None,
            "passes_mean": float(np.mean([r["passes"] for r in rows])),
            "passes_max": int(max(r["passes"] for r in rows)),
            "capped_steps": int(sum(r["capped"] for r in rows)),
            "stops": sorted(set(r["stop"] for r in rows)),
            "pred_fgmres_its_mean": float(np.mean([r["pred"]["fgmres_its"] for r in rows])),
            "cg_its_mean_per_factor": float(np.mean([r["cg_its_mean_per_factor"] for r in rows])),
            "factor_solves_per_step_mean": float(np.mean([r["n_factor_solves"] for r in rows])),
            "f_evals_per_step_mean": float(np.mean([r["n_f"] for r in rows])),
            "ratios": ratios.tolist(), "pred_ratios": pratios.tolist()}


def march_spot(cfl_conv, N=128, Mach=0.3, amp=0.2, w=0.05, recon=EU.weno5z_left):
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    U = Mach * c0
    dt = cfl_conv * dx / U

    def st(t):
        xx = (x - U * t) % 1.0
        d = np.minimum(np.abs(xx - 0.5), 1 - np.abs(xx - 0.5))
        rho = rho0 + amp * np.exp(-(d / w) ** 2)
        return EU.cons(rho, U * np.ones(N), p0 * np.ones(N))
    un1, un = st(-dt), st(0.0)
    fn1, fn = EU.f_euler(un1, dx, recon), EU.f_euler(un, dx, recon)
    rows = []
    status = "ok"
    for n in range(NSTEP):
        s = CS.Step1D(un, un1, fn, fn1, dt, dx, recon=recon)
        u1, f1, info = s.run()
        rows.append(info)
        if info["status"] == "nonfinite" or not np.all(np.isfinite(u1)):
            status = "nonfinite at step %d" % (n + 1)
            break
        un1, fn1, un, fn = un, fn, u1, f1
    ex = st(NSTEP * dt)
    rho, uu, p = EU.prim(un)
    inner = [i for r in rows for i in r["inner_its_per_pass"]]
    # RK3 reference at the same dt (stable only if acoustic CFL is small enough; logged as context)
    return {"recon": recon.__name__, "CFL_conv": cfl_conv, "CFL_ac": cfl_conv / Mach, "CFL_total_(u+c)": cfl_conv * (1 + 1 / Mach),
            "dt": dt, "status": status, "steps_done": len(rows),
            "rho_err_rel_L2_vs_exact": float(np.linalg.norm(un[0] - ex[0]) / np.linalg.norm(ex[0] - rho0))
            if status == "ok" else None,
            "max_abs_p_minus_p0_over_p0": float(np.max(np.abs(p - p0)) / p0) if status == "ok" else None,
            "max_abs_u_minus_U_over_U": float(np.max(np.abs(uu - U)) / U) if status == "ok" else None,
            "inner_its_per_pass_mean": float(np.mean(inner)), "inner_its_per_pass_max": int(max(inner)),
            "inner_its_per_step": [sum(r["inner_its_per_pass"]) for r in rows],
            "passes_per_step": [r["passes"] for r in rows], "passes_mean": float(np.mean([r["passes"] for r in rows])),
            "capped_steps": int(sum(r["capped"] for r in rows)), "stops": sorted(set(r["stop"] for r in rows)),
            "G_over_G0_final": [r["outer"][-1]["G_over_G0"] for r in rows],
            "cg_its_mean_per_factor": float(np.mean([r["cg_its_mean_per_factor"] for r in rows])),
            "pred_fgmres_its_mean": float(np.mean([r["pred"]["fgmres_its"] for r in rows]))}


YS = [0.35, 0.7, 1.0, 1.5, 2.0, 3.5, 5.0, 7.0, 10.0, 18.0]
out = {"provenance_sha256": B.PROV, "slope": "FD (c = 1e-7), mirrored from e8_step", "cfg": CS.CFG,
       "step_doc": CS.__doc__, "flux_doc": EU.__doc__, "n_steps": NSTEP, "runs": {}}
RUNS = [("wave_rest_wenoz_amp1e-4 (spec)", dict(recon=EU.weno5z_left, amp=1e-4)),
        ("wave_rest_linear5_amp1e-4 (diagnostic)", dict(recon=EU.linear5_left, amp=1e-4)),
        ("wave_rest_wenoz_amp1e-2 (diagnostic)", dict(recon=EU.weno5z_left, amp=1e-2)),
        ("wave_Mach0.3_with_flow_linear5_amp1e-4 (added)", dict(recon=EU.linear5_left, amp=1e-4, Uflow=0.3, direction=+1)),
        ("wave_Mach0.3_against_flow_linear5_amp1e-4 (added)", dict(recon=EU.linear5_left, amp=1e-4, Uflow=0.3,
                                                                    direction=-1))]
for name, kw in RUNS:
    out["runs"][name] = []
    for y in YS:
        r = march_wave(y, **kw)
        out["runs"][name].append(r)
        print(name[:28], y, r["status"], "ratio %.5f |R| %.5f comp %.5f rho_c %.4f" % (
            r["ratio_mean_steps6-20"] if r["ratio_mean_steps6-20"] is not None else -1, r["absR_iy"],
            r["pred_companion_ratio_mean_steps6-20"], r["companion_spectral_radius"]),
            "growth %.3g" % r["amp_growth_total"], "inner %.1f max %d" % (r["inner_its_per_pass_mean"] or -1,
            r["inner_its_per_pass_max"] or -1), "passes %.1f" % r["passes_mean"], "capped", r["capped_steps"],
            round(time.time() - T0), flush=True)
        B.dump("partC4_results.json", out)
out["entropy_spot_Mach0.3"] = []
for cc in (0.5, 1.0, 2.0):
    r = march_spot(cc)
    out["entropy_spot_Mach0.3"].append(r)
    print("spot", cc, r["status"], r["inner_its_per_pass_mean"], r["passes_mean"], r["capped_steps"],
          r["rho_err_rel_L2_vs_exact"], r["max_abs_p_minus_p0_over_p0"], round(time.time() - T0), flush=True)
    B.dump("partC4_results.json", out)
out["wall_s"] = time.time() - T0
B.dump("partC4_results.json", out)
print("done", out["wall_s"])
