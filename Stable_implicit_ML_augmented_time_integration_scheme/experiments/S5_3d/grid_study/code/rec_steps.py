"""rec_steps.py -- every-step recorder of the truth runs (TRUTH_RUNS_SPEC.md C1, C2, C5, C6; helper S, 11 Nov 2026).

    fn, meta = make_step_recorder(xp, N, gas, mu, kappa0, case, probes, **params)
    row = fn(u, fu, dt, tier2=True)   # tier2: STATIC python bool; False -> only the Tier 1 keys (meta['tier'][k] == 1)
                                 # u: conserved state (5, N, N, N) = rho, rho u, rho v, rho w, E   (axes x, y, z)
                                 # fu: f(u), the semi-discrete time derivative of u (the one ARK3 already computed)
                                 # dt: the step size.   row: dict of 0-d or small float64 arrays, all on the device.
    meta['units'][name], meta['cadence'][name] ('every step' | 'every 2 steps') for EVERY key of row;
    meta['runner_slots'] = {name: units} of the items the RUNNER fills (wall, RHS evaluations, solves; spec C1 last line);
    meta['info'] = static facts (derivative operator, probe placement, layer rows, parameters used).

xp is numpy or jax.numpy; this module imports only math and numpy (pure-python import, no jax).  fn is jittable and does
no host sync (no float(), no branching on values).  Float64 throughout (u must be float64; jax needs jax_enable_x64).

Population: every cell of the periodic unit box (no mask exists for these cases); per-layer quantities (C6) use the rows of
the lower half y in [0, 1/2) and the upper half y in [1/2, 1).  <.> = mean over the population.

ONE derivative operator for every derivative-based term: Fourier spectral, D_j = i k_j (k_j = 2 pi m, m = fftfreq / rfftfreq
integers, the Nyquist wavenumber set to 0 so D is real and exactly skew-adjoint).  Second derivatives are D_j D_j.  With a
skew-adjoint commuting D, the integration-by-parts identities hold to round-off on the grid:  eps = mu<|omega|^2> +
(4/3) mu<theta^2>,  <u . (-D p)> = <p theta>,  <u . D.tau> = -eps,  -<u . D(|omega|^2/2)> = <theta |omega|^2>/2.
The Helmholtz split uses the full integer k (as grid_study.shell_spectra): u_d^ = k (k . u^) / |k|^2, mean flow (k = 0) in the
solenoidal part.  FFT cost per call: 6 forward + 24 inverse real 3-D FFTs (+ 4 2-D FFT stacks for KH).

Tier 2 cadence: the runner measures the Tier 2 cost and picks the stride (spec C0 10 % rule): fn(..., tier2=False) on the
skipped steps.  meta['tier'][k] = 1 | 2; meta['cadence'][k] = 'every step' for Tier 1 keys, and for Tier 2 keys 'every step'
or 'every 2 steps' from params tier2_every (the runner passes the stride it chose).
meta['items'] = {spec item id: [keys]} (manifest ticking), meta['missing'] = {item id: reason}.
Probes: DEFAULT_PROBES (8 physical points, the runner's); output 'probes' (8, 6) = rho, u, v, w, p, T per point.

Drift from t = 0 (C1): pass params ref = totals_ref(xp, u_at_t0, gas) (a dict of 0-d arrays, computed ONCE at t = 0 and
saved in the checkpoint).  Without ref the *_drift keys are not produced and meta['info']['drift'] says so.
"""
import math

import numpy as np

DEFAULTS = dict(dU=1.0, T_cold=1.0, T_hot=4.0, rho0=1.0, y_layers=(0.25, 0.75), V0=0.35, L_ref=1.0 / (2.0 * math.pi),
                U1=None, U2=None, front_fractions=(1.0 / 6.0, 0.5, 5.0 / 6.0), kx_max=8, kz_max=4, tier2_every=1,
                helmholtz=True, ref=None)

DEFAULT_PROBES = [(0.125, 0.125, 0.125), (0.375, 0.125, 0.625), (0.625, 0.375, 0.125), (0.875, 0.625, 0.375),
                  (0.125, 0.875, 0.875), (0.5, 0.5, 0.5), (0.25, 0.25, 0.75), (0.75, 0.75, 0.25)]
PROBE_FIELDS = ("rho", "u", "v", "w", "p", "T")

RUNNER_SLOTS = {"wall_s_step": "s", "wall_s_cumulative": "s", "rhs_evals_step": "1", "rhs_evals_cumulative": "1",
                "solve_iterations_by_stage": "1 (per stage of the step)",
                "solve_final_residual_by_stage": "1 (relative residual, per stage of the step)"}

# unit strings: code units, [L] = box length (box = 1), [t] = code time, [M] = code mass, [Th] = code temperature
U_RHO, U_MOM, U_ED, U_VEL, U_P, U_T = "M L^-3", "M L^-2 t^-1", "M L^-1 t^-2", "L t^-1", "M L^-1 t^-2", "Th"
U_POW = "M L^-1 t^-3"                      # energy density per time
U_ENT = "M L^-1 t^-2 Th^-1"                # rho s
U_ENT_RATE = "M L^-1 t^-3 Th^-1"
TOTALS = ("mass", "mom_x", "mom_y", "mom_z", "E_tot", "K", "E_int", "S")
TOTAL_UNITS = dict(mass=U_RHO, mom_x=U_MOM, mom_y=U_MOM, mom_z=U_MOM, E_tot=U_ED, K=U_ED, E_int=U_ED, S=U_ENT)
LAYERS = ("lower", "upper")


def family(case):
    c = str(case).upper()
    if c in ("TG", "TGV", "TGC") or c.startswith("TG"):
        return "TG"
    if c.startswith("KH"):
        return "KH"
    raise ValueError("case must be the family 'TG' or 'KH' (TGV / TGC map to TG), got %r" % (case,))


def _prim(xp, u, g, R):
    rho = u[0]
    v = u[1:4] / rho
    p = (g - 1.0) * (u[4] - 0.5 * rho * xp.sum(v * v, axis=0))
    T = p / (rho * R)
    return rho, v, p, T


def totals_ref(xp, u, gas):
    """the C1 totals of u (call once on the t = 0 state; pass the result as params ref=...)"""
    g, R = float(gas[0]), float(gas[1])
    cv = R / (g - 1.0)
    rho, v, p, T = _prim(xp, u, g, R)
    s = cv * xp.log(p / rho ** g)
    return dict(mass=xp.mean(rho), mom_x=xp.mean(u[1]), mom_y=xp.mean(u[2]), mom_z=xp.mean(u[3]), E_tot=xp.mean(u[4]),
                K=xp.mean(0.5 * rho * xp.sum(v * v, axis=0)), E_int=xp.mean(rho * cv * T), S=xp.mean(rho * s))


def trilinear_weights(N, points):
    """static (numpy) corner indices (P, 8, 3) and weights (P, 8) of periodic trilinear interpolation from the cell centres
    x_i = (i + 1/2)/N to the physical points: the SAME physical point on every grid (error O(dx^2))"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    s = pts * N - 0.5
    i0 = np.floor(s).astype(np.int64)
    w1 = s - i0
    idx = np.zeros((len(pts), 8, 3), np.int64)
    wt = np.zeros((len(pts), 8))
    for c in range(8):
        b = [(c >> a) & 1 for a in range(3)]
        idx[:, c, :] = np.mod(i0 + np.array(b), N)
        wt[:, c] = np.prod([np.where(b[a], w1[:, a], 1.0 - w1[:, a]) for a in range(3)], axis=0)
    return idx, wt


def layer_mode_mask(N, kx_max, kz_max):
    """static (kx_max+1, kz_max+1, N, N) 0/1 mask over the 2-D (x, z) fft indices: entry (a, b) selects the DISTINCT modes
    (+-a, +-b) mod N"""
    M = np.zeros((kx_max + 1, kz_max + 1, N, N))
    for a in range(kx_max + 1):
        for b in range(kz_max + 1):
            for sa in (1, -1):
                for sb in (1, -1):
                    M[a, b, (sa * a) % N, (sb * b) % N] = 1.0
    return M


def layer_amplitudes(xp, f, rows, mask, dy):
    """A(kx, kz) = sqrt( integral over the layer rows of sum_{+-kx, +-kz} |f^(kx, y, kz)|^2 dy ),  f^ = 2-D DFT over (x, z) / N^2.
    With the full mask (kx, kz up to N/2) the A^2 sum to the layer integral of <f^2>_xz (Parseval)."""
    N = f.shape[0]
    fh = xp.fft.fft2(f[:, rows[0]:rows[1], :], axes=(0, 2)) / (N * N)
    P = xp.sum(xp.abs(fh) ** 2, axis=1) * dy                       # (N, N) over (mx, mz)
    return xp.sqrt(xp.tensordot(xp.asarray(mask), P, axes=([2, 3], [0, 1])))


def front_positions(xp, prof, j0, j1, levels, sgn, dy):
    """positions of the levels of the plane-mean profile in the half rows [j0, j1): y_lo + measure{ sgn (prof - c) < 0 } of the
    periodic piecewise-linear interpolant through the cell centres (face values = mean of the two neighbours).  For a
    profile monotone across the half this is EXACTLY the crossing y of the interpolant; otherwise the equivalent position."""
    N = prof.shape[0]
    fl = 0.5 * (prof[(j0 - 1) % N] + prof[j0])
    fr = 0.5 * (prof[j1 - 1] + prof[j1 % N])
    vals = sgn * xp.concatenate([fl[None], prof[j0:j1], fr[None]])
    lens = np.full(j1 - j0 + 1, dy)
    lens[0] = lens[-1] = 0.5 * dy
    lens = xp.asarray(lens)
    a, b = vals[:-1], vals[1:]
    lo, d = xp.minimum(a, b), xp.abs(b - a)
    out = []
    for c in levels:
        cs = sgn * c
        frac = xp.where(d > 0.0, xp.clip((cs - lo) / xp.where(d > 0.0, d, 1.0), 0.0, 1.0), (a < cs) * 1.0)
        out.append(j0 * dy + xp.sum(lens * frac))
    return xp.stack(out)


def make_step_recorder(xp, N, gas, mu, kappa0, case, probes=None, **params):
    if probes is None:
        probes = DEFAULT_PROBES
    fam = family(case)
    P = dict(DEFAULTS)
    unknown = set(params) - set(P)
    if unknown:
        raise ValueError("unknown params %s" % sorted(unknown))
    P.update(params)
    if P["tier2_every"] not in (1, 2):
        raise ValueError("tier2_every must be 1 or 2")
    g, R = float(gas[0]), float(gas[1])
    mu, kappa0 = float(mu), float(kappa0)
    cv, cp = R / (g - 1.0), g * R / (g - 1.0)
    N = int(N)
    dx = 1.0 / N
    tp = 2.0 * math.pi
    is_np = getattr(xp, "__name__", "") == "numpy"

    # ---- static spectral grids (rfft along z)
    m = np.fft.fftfreq(N, 1.0 / N)
    mz = np.fft.rfftfreq(N, 1.0 / N)
    md, mzd = m.copy(), mz.copy()
    if N % 2 == 0:
        md[N // 2] = 0.0
        mzd[-1] = 0.0
    KD = [xp.asarray(tp * md.reshape(N, 1, 1)), xp.asarray(tp * md.reshape(1, N, 1)), xp.asarray(tp * mzd.reshape(1, 1, -1))]
    KF = [m.reshape(N, 1, 1), m.reshape(1, N, 1), mz.reshape(1, 1, -1)]          # full integers (Helmholtz)
    k2f = KF[0] ** 2 + KF[1] ** 2 + KF[2] ** 2
    wz = np.full(mz.shape, 2.0)
    wz[0] = 1.0
    if N % 2 == 0:
        wz[-1] = 1.0
    WZ = xp.asarray(np.broadcast_to(wz.reshape(1, 1, -1), (N, N, mz.size)).copy())
    KF = [xp.asarray(k) for k in KF]
    K2I = xp.asarray(np.where(k2f > 0, 1.0 / np.where(k2f > 0, k2f, 1.0), 0.0))
    KY1 = xp.asarray(tp * mzd)                                                   # 1-D profile derivative (rfft along y)
    LAP = -(KD[0] ** 2 + KD[1] ** 2 + KD[2] ** 2)
    N3 = float(N) ** 3

    def F(a):
        return xp.fft.rfftn(a, axes=(-3, -2, -1))

    def iF(ah):
        return xp.fft.irfftn(ah, s=(N, N, N), axes=(-3, -2, -1))

    def dprof(pr):
        return xp.fft.irfft(1j * KY1 * xp.fft.rfft(pr), n=N)

    # ---- probes
    pidx, pwt = trilinear_weights(N, probes)
    if pidx.shape[0] != 8:
        raise ValueError("8 probe points required, got %d" % pidx.shape[0])
    PI, PJ, PK = (xp.asarray(pidx[:, :, a]) for a in range(3))
    PW = xp.asarray(pwt)

    # ---- KH layers
    half = N // 2
    rows = {"lower": (0, half), "upper": (half, N)}
    if fam == "KH":
        yl = P["y_layers"]
        if not (0.0 < yl[0] < 0.5 <= yl[1] < 1.0):
            raise ValueError("y_layers must have one layer per half, got %r" % (yl,))
        Tc, Th, dU = float(P["T_cold"]), float(P["T_hot"]), float(P["dU"])
        U1 = 0.5 * dU if P["U1"] is None else float(P["U1"])
        U2 = -0.5 * dU if P["U2"] is None else float(P["U2"])
        levels = [Tc + fr * (Th - Tc) for fr in P["front_fractions"]]
        s_up = 1.0 if Th >= Tc else -1.0                 # lower layer: cold below, hot above (the hot band is the middle)
        sgn = {"lower": s_up, "upper": -s_up}
        kxm, kzm = int(P["kx_max"]), int(P["kz_max"])
        if N < 2 * max(kxm, kzm) + 2:
            raise ValueError("N too small for kx_max %d" % kxm)
        MASK = layer_mode_mask(N, kxm, kzm)
    ref = P["ref"]

    # ---- TG C5 shapes (cell centres)
    if fam == "TG":
        x = (np.arange(N) + 0.5) / N
        cx_, sx_ = np.cos(tp * x), np.sin(tp * x)
        CCC = xp.asarray(np.einsum("i,j,k->ijk", cx_, cx_, cx_))
        SCC = xp.asarray(np.einsum("i,j,k->ijk", sx_, cx_, cx_))
        CSC = xp.asarray(np.einsum("i,j,k->ijk", cx_, sx_, cx_))
    i111 = [((sa * 1) % N, (sb * 1) % N) for sa in (1, -1) for sb in (1, -1)]   # (+-1, +-1, kz = +1) of the rfft

    def amp111(fh):
        """sqrt(8 sum_{8 sign modes} |f^|^2), f^ = fft / N^3: = A for A cos cos cos (or any sin / cos product)"""
        s = sum(xp.abs(fh[a, b, 1]) ** 2 for a, b in i111) / N3 ** 2
        return xp.sqrt(16.0 * s)

    def stats(out, nm, f):
        mean = xp.mean(f)
        out[nm + "_min"], out[nm + "_max"], out[nm + "_mean"] = xp.min(f), xp.max(f), mean
        out[nm + "_rms"] = xp.sqrt(xp.mean(f * f))
        out[nm + "_std"] = xp.sqrt(xp.mean((f - mean) ** 2))

    def tier1(u, fu, dt):
        if u.dtype != np.float64:
            raise TypeError("rec_steps: float64 state required, got %s" % u.dtype)
        rho, v, p, T = _prim(xp, u, g, R)
        out = {}
        sp2 = xp.sum(v * v, axis=0)
        speed = xp.sqrt(sp2)
        c = xp.sqrt(g * p / rho)
        s_ent = cv * xp.log(p / rho ** g)
        tot = dict(mass=xp.mean(rho), mom_x=xp.mean(u[1]), mom_y=xp.mean(u[2]), mom_z=xp.mean(u[3]), E_tot=xp.mean(u[4]),
                   K=xp.mean(0.5 * rho * sp2), E_int=xp.mean(rho * cv * T), S=xp.mean(rho * s_ent))
        out.update(tot)
        if ref is not None:
            for k in TOTALS:
                out[k + "_drift"] = tot[k] - ref[k]
            for k in ("mass", "E_tot", "K", "E_int", "S"):
                out[k + "_drift_rel"] = (tot[k] - ref[k]) / xp.abs(ref[k])
        # exact semi-discrete rates from fu
        fr, fm, fE = fu[0], fu[1:4], fu[4]
        dK = xp.mean(xp.sum(v * fm, axis=0) - 0.5 * sp2 * fr)
        pdot = (g - 1.0) * (fE - xp.sum(v * fm, axis=0) + 0.5 * sp2 * fr)
        out.update(dmass_dt=xp.mean(fr), dmom_x_dt=xp.mean(fm[0]), dmom_y_dt=xp.mean(fm[1]), dmom_z_dt=xp.mean(fm[2]),
                   dEtot_dt=xp.mean(fE), dK_dt=dK, minus_dK_dt=-dK, dEint_dt=xp.mean(fE) - dK,
                   dS_dt=xp.mean(s_ent * fr + rho * cv * pdot / p - g * cv * fr))
        mach = speed / c
        for nm, f in (("rho", rho), ("p", p), ("T", T), ("speed", speed), ("mach", mach)):
            stats(out, nm, f)
        lam = kappa0 * T ** 3
        av = xp.abs(v)
        out.update(cfl_acoustic=xp.max(speed + c) * dt / dx, cfl_acoustic_dirsum=xp.max(xp.sum(av, axis=0) + 3.0 * c) * dt / dx,
                   cfl_advective=xp.max(speed) * dt / dx, cfl_advective_dirsum=xp.max(xp.sum(av, axis=0)) * dt / dx,
                   cfl_viscous=xp.max(mu / rho) * dt / dx ** 2, cfl_thermal=xp.max(lam / (rho * cp)) * dt / dx ** 2,
                   diffusion_number_max=xp.max(lam / (rho * cv)) * dt / dx ** 2)
        # probes (trilinear, same physical points on every grid)
        out["probes"] = xp.stack([xp.sum(PW * f[PI, PJ, PK], axis=1) for f in (rho, v[0], v[1], v[2], p, T)], axis=1)
        if fam == "TG":
            fh = F(xp.stack([T, rho, p, v[0], v[1], v[2]]))
            for i, nm in enumerate(("T", "rho", "p", "u", "v", "w")):
                out["amp111_" + nm] = amp111(fh[i])
            for nm, f in (("T", T), ("rho", rho), ("p", p)):
                out["proj_ccc_" + nm] = 8.0 * xp.mean((f - xp.mean(f)) * CCC)
            out["proj_tg_velocity"] = 4.0 * (xp.mean(v[0] * SCC) - xp.mean(v[1] * CSC))
            out["proj_tg_velocity_over_V0"] = out["proj_tg_velocity"] / float(P["V0"])
        else:
            ub = xp.mean(v[0], axis=(0, 2))
            rb = xp.mean(rho, axis=(0, 2))
            ut = xp.mean(u[1], axis=(0, 2)) / rb                     # Favre mean u~
            Tb = xp.mean(T, axis=(0, 2))
            dub, dTb = xp.abs(dprof(ub)), xp.abs(dprof(Tb))
            for lay in LAYERS:
                j0, j1 = rows[lay]
                out["delta_omega_" + lay] = dU / xp.max(dub[j0:j1])
                out["delta_theta_" + lay] = xp.sum(rb[j0:j1] * (U1 - ut[j0:j1]) * (ut[j0:j1] - U2)) * dx / (
                    float(P["rho0"]) * dU ** 2)
                pos = front_positions(xp, Tb, j0, j1, levels, sgn[lay], dx)
                out["T_front_pos_" + lay] = pos
                out["T_front_width_" + lay] = xp.abs(pos[-1] - pos[0])
                out["T_front_width_maxgrad_" + lay] = abs(Th - Tc) / xp.max(dTb[j0:j1])
                for nm, f in (("v", v[1]), ("u", v[0]), ("rho", rho), ("T", T)):
                    out["A_%s_%s" % (nm, lay)] = layer_amplitudes(xp, f, (j0, j1), MASK, dx)
        return out, (rho, v, p, T, sp2, fr, fm)

    def _tier2(out, u, prims):
        rho, v, p, T, sp2, fr, fm = prims
        vh = F(v)                                                                 # (3, N, N, N//2+1)
        Gh = xp.stack([1j * KD[j] * vh[i] for i in range(3) for j in range(3)])
        G = iF(Gh)                                                                # G[3 i + j] = d_j v_i
        Gm = lambda i, j: G[3 * i + j]                                            # noqa: E731
        th = Gm(0, 0) + Gm(1, 1) + Gm(2, 2)
        om = xp.stack([Gm(2, 1) - Gm(1, 2), Gm(0, 2) - Gm(2, 0), Gm(1, 0) - Gm(0, 1)])
        om2 = xp.sum(om * om, axis=0)
        SS = sum((0.5 * (Gm(i, j) + Gm(j, i))) ** 2 for i in range(3) for j in range(3))
        Phi = mu * (2.0 * SS - (2.0 / 3.0) * th * th)                              # tau : grad u, pointwise
        sh = F(xp.stack([rho, p, T]))
        gr = iF(xp.stack([1j * KD[j] * sh[i] for i in range(3) for j in range(3)]))
        grho, gp, gT = gr[0:3], gr[3:6], gr[6:9]
        # viscous force D.tau = mu (Lap v + (1/3) D theta), curl of omega (both spectral)
        kv = sum(KD[j] * vh[j] for j in range(3))
        Fh = xp.stack([mu * (LAP * vh[i] - (1.0 / 3.0) * KD[i] * kv) for i in range(3)])
        omh = xp.stack([1j * (KD[1] * vh[2] - KD[2] * vh[1]), 1j * (KD[2] * vh[0] - KD[0] * vh[2]),
                        1j * (KD[0] * vh[1] - KD[1] * vh[0])])
        cw = iF(xp.stack([1j * (KD[1] * omh[2] - KD[2] * omh[1]), 1j * (KD[2] * omh[0] - KD[0] * omh[2]),
                          1j * (KD[0] * omh[1] - KD[1] * omh[0])]))
        Fv = iF(Fh)
        eps = xp.mean(Phi)
        pth = xp.mean(p * th)
        out.update(enstrophy=0.5 * xp.mean(om2), enstrophy_rho=0.5 * xp.mean(rho * om2), vorticity_max=xp.sqrt(xp.max(om2)),
                   theta_sq_mean=xp.mean(th * th), theta_mean=xp.mean(th), theta_min=xp.min(th), theta_max=xp.max(th),
                   eps=eps, eps_solenoidal=mu * xp.mean(om2), eps_dilatational=(4.0 / 3.0) * mu * xp.mean(th * th),
                   p_theta=pth)
        out["eps_split_residual"] = eps - out["eps_solenoidal"] - out["eps_dilatational"]
        out["eps_num"] = out["minus_dK_dt"] + pth - eps
        lam = kappa0 * T ** 3
        gT2 = xp.sum(gT * gT, axis=0)
        out.update(gradT_sq_mean=xp.mean(gT2), lam_gradT_sq_mean=xp.mean(lam * gT2),
                   lam_gradT_sq_over_T2_mean=xp.mean(lam * gT2 / (T * T)), Phi_over_T_mean=xp.mean(Phi / T),
                   heat_flux_max=xp.max(lam * xp.sqrt(gT2)))
        out["entropy_production_physical"] = out["lam_gradT_sq_over_T2_mean"] + out["Phi_over_T_mean"]
        # enstrophy budget (volume means)
        stretch = sum(om[i] * om[j] * Gm(i, j) for i in range(3) for j in range(3))
        B = xp.stack([grho[1] * gp[2] - grho[2] * gp[1], grho[2] * gp[0] - grho[0] * gp[2],
                      grho[0] * gp[1] - grho[1] * gp[0]]) / (rho * rho)
        B2 = xp.sum(B * B, axis=0)
        dvdt = (fm - v * fr) / rho
        out.update(ens_stretching=xp.mean(stretch), ens_compression=-xp.mean(om2 * th),
                   ens_advection=0.5 * xp.mean(om2 * th), ens_baroclinic=xp.mean(xp.sum(om * B, axis=0)),
                   ens_viscous=xp.mean(xp.sum((Fv / rho) * cw, axis=0)), dEns_dt=xp.mean(xp.sum(dvdt * cw, axis=0)),
                   baroclinic_rms=xp.sqrt(xp.mean(B2)), baroclinic_max=xp.sqrt(xp.max(B2)))
        out["ens_num"] = out["dEns_dt"] - (out["ens_stretching"] + out["ens_compression"] + out["ens_advection"] +
                                           out["ens_baroclinic"] + out["ens_viscous"])
        for nm, gg in (("dudx", Gm(0, 0)), ("dvdy", Gm(1, 1)), ("dwdz", Gm(2, 2))):
            m2 = xp.mean(gg * gg)
            out["skew_" + nm] = xp.mean(gg ** 3) / xp.maximum(m2, 1e-150) ** 1.5
            out["flat_" + nm] = xp.mean(gg ** 4) / xp.maximum(m2, 1e-150) ** 2
        if P["helmholtz"]:
            e_all = 0.5 * xp.sum(WZ * xp.sum(xp.abs(vh) ** 2, axis=0)) / N3 ** 2
            kdv = KF[0] * vh[0] + KF[1] * vh[1] + KF[2] * vh[2]
            e_dil = 0.5 * xp.sum(WZ * xp.abs(kdv) ** 2 * K2I) / N3 ** 2
            out.update(KE_u=0.5 * xp.mean(sp2), KE_u_spectral=e_all, KE_u_dil=e_dil, KE_u_sol=e_all - e_dil)
        return out

    def fn(u, fu, dt, tier2=True):
        out, prims = tier1(u, fu, dt)
        return _tier2(out, u, prims) if tier2 else out

    # ---- meta: units and cadence of every key (derived from the key set of a tiny dry evaluation would need a state;
    # the table below is the contract and the tests check it equals the produced key set)
    units = {}
    for k in TOTALS:
        units[k] = TOTAL_UNITS[k]
        if ref is not None:
            units[k + "_drift"] = TOTAL_UNITS[k]
    if ref is not None:
        for k in ("mass", "E_tot", "K", "E_int", "S"):
            units[k + "_drift_rel"] = "1"
    units.update(dmass_dt="M L^-3 t^-1", dmom_x_dt="M L^-2 t^-2", dmom_y_dt="M L^-2 t^-2", dmom_z_dt="M L^-2 t^-2",
                 dEtot_dt=U_POW, dK_dt=U_POW, minus_dK_dt=U_POW, dEint_dt=U_POW, dS_dt=U_ENT_RATE)
    for nm, un in (("rho", U_RHO), ("p", U_P), ("T", U_T), ("speed", U_VEL), ("mach", "1")):
        for st in ("min", "max", "mean", "rms", "std"):
            units["%s_%s" % (nm, st)] = un
    for k in ("cfl_acoustic", "cfl_acoustic_dirsum", "cfl_advective", "cfl_advective_dirsum", "cfl_viscous", "cfl_thermal",
              "diffusion_number_max"):
        units[k] = "1"
    units["probes"] = ("array (8, 6): columns rho [%s], u, v, w [%s], p [%s], T [%s]; rows = the 8 probe points"
                       % (U_RHO, U_VEL, U_P, U_T))
    if fam == "TG":
        for nm, un in (("T", U_T), ("rho", U_RHO), ("p", U_P), ("u", U_VEL), ("v", U_VEL), ("w", U_VEL)):
            units["amp111_" + nm] = un
        units.update(proj_ccc_T=U_T, proj_ccc_rho=U_RHO, proj_ccc_p=U_P, proj_tg_velocity=U_VEL,
                     proj_tg_velocity_over_V0="1")
    else:
        for lay in LAYERS:
            units.update({"delta_omega_" + lay: "L", "delta_theta_" + lay: "L",
                          "T_front_pos_" + lay: "L (array (3,): levels %s)" % ", ".join("%.6g" % c for c in levels),
                          "T_front_width_" + lay: "L", "T_front_width_maxgrad_" + lay: "L"})
            for nm, un in (("v", "L^1.5 t^-1"), ("u", "L^1.5 t^-1"), ("rho", "M L^-2.5"), ("T", "Th L^0.5")):
                units["A_%s_%s" % (nm, lay)] = un + " (array (%d, %d): kx/(2 pi) = 0..%d, kz/(2 pi) = 0..%d)" % (
                    kxm + 1, kzm + 1, kxm, kzm)
    t1_keys = set(units)
    t2 = dict(enstrophy="t^-2", enstrophy_rho="M L^-3 t^-2", vorticity_max="t^-1", theta_sq_mean="t^-2", theta_mean="t^-1",
              theta_min="t^-1", theta_max="t^-1", eps=U_POW, eps_solenoidal=U_POW, eps_dilatational=U_POW,
              eps_split_residual=U_POW, p_theta=U_POW, eps_num=U_POW, gradT_sq_mean="Th^2 L^-2",
              lam_gradT_sq_mean="M L^-1 t^-3 Th", lam_gradT_sq_over_T2_mean=U_ENT_RATE, Phi_over_T_mean=U_ENT_RATE,
              entropy_production_physical=U_ENT_RATE, heat_flux_max="M t^-3", ens_stretching="t^-3",
              ens_compression="t^-3", ens_advection="t^-3", ens_baroclinic="t^-3", ens_viscous="t^-3", dEns_dt="t^-3",
              ens_num="t^-3", baroclinic_rms="t^-2", baroclinic_max="t^-2")
    for nm in ("dudx", "dvdy", "dwdz"):
        t2["skew_" + nm] = "1"
        t2["flat_" + nm] = "1"
    if P["helmholtz"]:
        t2.update(KE_u="L^2 t^-2", KE_u_spectral="L^2 t^-2", KE_u_dil="L^2 t^-2", KE_u_sol="L^2 t^-2")
    units.update(t2)
    c2 = "every step" if P["tier2_every"] == 1 else "every 2 steps"
    cadence = {k: ("every step" if k in t1_keys else c2) for k in units}
    pts = np.asarray(probes, dtype=np.float64).reshape(-1, 3)
    info = dict(
        family=fam, N=N, gas=[g, R], mu=mu, kappa0=kappa0, cv=cv, cp=cp, params={k: v for k, v in P.items() if k != "ref"},
        population="every cell of the periodic unit box; KH layers: rows [0, N/2) = y in [0, 1/2) (lower), "
                   "[N/2, N) = y in [1/2, 1) (upper)",
        derivative_operator="Fourier spectral D_j = i k_j (Nyquist k = 0), rfftn/irfftn; ONE operator for all Tier 2 and "
                            "C6 derivatives; second derivatives D_j D_j",
        helmholtz="u_d^ = k (k.u^)/|k|^2 with full integer k (as grid_study.shell_spectra); KE of the velocity "
                  "(1/2 <|u|^2>, not density-weighted); k = 0 in the solenoidal part",
        probes=dict(points=pts.tolist(), placement="periodic trilinear interpolation from the cell centres (i+1/2)/N to "
                    "these physical points: the same physical point on every grid (interpolation error O(dx^2))",
                    order=["rho", "u", "v", "w", "p", "T"]),
        drift=("relative to params ref (totals_ref at t = 0)" if ref is not None else
               "NOT produced: no ref passed (pass ref = totals_ref(xp, u_t0, gas))"),
        rms="X_rms = sqrt(<X^2>), X_std = sqrt(<(X - <X>)^2>)",
        cfl="acoustic max(|u| + c) dt/dx and max(sum_i |u_i| + 3c) dt/dx; advective max|u| dt/dx and max sum_i |u_i| dt/dx; "
            "viscous max(mu/rho) dt/dx^2; thermal max(lambda/(rho c_p)) dt/dx^2; diffusion_number_max = max(lambda/(rho c_v)) "
            "dt/dx^2 (per direction; the 3-D explicit bound multiplies by 6)",
        ke_budget="eps_num = -dK/dt + <p theta> - eps, dK/dt = <u . f_m - |u|^2 f_rho / 2> (exact semi-discrete rate of the "
                  "operator f); eps = <tau : grad u>, split eps_solenoidal = mu<|omega|^2>, eps_dilatational = (4/3) mu<theta^2>",
        enstrophy_budget="dEns_dt = <omega . curl(du/dt)> exact semi-discrete (du/dt = (f_m - u f_rho)/rho) = ens_stretching "
                         "<omega.(omega.grad)u> + ens_compression -<|omega|^2 theta> + ens_advection <|omega|^2 theta>/2 "
                         "(= -<u.grad(|omega|^2/2)>) + ens_baroclinic <omega.(grad rho x grad p)/rho^2> + ens_viscous "
                         "<omega.curl(div tau/rho)> + ens_num (the remainder)",
        entropy="S = <rho s>, s = c_v ln(p / rho^gamma); dS_dt exact semi-discrete from fu; "
                "entropy_production_physical = <lambda|grad T|^2/T^2> + <tau:grad u / T>",
        tier2_every=P["tier2_every"])
    if fam == "TG":
        info["c5"] = ("amp111_X = sqrt(8 sum over the 8 modes (+-1,+-1,+-1) |X^|^2), X^ = DFT/N^3 (= A for A cos cos cos); "
                      "proj_ccc_X = 8<(X - <X>) cos cos cos>; proj_tg_velocity = 4(<u sin cos cos> - <v cos sin cos>) "
                      "(= V0 for the TG initial velocity), phases at the cell centres")
    else:
        info["c6"] = dict(
            delta_omega="dU / max over the half of |d<u>/dy| (plain x-z mean, spectral 1-D derivative)",
            delta_theta="(1/(rho0 dU^2)) sum over the half <rho>(U1 - u~)(u~ - U2) dy, u~ = <rho u>/<rho> (Vreman 1996); "
                        "U1 = %r, U2 = %r, rho0 = %r (params)" % (U1, U2, float(P["rho0"])),
            fronts="positions of <T> = levels %r per half: y_lo + measure{sgn(<T> - c) < 0} of the piecewise-linear "
                   "interpolant (exact crossing for a monotone profile); width = |pos(last) - pos(first)|; "
                   "width_maxgrad = |T_hot - T_cold| / max|d<T>/dy|" % (levels,),
            amplitudes="A(kx,kz) = sqrt(integral over the half of sum_{+-kx,+-kz} |X^(kx,y,kz)|^2 dy), X^ = 2-D DFT over "
                       "(x, z) / N^2, plane mean included at (0,0); Parseval: the full set sums to integral <X^2>_xz dy")
    tier = {k: (1 if k in t1_keys else 2) for k in units}
    items = {"C1.totals": ["mass", "mom_x", "mom_y", "mom_z", "E_tot", "dmass_dt", "dmom_x_dt", "dmom_y_dt", "dmom_z_dt",
                           "dEtot_dt"],
             "C1.drift": [k for k in units if k.endswith("_drift") or k.endswith("_drift_rel")],
             "C1.K_Eint": ["K", "E_int", "dK_dt", "dEint_dt"], "C1.entropy": ["S", "dS_dt"],
             "C1.stats": ["%s_%s" % (a, b) for a in ("rho", "p", "T", "speed", "mach") for b in ("min", "max", "mean", "rms", "std")],
             "C1.cfl": ["cfl_acoustic", "cfl_acoustic_dirsum", "cfl_advective", "cfl_advective_dirsum", "cfl_viscous",
                        "cfl_thermal"],
             "C1.heatnum": ["diffusion_number_max"], "C1.probes": ["probes"],
             "C2.enstrophy": ["enstrophy", "enstrophy_rho", "vorticity_max"],
             "C2.dilatation": ["theta_sq_mean", "theta_mean", "theta_min", "theta_max"],
             "C2.eps_split": ["eps", "eps_solenoidal", "eps_dilatational", "eps_split_residual"], "C2.pdil": ["p_theta"],
             "C2.ke_budget": ["minus_dK_dt", "p_theta", "eps", "eps_num"],
             "C2.thermal": ["gradT_sq_mean", "lam_gradT_sq_mean", "lam_gradT_sq_over_T2_mean", "Phi_over_T_mean",
                            "heat_flux_max", "entropy_production_physical"],
             "C2.enstrophy_budget": ["ens_stretching", "ens_compression", "ens_advection", "ens_baroclinic", "ens_viscous",
                                     "dEns_dt", "ens_num"],
             "C2.baroclinic": ["baroclinic_rms", "baroclinic_max"],
             "C2.skew_flat": ["%s_%s" % (a, b) for a in ("skew", "flat") for b in ("dudx", "dvdy", "dwdz")],
             "C2.helmholtz": ["KE_u", "KE_u_spectral", "KE_u_sol", "KE_u_dil"] if P["helmholtz"] else []}
    missing = {}
    if ref is None:
        missing["C1.drift"] = "no ref passed: pass params ref = totals_ref(xp, u_at_t0, gas), computed once at t = 0"
    if not P["helmholtz"]:
        missing["C2.helmholtz"] = "switched off by params helmholtz=False"
    if fam == "TG":
        items["C5.modes"] = [k for k in units if k.startswith("amp111_") or k.startswith("proj_")]
    else:
        items["C6.thickness"] = ["%s_%s" % (a, l) for l in LAYERS for a in ("delta_omega", "delta_theta")]
        items["C6.fronts"] = ["%s_%s" % (a, l) for l in LAYERS for a in ("T_front_pos", "T_front_width",
                                                                          "T_front_width_maxgrad")]
        items["C6.A_kxkz"] = ["A_%s_%s" % (a, l) for l in LAYERS for a in ("v", "u", "rho", "T")]
        if Th == Tc:
            missing["C6.fronts"] = "T_hot == T_cold (uniform T): the front levels are degenerate; keys kept, values meaningless"
    items = {k: v for k, v in items.items() if v}
    meta = dict(units=units, cadence=cadence, tier=tier, items=items, missing=missing, runner_slots=dict(RUNNER_SLOTS),
                info=info)
    return fn, meta
