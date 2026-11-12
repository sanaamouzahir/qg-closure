"""rec_fields.py -- Tier 3 field recorder of the truth runs (TRUTH_RUNS_SPEC.md C3, C5 mirror residuals, C6 profiles,
symmetry residuals and layer KE budget).  Record only: raw float64 arrays (slices float32), no plots.

    fn, meta = make_field_recorder(xp, N, gas, mu, kappa0, case, **params)
    out = fn(u)            u: conserved state (5, N, N, N) = (rho, rho u, rho v, rho w, E), axes (x, y, z), cell centres
    out = fn(u, fu)        fu: the run's semi-discrete right-hand side f(u) (same layout); adds the measured d/dt of the
                           layer turbulent KE and the budget residual (otherwise those two keys are NaN, see meta notes)

xp = numpy or jax.numpy (with jax.numpy the returned fn is jax.jit-compiled; the run must have x64 enabled).
case = the FAMILY, "TG" or "KH" ("TGV" / "TGC" map to "TG").  params (never hard-coded): dU=1.0, T_cold=1.0, T_hot=4.0,
rho0=1.0, y_layers=(0.25, 0.75), V0=0.35, L_ref=1/(2 pi), delta=0.03 (KH tanh half-thickness; delta_omega = 2 delta),
hist_ranges=None (dict name -> (lo, hi) overriding the config-derived ranges).
meta = {"units": {key: units}, "cadence": {key: "tier3"}, "static": {name: array}, "static_units": {name: units},
        "notes": {topic: text}, "items": {spec item id: [keys]}, "missing": {item id: reason}, "external": [keys]}.
Every key of out is in meta["units"] and meta["cadence"]; units/cadence/items also list meta["external"] = the shell
spectra keys (gs.SHELL_KEYS + gs.SHELL_SCALARS) and meta_mode_count, which grid_study.make_diag writes, not fn.

Population: every cell of the periodic unit box (no mask exists for these cases).
Units: code units of the case JSON (box length 1).  Legend: M mass, L length, t time, K temperature.
Derivatives: 2nd-order central differences, periodic (the grid_study / P3 diagnostics convention); every derivative
here (omega, theta, grad T, grad u, d/dy of profiles) uses it.

Shared routines are IMPORTED from grid_study (shell_grid, shell_spectra, mode_count, kh_slab_rows), never copied.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import grid_study as gs  # noqa: E402

FAMILY = {"TG": "TG", "TGV": "TG", "TGC": "TG", "KH": "KH"}
DEFAULTS = dict(dU=1.0, T_cold=1.0, T_hot=4.0, rho0=1.0, y_layers=(0.25, 0.75), V0=0.35, L_ref=1.0 / (2.0 * math.pi),
                delta=0.03, hist_ranges=None)
PRIM = ("rho", "u", "v", "w", "p", "T")
SLICE_FIELDS = ("rho", "u", "v", "w", "p", "T", "omega_x", "omega_y", "omega_z", "theta")
HIST_FIELDS = ("rho", "T", "p", "Mach", "theta", "omega_mag")
N_BINS = 200

U_RHO, U_VEL, U_P, U_T = "M L^-3", "L t^-1", "M L^-1 t^-2", "K"
U_S = "L^2 t^-2 K^-1"
UNITS_PRIM = {"rho": U_RHO, "u": U_VEL, "v": U_VEL, "w": U_VEL, "p": U_P, "T": U_T,
              "omega_x": "t^-1", "omega_y": "t^-1", "omega_z": "t^-1", "theta": "t^-1", "omega_mag": "t^-1",
              "Mach": "1"}
U_KEB = "M L^-1 t^-3"                     # rate of energy per volume
SHELL_UNITS = {"E_u": "L^2 t^-2 per shell", "enstrophy_spectrum": "t^-2 per shell", "E_uu": "L^2 t^-2 per shell",
               "E_vv": "L^2 t^-2 per shell", "E_ww": "L^2 t^-2 per shell", "E_dilatational": "t^-2 per shell",
               "E_sqrtrho_u": "M L^-1 t^-2 per shell", "E_T": "K^2 per shell", "E_rho": "M^2 L^-6 per shell",
               "E_p": "M^2 L^-2 t^-4 per shell", "E_entropy": "L^4 t^-4 K^-2 per shell",
               "E_Etot": "M^2 L^-2 t^-4 per shell", "E_mom": "M^2 L^-4 t^-2 per shell", "E_u_sol": "L^2 t^-2 per shell",
               "E_u_dil": "L^2 t^-2 per shell", "enstrophy_spectral": "t^-2"}


def _tag(y):
    return "y%03d" % int(round(1000 * y)) if abs(1000 * y - round(1000 * y)) < 1e-9 else ("y%.6g" % y).replace(".", "p")


def hist_ranges(fam, gas, P):
    """fixed histogram ranges from the case config (params), identical on every grid; never from the data.
    TG: T_ref = T_cold, p_ref = rho0 R T_ref; rho [0, 4 rho0] (IC 0.67..2 rho0), T [0, 3 T_ref] (IC 0.5..1.5),
        p [0, 2.5 p_ref], Mach [0, 2], theta +-50 V0/L_ref, |omega| [0, 100 V0/L_ref].
    KH: rho_cold = rho0 (largest IC density), rho [0, 2 rho0], T [0, 2 max(T_hot, T_cold)], p [0, 2.5 rho0 R T_cold],
        Mach [0, 2], theta +-10 dU/delta_omega, |omega| [0, 20 dU/delta_omega], delta_omega = 2 delta.
    Values outside a range are COUNTED in <name>_under / <name>_over, never dropped."""
    R = gas[1]
    if fam == "TG":
        s = P["V0"] / P["L_ref"]
        Tr = P["T_cold"]
        r = dict(rho=(0.0, 4.0 * P["rho0"]), T=(0.0, 3.0 * Tr), p=(0.0, 2.5 * P["rho0"] * R * Tr), Mach=(0.0, 2.0),
                 theta=(-50.0 * s, 50.0 * s), omega_mag=(0.0, 100.0 * s))
    else:
        s = P["dU"] / (2.0 * P["delta"])
        r = dict(rho=(0.0, 2.0 * P["rho0"]), T=(0.0, 2.0 * max(P["T_hot"], P["T_cold"])),
                 p=(0.0, 2.5 * P["rho0"] * R * P["T_cold"]), Mach=(0.0, 2.0), theta=(-10.0 * s, 10.0 * s),
                 omega_mag=(0.0, 20.0 * s))
    if P.get("hist_ranges"):
        r.update({k: tuple(float(x) for x in v) for k, v in P["hist_ranges"].items()})
    return {k: (float(a), float(b)) for k, (a, b) in r.items()}


def y_interp_weights(N, y):
    """linear interpolation between the two cell-centre rows straddling height y (y_j = (j + 1/2)/N, periodic):
    returns (j0, j1, w) with f(y) = (1 - w) f[j0] + w f[j1].  On grids with N % 4 == 0 the heights 0.25, 0.5, 0.75 are
    cell faces, so w = 1/2 (the two-row average) on every such grid."""
    jf = y * N - 0.5
    j0 = int(math.floor(jf + 1e-12))
    w = jf - j0
    if abs(w) < 1e-12:
        w = 0.0
    return j0 % N, (j0 + 1) % N, float(w)


def make_field_recorder(xp, N, gas, mu, kappa0, case, **params):
    fam = FAMILY.get(str(case).upper())
    if fam is None:
        raise ValueError("case must be the family TG or KH (or TGV/TGC), got %r" % (case,))
    P = dict(DEFAULTS)
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError("unknown params %s" % sorted(unknown))
    P.update(params)
    if N % 2:
        raise ValueError("N must be even (mid-planes are cell faces)")
    if fam == "KH" and N % 4:
        raise ValueError("KH needs N % 4 == 0 (symmetry (b) shifts x by 1/4)")
    g, R = float(gas[0]), float(gas[1])
    cv = R / (g - 1.0)
    mu, kappa0 = float(mu), float(kappa0)
    dx = 1.0 / N
    grid = gs.shell_grid(xp, N)
    nb = grid[4]
    heights = tuple(sorted(set([float(y) for y in P["y_layers"]] + [0.5])))
    hw = [y_interp_weights(N, y) for y in heights]
    HR = hist_ranges(fam, gas, P)
    h = N // 2
    is_np = getattr(xp, "__name__", "") == "numpy"

    def d(a, ax):
        return (xp.roll(a, -1, axis=ax) - xp.roll(a, 1, axis=ax)) / (2.0 * dx)

    def dy1(prof):                       # d/dy of a y-profile, same central stencil
        return (xp.roll(prof, -1) - xp.roll(prof, 1)) / (2.0 * dx)

    def pav(a):                          # plane average over x and z -> profile in y
        return xp.mean(a, axis=(0, 2))

    def at_y(a, j0, j1, w):              # (x, z) plane at the interpolated height
        return (1.0 - w) * a[:, j0, :] + w * a[:, j1, :]

    def onesided(a2, n):                 # |rfft|^2 / n^2 -> one-sided Parseval weights (sum = mean square)
        wts = xp.asarray([1.0] + [2.0] * (n // 2 - 1) + [1.0])
        return a2 * wts

    def res(r):
        return xp.max(xp.abs(r)), xp.sqrt(xp.mean(r * r))

    def fn(u, fu=None):
        rho = u[0]
        vel = u[1:4] / rho
        p = (g - 1.0) * (u[4] - 0.5 * rho * xp.sum(vel * vel, axis=0))
        T = p / (rho * R)
        F = dict(rho=rho, u=vel[0], v=vel[1], w=vel[2], p=p, T=T)
        G = [[d(vel[i], j) for j in range(3)] for i in range(3)]          # G[i][j] = d u_i / d x_j
        th = G[0][0] + G[1][1] + G[2][2]
        om = (G[2][1] - G[1][2], G[0][2] - G[2][0], G[1][0] - G[0][1])
        F.update(omega_x=om[0], omega_y=om[1], omega_z=om[2], theta=th)
        omm = xp.sqrt(om[0] ** 2 + om[1] ** 2 + om[2] ** 2)
        c = xp.sqrt(g * p / rho)
        mach = xp.sqrt(xp.sum(vel * vel, axis=0)) / c
        out = {}
        # ---- C3 shell spectra: NOT emitted here; grid_study.make_diag already writes every key of
        # gs.SHELL_KEYS + gs.SHELL_SCALARS (and meta_mode_count) to the same spectra.npz (no FFTs computed twice)
        # ---- C3 1-D spectra along x and z at interpolated heights
        for y, (j0, j1, w) in zip(heights, hw):
            t = _tag(y)
            for nm in PRIM:
                pl = at_y(F[nm], j0, j1, w)                                   # (x, z)
                ax_ = xp.abs(xp.fft.rfft(pl, axis=0) / N) ** 2                # (kx, z)
                az_ = xp.abs(xp.fft.rfft(pl, axis=1) / N) ** 2                # (x, kz)
                out["E1x_%s_%s" % (nm, t)] = onesided(xp.mean(ax_, axis=1), N)
                out["E1z_%s_%s" % (nm, t)] = onesided(xp.mean(az_, axis=0), N)
        # ---- C3 slices (float32): planes are cell faces on even N -> two-cell average
        for lab, ax, i0, i1 in (("x0p5", 0, h - 1, h), ("y0p5", 1, h - 1, h), ("z0p5", 2, h - 1, h), ("x0", 0, N - 1, 0)):
            sl = [0.5 * (xp.take(F[nm], i0, axis=ax) + xp.take(F[nm], i1, axis=ax)) for nm in SLICE_FIELDS]
            out["slice_" + lab] = xp.stack(sl).astype(xp.float32)
        # ---- C3 histograms, fixed ranges
        HF = dict(rho=rho, T=T, p=p, Mach=mach, theta=th, omega_mag=omm)
        for nm in HIST_FIELDS:
            lo, hi = HR[nm]
            x = HF[nm].ravel()
            cnt, _ = xp.histogram(x, bins=N_BINS, range=(lo, hi))
            out["hist_" + nm] = cnt.astype(xp.float64)
            out["hist_%s_under" % nm] = xp.sum(x < lo).astype(xp.float64)
            out["hist_%s_over" % nm] = xp.sum(x > hi).astype(xp.float64)
        if fam == "TG":
            # ---- C5 mirror residuals: cell i <-> N-1-i is x -> 1-x exactly on the cell centres
            for nm, ax in (("u", 0), ("v", 1), ("w", 2)):
                r = F[nm] + xp.flip(F[nm], axis=ax)
                out["mirror_%s_odd_%s_max" % (nm, "xyz"[ax])], out["mirror_%s_odd_%s_l2" % (nm, "xyz"[ax])] = res(r)
            for nm in ("rho", "T", "p"):
                for ax in range(3):
                    r = F[nm] - xp.flip(F[nm], axis=ax)
                    out["mirror_%s_even_%s_max" % (nm, "xyz"[ax])], out["mirror_%s_even_%s_l2" % (nm, "xyz"[ax])] = res(r)
        else:
            # ---- C6 symmetry residuals (a), (b), (c), each field of PRIM
            for nm in PRIM:
                f = F[nm]
                ra = f - xp.roll(f, -h, axis=0)                               # f(x + 1/2)
                sb = -1.0 if nm == "v" else 1.0
                rb = f - sb * xp.flip(xp.roll(f, -(N // 4), axis=0), axis=1)  # f(x + 1/4, 1 - y), v -> -v
                sc = -1.0 if nm == "w" else 1.0
                rc = f - sc * xp.flip(f, axis=2)                              # f(x, y, 1 - z), w -> -w
                for lab, r in (("a", ra), ("b", rb), ("c", rc)):
                    out["sym%s_%s_max" % (lab, nm)], out["sym%s_%s_l2" % (lab, nm)] = res(r)
            # ---- C6 plane averages vs y
            rb_ = pav(rho)
            for nm in PRIM:
                out["prof_mean_" + nm] = pav(F[nm])
                fp_ = F[nm] - pav(F[nm])[None, :, None]                          # two-pass (no cancellation)
                out["prof_rms_" + nm] = xp.sqrt(pav(fp_ * fp_))
            fav = {nm: pav(rho * F[nm]) / rb_ for nm in ("u", "v", "w", "T")}
            for nm in ("u", "v", "w", "T"):
                out["prof_favre_" + nm] = fav[nm]
                fpp = F[nm] - fav[nm][None, :, None]
                out["prof_favre_rms_" + nm] = xp.sqrt(pav(rho * fpp * fpp) / rb_)
            upp = [F[nm] - fav[nm][None, :, None] for nm in ("u", "v", "w")]
            Tpp = T - fav["T"][None, :, None]
            upr = [F[nm] - pav(F[nm])[None, :, None] for nm in ("u", "v", "w")]
            for lab, i, j in (("uv", 0, 1), ("uu", 0, 0), ("vv", 1, 1), ("ww", 2, 2)):
                out["prof_favre_stress_" + lab] = pav(rho * upp[i] * upp[j])         # <rho u_i'' u_j''>
                out["prof_reynolds_stress_" + lab] = pav(upr[i] * upr[j])            # <u_i' u_j'>
            out["prof_turb_heat_flux_vT"] = pav(rho * upp[1] * Tpp)                   # <rho v'' T''>
            lam = kappa0 * T ** 3
            out["prof_lambda_dTdy"] = pav(lam * d(T, 1))
            tau = [[mu * (G[i][j] + G[j][i] - (2.0 / 3.0 if i == j else 0.0) * th) for j in range(3)] for i in range(3)]
            out["prof_visc_dissipation"] = pav(sum(tau[i][j] * G[i][j] for i in range(3) for j in range(3)))
            out["prof_p_theta"] = pav(p * th)
            # ---- C6 layer turbulent-KE budget vs y (Favre; x, z homogeneous)
            ut = [fav["u"], fav["v"], fav["w"]]
            dut = [dy1(a) for a in ut]
            Rij = [pav(rho * upp[i] * upp[1]) for i in range(3)]                       # <rho u_i'' v''>
            prod = -(Rij[0] * dut[0] + Rij[1] * dut[1] + Rij[2] * dut[2])
            tau_m = [pav(tau[i][1]) for i in range(3)]                                 # <tau_iy>
            eps = (pav(sum(tau[i][j] * G[i][j] for i in range(3) for j in range(3)))
                   - sum(tau_m[i] * dut[i] for i in range(3)))                         # <tau_ij d_j u_i''>
            pm = pav(p)
            pdil = pav(p * th) - pm * pav(th)                                          # <p' theta''>
            q2 = upp[0] ** 2 + upp[1] ** 2 + upp[2] ** 2
            flux_tke = pav(0.5 * rho * q2 * upp[1])
            flux_p = pav((p - pm[None, :, None]) * upp[1])
            flux_visc = -pav(sum(tau[i][1] * upp[i] for i in range(3)))
            transport = -dy1(flux_tke + flux_p + flux_visc)
            vbar = [pav(vel[i]) - ut[i] for i in range(3)]                              # <u_i''>
            massflux = sum(vbar[i] * dy1(tau_m[i]) for i in range(3)) - vbar[1] * dy1(pm)
            Kt = pav(0.5 * rho * q2)                                                    # <rho> k~
            conv = -dy1(ut[1] * Kt)
            out.update(keb_production=prod, keb_dissipation=eps, keb_pressure_dilatation=pdil, keb_transport=transport,
                       keb_transport_flux_tke=flux_tke, keb_transport_flux_pressure=flux_p,
                       keb_transport_flux_viscous=flux_visc, keb_mass_flux=massflux, keb_mean_convection=conv,
                       keb_rhok=Kt, keb_rhs_sum=conv + prod - eps + pdil + transport + massflux)
            if fu is None:
                nan = xp.full((N,), float("nan"))
                out.update(keb_dKt_dt=nan, keb_residual=nan)
            else:
                fr, fm = fu[0], fu[1:4]
                dK = pav(xp.sum(vel * fm, axis=0) - 0.5 * xp.sum(vel * vel, axis=0) * fr)
                fmm = [pav(fm[i]) for i in range(3)]
                dKm = sum(ut[i] * fmm[i] for i in range(3)) - 0.5 * (ut[0] ** 2 + ut[1] ** 2 + ut[2] ** 2) * pav(fr)
                out.update(keb_dKt_dt=dK - dKm, keb_residual=dK - dKm - out["keb_rhs_sum"])
        return out

    # ---------------------------------------------------------------- meta (units and cadence for every key)
    EXTERNAL = tuple(gs.SHELL_KEYS) + tuple(gs.SHELL_SCALARS) + ("meta_mode_count",)
    assert set(gs.SHELL_KEYS) | set(gs.SHELL_SCALARS) == set(SHELL_UNITS), "SHELL_UNITS out of step with grid_study"
    units = dict(SHELL_UNITS, meta_mode_count="modes per shell (sums to N^3)")
    for y in heights:
        for nm in PRIM:
            for a in ("x", "z"):
                units["E1%s_%s_%s" % (a, nm, _tag(y))] = "(%s)^2 per wavenumber" % UNITS_PRIM[nm]
    for lab in ("x0p5", "y0p5", "z0p5", "x0"):
        units["slice_" + lab] = "per field, stacked in static slice_fields order: " + ", ".join(
            "%s [%s]" % (nm, UNITS_PRIM[nm]) for nm in SLICE_FIELDS)
    for nm in HIST_FIELDS:
        units["hist_" + nm] = units["hist_%s_under" % nm] = units["hist_%s_over" % nm] = "cell count"
    if fam == "TG":
        for nm, ax in (("u", "x"), ("v", "y"), ("w", "z")):
            for s in ("max", "l2"):
                units["mirror_%s_odd_%s_%s" % (nm, ax, s)] = UNITS_PRIM[nm]
        for nm in ("rho", "T", "p"):
            for ax in "xyz":
                for s in ("max", "l2"):
                    units["mirror_%s_even_%s_%s" % (nm, ax, s)] = UNITS_PRIM[nm]
    else:
        for nm in PRIM:
            for lab in "abc":
                for s in ("max", "l2"):
                    units["sym%s_%s_%s" % (lab, nm, s)] = UNITS_PRIM[nm]
            units["prof_mean_" + nm] = units["prof_rms_" + nm] = UNITS_PRIM[nm]
        for nm in ("u", "v", "w", "T"):
            units["prof_favre_" + nm] = units["prof_favre_rms_" + nm] = UNITS_PRIM[nm]
        for lab in ("uv", "uu", "vv", "ww"):
            units["prof_favre_stress_" + lab] = "M L^-1 t^-2"
            units["prof_reynolds_stress_" + lab] = "L^2 t^-2"
        units["prof_turb_heat_flux_vT"] = "M L^-2 t^-1 K"
        units["prof_lambda_dTdy"] = "M t^-3"
        units["prof_visc_dissipation"] = U_KEB
        units["prof_p_theta"] = U_KEB
        for k in ("production", "dissipation", "pressure_dilatation", "transport", "mass_flux", "mean_convection",
                  "rhs_sum", "dKt_dt", "residual"):
            units["keb_" + k] = U_KEB
        for k in ("tke", "pressure", "viscous"):
            units["keb_transport_flux_" + k] = "M t^-3"
        units["keb_rhok"] = "M L^-1 t^-2"
    cadence = {k: "tier3" for k in units}
    import numpy as _np
    mc = _np.asarray(gs.mode_count(_np, gs.shell_grid(_np, N)))
    static = dict(k_shell=2.0 * math.pi * _np.arange(nb), mode_count=mc, k_1d=2.0 * math.pi * _np.arange(N // 2 + 1),
                  y_heights=_np.asarray(heights), y_interp=_np.asarray([[j0, j1, w] for j0, j1, w in hw]),
                  slice_fields=_np.asarray(SLICE_FIELDS), y_cells=(_np.arange(N) + 0.5) / N)
    static_units = dict(k_shell="L^-1 (2 pi x shell index)", mode_count="modes per shell (sums to N^3)",
                        k_1d="L^-1", y_heights="L", y_interp="[j0, j1, w]: f = (1-w) f[j0] + w f[j1]",
                        slice_fields="names", y_cells="L")
    for nm in HIST_FIELDS:
        lo, hi = HR[nm]
        static["hist_edges_" + nm] = _np.linspace(lo, hi, N_BINS + 1)
        static_units["hist_edges_" + nm] = UNITS_PRIM[nm]
    notes = dict(
        units_legend="code units of the case JSON (box length 1): M mass, L length, t time, K temperature",
        population="every cell of the periodic unit box; no mask exists for these cases",
        derivatives="2nd-order central differences, periodic, for omega, theta, grad u, grad T and d/dy of profiles",
        shell_spectra="grid_study.shell_spectra (imported): velocity E_u, sqrt(rho) u E_sqrtrho_u, solenoidal E_u_sol, "
                      "dilatational E_u_dil, rho, p, T, entropy s = c_v ln(p/rho^gamma) E_entropy, momentum E_mom; "
                      "mode count per shell in static mode_count.  These keys (meta['external']) are WRITTEN BY "
                      "grid_study.make_diag into the same spectra.npz, not by fn; they are listed in units, cadence "
                      "and items so the manifest ticks C3.spectra3d / C3.modecount",
        spectra_1d="E1x / E1z: one-sided (weights 1, 2, ..., 2, 1) so sum over k = mean square over the plane; "
                   "k = 0 kept (holds the line mean); averaged over z (E1x) or x (E1z); fields rho u v w p T",
        y_interpolation="heights %s; linear interpolation between the two cell-centre rows y_j = (j+1/2)/N straddling "
                        "y (static y_interp); for N %% 4 == 0 these heights are cell faces, so it is the two-row "
                        "average on every grid" % (list(heights),),
        slices="float32; planes x = 1/2, y = 1/2, z = 1/2 and x = 0 are cell faces on even N; the plane value is the "
               "average of the two adjacent cells (linear interpolation to the face); array (10, n1, n2) in the order "
               "of static slice_fields, remaining axes in (x, y, z) order",
        histograms="%d bins; ranges from the case params, not the data: %s; out-of-range cells counted in "
                   "_under / _over" % (N_BINS, HR),
        mirror_TG="C5: max |r| and sqrt(mean r^2); r = u + u(1-x), v + v(1-y), w + w(1-z), f - f(flip) for rho, T, "
                  "p in each of x, y, z; flip = cell i <-> N-1-i (exact on cell centres)",
        symmetry_KH="C6: (a) f - f(x+1/2); (b) f - s f(x+1/4, 1-y) with s = -1 for v; (c) f - s f(x, y, 1-z) with "
                    "s = -1 for w; fields rho u v w p T; max |r| and sqrt(mean r^2)",
        profiles_KH="plane averages over x and z vs y (static y_cells); Favre f~ = <rho f>/<rho>; f'' = f - f~; "
                    "rms = sqrt(<(f - <f>)^2>); Favre rms = sqrt(<rho f''^2>/<rho>); stresses <rho u_i'' u_j''> "
                    "and <u_i' u_j'>; heat flux <rho v'' T''>; lambda = kappa0 T^3; dissipation <tau_ij d_j u_i>, "
                    "tau = mu (d_j u_i + d_i u_j - 2/3 theta delta_ij) (bulk viscosity 0)",
        ke_budget_KH="Favre turbulent KE <rho> k~ = <rho u_i''u_i''>/2 (keb_rhok): d/dt = mean_convection + production "
                     "- dissipation + pressure_dilatation + transport + mass_flux (= keb_rhs_sum); production = "
                     "-<rho u_i''v''> d u_i~/dy; dissipation = <tau_ij d_j u_i''>; pressure_dilatation = <p' theta>; "
                     "transport = -d/dy(<rho q''^2 v''>/2 + <p' v''> - <tau_iy u_i''>); mass_flux = <u_i''> d<tau_iy>/dy "
                     "- <v''> d<p>/dy; mean_convection = -d/dy(v~ <rho> k~).  keb_dKt_dt = the measured rate from "
                     "the run's f(u) (exact semi-discrete: <u.f_m - |u|^2 f_rho/2> minus the mean-flow part); "
                     "keb_residual = keb_dKt_dt - keb_rhs_sum (numerical + O(dx^2) part).  Both NaN when fn is "
                     "called without fu",
        family=fam, params={k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()})
    ks = list(units)
    items = {"C3.spectra3d": [k for k in ks if k in SHELL_UNITS], "C3.modecount": ["meta_mode_count"],
             "C3.spectra1d": [k for k in ks if k.startswith("E1")], "C3.slices": [k for k in ks if k.startswith("slice_")],
             "C3.hist": [k for k in ks if k.startswith("hist_")]}
    missing = {}
    if fam == "TG":
        items["C5.mirror"] = [k for k in ks if k.startswith("mirror_")]
        for it in ("C6.profiles", "C6.symmetry", "C6.ke_budget_y"):
            missing[it] = "not applicable: Kelvin-Helmholtz item, this run is the TG family"
    else:
        items["C6.profiles"] = [k for k in ks if k.startswith("prof_")]
        items["C6.symmetry"] = [k for k in ks if k.startswith("sym")]
        items["C6.ke_budget_y"] = [k for k in ks if k.startswith("keb_")]
        missing["C5.mirror"] = "not applicable: Taylor-Green item, this run is the KH family"
    assert sorted(sum(items.values(), [])) == sorted(ks)
    meta = dict(units=units, cadence=cadence, static=static, static_units=static_units, notes=notes, items=items,
                missing=missing, external=list(EXTERNAL))
    if not is_np:
        import jax
        return jax.jit(fn), meta
    return fn, meta
