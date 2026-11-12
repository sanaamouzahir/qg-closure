"""test_rec_steps.py -- laptop tests of rec_steps.make_step_recorder (truth runs, spec C1 / C2 / C5 / C6), on the shared toy.

    <python with jax> -B test_rec_steps.py [--timing]        (or: pytest test_rec_steps.py)
Every recorded quantity is checked against an INDEPENDENT numpy computation (dense DFT-matrix derivatives instead of FFTs,
explicit stress tensor and curls instead of skew-adjoint shortcuts, scipy trilinear interpolation, direct Fourier sums,
np.interp front crossings, finite differences in time for the rates).  Identities: the KE budget closes on an exact
(kinetic-energy-preserving split-form) toy RHS and eps_num recovers a known added damping; entropy never decreases on a
dissipative toy (conserved-variable Laplacian, explicit Euler); Parseval of A(kx,kz); sol + dil = total KE; recorded
enstrophy = grid_study.shell_spectra's enstrophy_spectral.  jax (jit, both tier2 variants) == numpy.  --timing: one call
at 64^3 on CPU (numpy and jax-jit) against the spec's 10 %-of-a-step rule.
Population: every cell of the periodic unit box; KH layers = rows [0, N/2) and [N/2, N).
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rec_steps as rs                                        # noqa: E402
import toy_fixture as tf                                      # noqa: E402

GAS = tf.GAS_TRUTH
MU, NU_LAP = 1e-2, 0.01                                        # mu large enough that eps is not round-off sized
KAPPA = {"TG": 0.05, "KH": 3e-3}
N = 32


# ------------------------------------------------------------------------------------------- independent numpy reference
def dmat(N):
    """dense spectral first-derivative matrix (Nyquist term dropped), from explicit complex exponentials (no FFT)"""
    m = np.fft.fftfreq(N, 1.0 / N)
    if N % 2 == 0:
        m[N // 2] = 0.0
    k = 2.0 * np.pi * m
    j = np.arange(N) / N
    d = j[:, None] - j[None, :]
    return np.real(np.einsum("m,jlm->jl", 1j * k, np.exp(1j * k[None, None, :] * d[:, :, None]))) / N


def Dax(Dm, f, a):
    return np.moveaxis(np.tensordot(Dm, f, axes=([1], [a])), 0, a)


def prim(u):
    g, R = GAS
    rho = u[0]
    vx, vy, vz = u[1] / rho, u[2] / rho, u[3] / rho
    p = (g - 1.0) * (u[4] - 0.5 * (u[1] * vx + u[2] * vy + u[3] * vz))
    return rho, np.stack([vx, vy, vz]), p, p / (rho * R)


def S_total(u):
    g, R = GAS
    rho, v, p, T = prim(u)
    return math.fsum((rho * (R / (g - 1.0)) * np.log(p / rho ** g)).ravel()) / rho.size


def K_total(u):
    rho, v, p, T = prim(u)
    return math.fsum((0.5 * rho * (v ** 2).sum(0)).ravel()) / rho.size


def curl(Dm, a):
    return np.stack([Dax(Dm, a[2], 1) - Dax(Dm, a[1], 2), Dax(Dm, a[0], 2) - Dax(Dm, a[2], 0),
                     Dax(Dm, a[1], 0) - Dax(Dm, a[0], 1)])


def grad(Dm, f):
    return np.stack([Dax(Dm, f, j) for j in range(3)])


def mean(a):
    return math.fsum(np.asarray(a, dtype=np.float64).ravel()) / a.size


def ref_all(u, fu, dt, fam, kappa0, mu=MU, probes=rs.DEFAULT_PROBES, params=None):
    params = params or {}
    import scipy.ndimage as ndi
    g, R = GAS
    cv, cp = R / (g - 1.0), g * R / (g - 1.0)
    Nn = u.shape[-1]
    dx = 1.0 / Nn
    Dm = dmat(Nn)
    rho, v, p, T = prim(u)
    o = {}
    o.update(mass=mean(u[0]), mom_x=mean(u[1]), mom_y=mean(u[2]), mom_z=mean(u[3]), E_tot=mean(u[4]), K=K_total(u),
             E_int=mean(p / (g - 1.0)), S=S_total(u))
    h = 1e-6
    o["dK_dt"] = (K_total(u + h * fu) - K_total(u - h * fu)) / (2 * h)
    o["minus_dK_dt"] = -o["dK_dt"]
    o["dS_dt"] = (S_total(u + h * fu) - S_total(u - h * fu)) / (2 * h)
    o.update(dmass_dt=mean(fu[0]), dEtot_dt=mean(fu[4]), dEint_dt=mean(fu[4]) - o["dK_dt"])
    sp = np.sqrt((v ** 2).sum(0))
    c = np.sqrt(g * R * T)
    for nm, f in (("rho", rho), ("p", p), ("T", T), ("speed", sp), ("mach", sp / c)):
        srt = np.sort(f.ravel())
        o[nm + "_min"], o[nm + "_max"], o[nm + "_mean"] = srt[0], srt[-1], mean(f)
        o[nm + "_rms"] = np.linalg.norm(f.ravel()) / math.sqrt(f.size)
        o[nm + "_std"] = np.std(f)
    lam = kappa0 * T ** 3
    o.update(cfl_acoustic=np.max(sp + c) * dt / dx, cfl_advective=np.max(sp) * dt / dx,
             cfl_acoustic_dirsum=np.max(np.abs(v).sum(0) + 3 * c) * dt / dx,
             cfl_advective_dirsum=np.max(np.abs(v).sum(0)) * dt / dx, cfl_viscous=np.max(mu / rho) * dt / dx ** 2,
             cfl_thermal=np.max(lam / (rho * cp)) * dt / dx ** 2, diffusion_number_max=np.max(lam / (rho * cv)) * dt / dx ** 2)
    coords = (np.asarray(probes) * Nn - 0.5).T
    o["probes"] = np.stack([ndi.map_coordinates(f, coords, order=1, mode="grid-wrap") for f in
                            (rho, v[0], v[1], v[2], p, T)], axis=1)
    # Tier 2 with dense-matrix derivatives and the explicit stress tensor
    G = np.stack([np.stack([Dax(Dm, v[i], j) for j in range(3)]) for i in range(3)])     # G[i, j] = d_j v_i
    th = G[0, 0] + G[1, 1] + G[2, 2]
    om = curl(Dm, v)
    om2 = (om ** 2).sum(0)
    tau = mu * (G + np.swapaxes(G, 0, 1) - (2.0 / 3.0) * th[None, None] * np.eye(3)[:, :, None, None, None])
    Phi = np.einsum("ij...,ij...->...", tau, G)
    divtau = np.stack([sum(Dax(Dm, tau[i, j], j) for j in range(3)) for i in range(3)])
    o.update(enstrophy=0.5 * mean(om2), enstrophy_rho=0.5 * mean(rho * om2), vorticity_max=np.sqrt(om2.max()),
             theta_sq_mean=mean(th ** 2), theta_mean=mean(th), theta_min=th.min(), theta_max=th.max(), eps=mean(Phi),
             eps_solenoidal=mu * mean(om2), eps_dilatational=4.0 / 3.0 * mu * mean(th ** 2), p_theta=mean(p * th))
    o["eps_num"] = o["minus_dK_dt"] + o["p_theta"] - o["eps"]
    gT = grad(Dm, T)
    gT2 = (gT ** 2).sum(0)
    o.update(gradT_sq_mean=mean(gT2), lam_gradT_sq_mean=mean(lam * gT2), lam_gradT_sq_over_T2_mean=mean(lam * gT2 / T ** 2),
             Phi_over_T_mean=mean(Phi / T), heat_flux_max=np.max(np.sqrt(((lam * gT) ** 2).sum(0))))
    grho, gp = grad(Dm, rho), grad(Dm, p)
    B = np.cross(grho, gp, axis=0) / rho ** 2
    dvdt = (fu[1:4] - v * fu[0]) / rho
    o.update(ens_stretching=mean(np.einsum("i...,j...,ij...->...", om, om, G)), ens_compression=-mean(om2 * th),
             ens_advection=-mean((v * grad(Dm, 0.5 * om2)).sum(0)), ens_baroclinic=mean((om * B).sum(0)),
             ens_viscous=mean((om * curl(Dm, divtau / rho)).sum(0)), dEns_dt=mean((om * curl(Dm, dvdt)).sum(0)),
             baroclinic_rms=np.sqrt(mean((B ** 2).sum(0))), baroclinic_max=np.sqrt((B ** 2).sum(0).max()))
    o["ens_num"] = o["dEns_dt"] - sum(o[k] for k in ("ens_stretching", "ens_compression", "ens_advection",
                                                      "ens_baroclinic", "ens_viscous"))
    for nm, gg in (("dudx", G[0, 0]), ("dvdy", G[1, 1]), ("dwdz", G[2, 2])):
        o["skew_" + nm] = mean(gg ** 3) / mean(gg ** 2) ** 1.5
        o["flat_" + nm] = mean(gg ** 4) / mean(gg ** 2) ** 2
        o["_m2_" + nm] = mean(gg ** 2)
    # Helmholtz via full complex FFT and a physical-space dilatational field
    vh = np.fft.fftn(v, axes=(1, 2, 3))
    m = np.fft.fftfreq(Nn, 1.0 / Nn)
    KX, KY, KZ = np.meshgrid(m, m, m, indexing="ij")
    k2 = KX ** 2 + KY ** 2 + KZ ** 2
    kd = (KX * vh[0] + KY * vh[1] + KZ * vh[2]) / np.where(k2 > 0, k2, 1.0)
    ud = np.real(np.fft.ifftn(np.stack([KX * kd, KY * kd, KZ * kd]), axes=(1, 2, 3)))
    o.update(KE_u=0.5 * mean((v ** 2).sum(0)), KE_u_dil=0.5 * mean((ud ** 2).sum(0)))
    o["KE_u_sol"] = o["KE_u"] - o["KE_u_dil"]
    o["KE_u_spectral"] = o["KE_u"]
    x = (np.arange(Nn) + 0.5) / Nn
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    if fam == "TG":
        for nm, f in (("T", T), ("rho", rho), ("p", p), ("u", v[0]), ("v", v[1]), ("w", v[2])):
            cs = [np.mean(f * np.exp(-2j * np.pi * (a * X + b * Y + cc * Z))) for a in (1, -1) for b in (1, -1)
                  for cc in (1, -1)]
            o["amp111_" + nm] = math.sqrt(8.0 * sum(abs(z) ** 2 for z in cs))
    else:
        P = dict(rs.DEFAULTS, **params)
        dU, Tc, Th, rho0 = P["dU"], P["T_cold"], P["T_hot"], P["rho0"]
        ub, rb, Tb = v[0].mean(axis=(0, 2)), rho.mean(axis=(0, 2)), T.mean(axis=(0, 2))
        ut = u[1].mean(axis=(0, 2)) / rb
        dub, dTb = np.abs(Dm @ ub), np.abs(Dm @ Tb)
        lev = [Tc + f * (Th - Tc) for f in P["front_fractions"]]
        H = Nn // 2
        yc = (np.arange(Nn) + 0.5) / Nn
        for lay, (j0, j1), incr in (("lower", (0, H), True), ("upper", (H, Nn), False)):
            o["delta_omega_" + lay] = dU / dub[j0:j1].max()
            o["delta_theta_" + lay] = sum(rb[j] * (0.5 * dU - ut[j]) * (ut[j] + 0.5 * dU) for j in range(j0, j1)) * dx / (
                rho0 * dU ** 2)
            ys, vals = yc[j0:j1], Tb[j0:j1]
            if not incr:
                ys, vals = ys[::-1], vals[::-1]
            assert np.all(np.diff(vals) > 0), "reference crossing needs a monotone toy profile"
            pos = np.array([np.interp(cl, vals, ys) for cl in lev])
            o["T_front_pos_" + lay] = pos
            o["T_front_width_" + lay] = abs(pos[-1] - pos[0])
            o["T_front_width_maxgrad_" + lay] = abs(Th - Tc) / dTb[j0:j1].max()
            for nm, f in (("v", v[1]), ("u", v[0]), ("rho", rho), ("T", T)):
                A = np.zeros((P["kx_max"] + 1, P["kz_max"] + 1))
                ii = np.arange(Nn)
                for a in range(P["kx_max"] + 1):
                    for b in range(P["kz_max"] + 1):
                        tot = 0.0
                        for sa, sb in sorted({(a, b), (-a, b), (a, -b), (-a, -b)}):
                            ex = np.exp(-2j * np.pi * sa * ii / Nn)[:, None] * np.exp(-2j * np.pi * sb * ii / Nn)[None, :]
                            cy = np.einsum("xyz,xz->y", f[:, j0:j1, :], ex) / Nn ** 2
                            tot += float(np.sum(np.abs(cy) ** 2)) * dx
                        A[a, b] = math.sqrt(tot)
                o["A_%s_%s" % (nm, lay)] = A
    return o


def lap_fd(u):
    Nn = u.shape[-1]
    return NU_LAP * sum(np.roll(u, -1, a) - 2 * u + np.roll(u, 1, a) for a in (1, 2, 3)) * Nn ** 2


def recorder(fam, Nn=N, xp=np, **kw):
    return rs.make_step_recorder(xp, Nn, GAS, MU, KAPPA[fam], fam, rs.DEFAULT_PROBES, **kw)


def close(a, b, rtol, atol, what):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, "%s shape %s vs %s" % (what, a.shape, b.shape)
    ok = np.allclose(a, b, rtol=rtol, atol=atol)
    assert ok, "%s: recorder %s vs reference %s (max diff %.3g)" % (what, a.ravel()[:6], b.ravel()[:6],
                                                                      np.max(np.abs(a - b)))


# ------------------------------------------------------------------------------------------------------------- tests
def states():
    return [("TG", tf.toy_tg_state(N)), ("TG", tf.toy_tg_state(N, broken=0.05)), ("KH", tf.toy_kh_state(N)),
            ("TG", tf.toy_state(N))]          # toy_state: generic, dilatational (gamma 5/3 as GAS_TRUTH)


def test_keys_meta():
    for fam in ("TG", "KH"):
        u = tf.toy_tg_state(N) if fam == "TG" else tf.toy_kh_state(N)
        for ref in (None, rs.totals_ref(np, u, GAS)):
            fn, meta = recorder(fam, ref=ref)
            r = fn(u, lap_fd(u), 1e-3)
            assert set(r) == set(meta["units"]) == set(meta["cadence"]) == set(meta["tier"]), fam
            r1 = fn(u, lap_fd(u), 1e-3, tier2=False)
            assert set(r1) == {k for k, t in meta["tier"].items() if t == 1}
            for k in r1:
                assert np.array_equal(np.asarray(r1[k]), np.asarray(r[k])), k
            listed = set(k for v in meta["items"].values() for k in v)
            assert listed <= set(r), listed - set(r)
            want = {"C1.totals", "C1.K_Eint", "C1.entropy", "C1.stats", "C1.cfl", "C1.heatnum", "C1.probes",
                    "C2.enstrophy", "C2.dilatation", "C2.eps_split", "C2.pdil", "C2.ke_budget", "C2.thermal",
                    "C2.enstrophy_budget", "C2.baroclinic", "C2.skew_flat", "C2.helmholtz", "C1.drift"}
            want |= {"C5.modes"} if fam == "TG" else {"C6.thickness", "C6.fronts", "C6.A_kxkz"}
            assert want <= set(meta["items"]) | set(meta["missing"]), want - set(meta["items"]) - set(meta["missing"])
            assert ("C1.drift" in meta["missing"]) == (ref is None)
            for k in r:
                assert np.asarray(r[k]).dtype == np.float64, k
            assert np.asarray(r["probes"]).shape == (8, 6)
            if ref is not None:
                for k in rs.TOTALS:
                    assert abs(r[k + "_drift"]) < 1e-15 * max(1.0, abs(r[k]))


def test_against_numpy():
    for fam, u in states():
        fu = lap_fd(u)
        dt = 1.7e-3
        fn, meta = recorder(fam)
        r = fn(u, fu, dt)
        o = ref_all(u, fu, dt, fam, KAPPA[fam])
        scale = {k: max(abs(np.max(np.abs(np.asarray(o[k])))), 1e-300) for k in o}
        for k, ov in o.items():
            if k.startswith("_"):
                continue
            if k[:5] in ("skew_", "flat_") and o["_m2_" + k[5:]] < 1e-20 * o["vorticity_max"] ** 2:
                continue                       # derivative identically 0 (KH toy du/dx): moments are 0/0, undefined
            if k in ("dK_dt", "minus_dK_dt", "dS_dt", "dEint_dt"):
                tol_r, tol_a = 1e-6, 1e-9 * (1 + abs(r["K"]) + abs(r["S"]))       # time finite difference
            elif k in ("eps_num", "ens_num", "dEns_dt"):
                tol_r, tol_a = 1e-6, 1e-9 * (abs(r["eps"]) + abs(r["p_theta"]) + abs(r["ens_stretching"]) + 1e-12)
            elif k.startswith("ens_"):                              # integrand scale |omega|^2 |grad u| (round-off of ~0 terms)
                tol_r, tol_a = 1e-9, 1e-13 * o["enstrophy"] * o["vorticity_max"]
            elif k.startswith("baroclinic_"):    # KH toy: uniform p, so |grad p| is round-off amplified by D (~ N^2)
                tol_r, tol_a = 1e-9, 1e-13 * (o["rho_max"] - o["rho_min"]) * o["p_max"] * u.shape[-1] ** 2
            elif k.startswith("skew_") or k.startswith("flat_"):
                tol_r, tol_a = 1e-9, 1e-12                           # dimensionless O(1) scale; ~0 by symmetry on TG
            elif k in ("theta_mean",):
                tol_r, tol_a = 0, 1e-10
            else:
                tol_r, tol_a = 1e-9, 1e-11 * scale[k] + 1e-15        # 1e-15: round-off of means that are ~0
            close(r[k], ov, tol_r, tol_a, "%s %s" % (fam, k))
    # exact toy values of the TG modes and projections
    fn, _ = recorder("TG")
    r = fn(tf.toy_tg_state(N), np.zeros((5, N, N, N)), 1e-3)
    for k, want in (("amp111_T", 0.3), ("amp111_rho", 0.2), ("amp111_u", 0.35), ("amp111_v", 0.35), ("amp111_w", 0.0),
                    ("proj_ccc_T", 0.3), ("proj_ccc_rho", 0.2), ("proj_tg_velocity", 0.35),
                    ("proj_tg_velocity_over_V0", 1.0)):
        assert abs(r[k] - want) < 1e-13, (k, r[k])


def test_identities_eps_and_enstrophy_spectral():
    import grid_study as gs
    for fam, u in states():
        fn, _ = recorder(fam)
        r = fn(u, lap_fd(u), 1e-3)
        assert abs(r["eps_split_residual"]) < 1e-12 * r["eps"], r["eps_split_residual"]
        assert abs(r["theta_mean"]) < 1e-12
        sh = gs.shell_spectra(np, u, GAS[0], GAS[1], gs.shell_grid(np, N))
        if fam == "TG":                                         # band-limited toys: no Nyquist content -> equal
            assert abs(2 * r["enstrophy"] - sh["enstrophy_spectral"]) < 1e-11 * sh["enstrophy_spectral"]
            assert abs(r["KE_u_dil"] - float(np.sum(sh["E_u_dil"]))) < 1e-13
            assert abs(r["KE_u_sol"] - float(np.sum(sh["E_u_sol"]))) < 1e-13


def kep_rhs(u, mu, sigma=0.0):
    """exact semi-discrete toy RHS whose KE budget closes exactly with the spectral D: f_rho = -D.(rho u), f_m = -C - Dp + D.tau
    - sigma rho u, C_i = (D_j(rho u_j u_i) + rho u_j D_j u_i + u_i D_j(rho u_j)) / 2 (kinetic-energy-preserving split)"""
    Dm = dmat(u.shape[-1])
    rho, v, p, T = prim(u)
    G = np.stack([np.stack([Dax(Dm, v[i], j) for j in range(3)]) for i in range(3)])
    th = G[0, 0] + G[1, 1] + G[2, 2]
    tau = mu * (G + np.swapaxes(G, 0, 1) - (2.0 / 3.0) * th[None, None] * np.eye(3)[:, :, None, None, None])
    divm = sum(Dax(Dm, rho * v[j], j) for j in range(3))
    fm = []
    for i in range(3):
        C = 0.5 * (sum(Dax(Dm, rho * v[j] * v[i], j) for j in range(3)) + sum(rho * v[j] * G[i, j] for j in range(3)) +
                   v[i] * divm)
        fm.append(-C - Dax(Dm, p, i) + sum(Dax(Dm, tau[i, j], j) for j in range(3)) - sigma * rho * v[i])
    return np.stack([-divm, fm[0], fm[1], fm[2], np.zeros_like(rho)])


def test_ke_budget_closes():
    for fam, u in states():
        fn, _ = rs.make_step_recorder(np, N, GAS, MU, KAPPA[fam], fam)
        r = fn(u, kep_rhs(u, MU), 1e-3)
        sc = abs(r["eps"]) + abs(r["p_theta"])
        assert r["eps"] > 0 and abs(r["eps_num"]) < 1e-11 * sc, (fam, r["eps_num"], sc)
        sig = 0.37
        r2 = fn(u, kep_rhs(u, MU, sigma=sig), 1e-3)
        assert abs(r2["eps_num"] - 2 * sig * r2["K"]) < 1e-11 * (sc + r2["K"]), (r2["eps_num"], 2 * sig * r2["K"])


def test_entropy_nondecreasing():
    u = tf.toy_state(N)                                          # dilatational, non-uniform T (gamma 5/3 = GAS_TRUTH)
    fn, _ = recorder("TG")
    dt = 0.9 / (6.0 * NU_LAP * N ** 2)                           # explicit Euler of the Laplacian = convex average
    S = []
    for _ in range(25):
        fu = lap_fd(u)
        r = fn(u, fu, dt)
        assert r["dS_dt"] >= 0.0, r["dS_dt"]
        S.append(r["S"])
        u = u + dt * fu
    dS = np.diff(S)
    assert np.all(dS >= -1e-15 * abs(S[0])), dS
    assert S[-1] > S[0]


def test_parseval():
    u = tf.toy_kh_state(N, broken=0.02)
    rho, v, p, T = prim(u)
    full = rs.layer_mode_mask(N, N // 2, N // 2)
    # the full fold double-counts nothing: each (mx, mz) index appears in exactly one (a, b) entry
    assert np.array_equal(full.sum(axis=(0, 1)), np.ones((N, N)))
    for f in (v[1], v[0], rho, T):
        for j0, j1 in ((0, N // 2), (N // 2, N)):
            A = rs.layer_amplitudes(np, f, (j0, j1), full, 1.0 / N)
            want = math.fsum((f[:, j0:j1, :] ** 2).mean(axis=(0, 2))) / N
            assert abs(float(np.sum(A ** 2)) - want) < 1e-12 * want
    for fam, u in states():
        fn, _ = recorder(fam)
        r = fn(u, lap_fd(u), 1e-3)
        assert abs(r["KE_u_spectral"] - r["KE_u"]) < 1e-13 * r["KE_u"]
        assert abs(r["KE_u_sol"] + r["KE_u_dil"] - r["KE_u"]) < 1e-13 * r["KE_u"]


def test_probes_same_physical_point():
    """the probe value converges at second order to the same physical-point value as the grid is refined"""
    vals = []
    for Nn in (32, 64, 128):
        u = tf.toy_tg_state(Nn)
        fn, _ = rs.make_step_recorder(np, Nn, GAS, MU, KAPPA["TG"], "TG")
        vals.append(np.asarray(fn(u, np.zeros_like(u), 1e-3, tier2=False)["probes"]))
    e1, e2 = np.max(np.abs(vals[0] - vals[2])), np.max(np.abs(vals[1] - vals[2]))
    assert e1 / e2 > 3.0, (e1, e2)        # (4 - 1)/(1 - 1/4) = 5 for exact O(dx^2)


def test_jax_matches_numpy():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    for fam, u in states()[1:3]:
        fu = lap_fd(u)
        ref = rs.totals_ref(np, u, GAS)
        fnn, _ = recorder(fam, ref=ref)
        fnj, _ = recorder(fam, xp=jnp, ref={k: jnp.asarray(v) for k, v in ref.items()})
        for t2 in (True, False):
            jf = jax.jit(lambda a, b, c: fnj(a, b, c, tier2=t2))
            rj = jf(jnp.asarray(u), jnp.asarray(fu), 1.3e-3)
            rn = fnn(u, fu, 1.3e-3, tier2=t2)
            assert set(rj) == set(rn)
            for k in rn:
                a, b = np.asarray(rj[k]), np.asarray(rn[k])
                assert a.dtype == np.float64, k
                assert np.allclose(a, b, rtol=1e-10, atol=1e-13 * max(1.0, np.max(np.abs(b)))), (fam, k, a, b)


def timing(Nn=64, reps=5):
    """one call at Nn^3 on this CPU: numpy and jax-jit, tier2 on and off"""
    out = {}
    u = tf.toy_kh_state(Nn)
    fu = lap_fd(u)
    for fam in ("TG", "KH"):
        fn, _ = rs.make_step_recorder(np, Nn, GAS, MU, KAPPA[fam], fam)
        for t2 in (True, False):
            fn(u, fu, 1e-3, tier2=t2)
            t = time.perf_counter()
            for _ in range(reps):
                fn(u, fu, 1e-3, tier2=t2)
            out["numpy_%s_tier2_%s" % (fam, t2)] = (time.perf_counter() - t) / reps
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    uj, fj = jnp.asarray(u), jnp.asarray(fu)
    for fam in ("TG", "KH"):
        fn, _ = rs.make_step_recorder(jnp, Nn, GAS, MU, KAPPA[fam], fam)
        for t2 in (True, False):
            jf = jax.jit(lambda a, b, c: fn(a, b, c, tier2=t2))
            jax.block_until_ready(jf(uj, fj, 1e-3))
            t = time.perf_counter()
            for _ in range(reps):
                jax.block_until_ready(jf(uj, fj, 1e-3))
            out["jaxcpu_%s_tier2_%s" % (fam, t2)] = (time.perf_counter() - t) / reps
    return out


if __name__ == "__main__":
    tests = [test_keys_meta, test_against_numpy, test_identities_eps_and_enstrophy_spectral, test_ke_budget_closes,
             test_entropy_nondecreasing, test_parseval, test_probes_same_physical_point, test_jax_matches_numpy]
    for t in tests:
        t0 = time.perf_counter()
        t()
        print("PASS %-45s %.1f s" % (t.__name__, time.perf_counter() - t0), flush=True)
    if "--timing" in sys.argv:
        for k, v in timing().items():
            print("TIMING 64^3 CPU %-28s %.3f s per call" % (k, v))
    print("ALL PASS")
