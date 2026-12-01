"""test_lk_transport.py -- ruling 2 (23 Nov): mu = nu rho, K = chi rho EXACTLY in the RHS of every method, and the
conduction operator inside the solves matches that RHS.  Real modules (JAX-Fluids 0.2.1 of the ORCD env, e2_wrapper,
e6_core, rhs/jaxfluids_heat.L3D, x3_heatpc + lk_mg), jax on CPU, float64, a 16 x 32 x 5 slab with a NON-uniform density
and temperature (so rho-dependence is visible).
  heat_flux     the patched heat-only residual (term set G) == an independent numpy formula
                d_t E = sum_a D_a(chi rho_f G4_a T), rho_f CENTRAL4 (-1 9 9 -1)/16, G4 (1 -27 27 -1)/(24 dx)   (rel 1e-13)
  visc_shear    the patched viscous-only residual (set V) on a pure shear u_x(y), rho(y) == the numpy formula
                d_t(rho u_x) = D_y(nu rho_f G4_y u_x), d_t E = D_y(u_f nu rho_f G4_y u_x)                   (rel 1e-13)
  visc_scaling  uniform rho0: patched set V == rho0 x the UNPATCHED set V with mu = nu (an independent object)  (1e-13)
  exact_row     the solves' exact energy row K y = (J_G[0,0,0,0, rho c_v y])_E (L3D, exact_5field) == the
                preconditioner's Lk(chi rho_f, y) (LKScalar / Picard row): the same operator to round-off      (1e-12)
  jg_fd         J_G v (jvp of the patched set G) vs a central finite difference of set G                     (1e-6)
  solve         L3D.solve(g, v, dt) for a real shift (ARK / HERM start) and a complex one (HERM pole):
                true residual |w - g dt J_G w - v| / |v| <= 1e-9 with J_G the PATCHED RHS's Jacobian
  hidden        LKScalar's T-only entry points raise outside an EnergyRow build (no hidden rho-free use)
    <jax py> -B test_lk_transport.py          (laptop: JAX_PLATFORMS=cpu JAX_ENABLE_X64=1; ORCD jaxfluids on PYTHONPATH)"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_ctx as LC  # noqa: E402
import lk_phys as PH  # noqa: E402

N, CHI = 16, 4.0e-3              # a chi large enough that the heat terms are far above round-off
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-13s %s  %s" % (name, "ok  " if ok else "FAIL", {k: (("%.3e" % v) if isinstance(v, float) else v)
                                                              for k, v in info.items()}), flush=True)
    return ok


def state(np, cx, kind="mixed"):
    """a smooth z-uniform state with rho(x, y) and T(x, y) non-uniform"""
    sh = LC.PH.shape_of(N)
    dx = cx.ops.sc.dx
    x = (np.arange(sh[0]) + 0.5) * dx[0]
    y = (np.arange(sh[1]) + 0.5) * dx[1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    X, Y = X[:, :, None] + 0 * np.zeros(sh), Y[:, :, None] + 0 * np.zeros(sh)
    g = PH.PAPER["gamma"]
    if kind == "shear":
        rho = 1.0 + 0.3 * np.sin(np.pi * Y)
        vx, vy = 0.7 * np.sin(np.pi * Y) + 0.2 * np.cos(2 * np.pi * Y), 0.0 * X
        p = 10.0 + 0.0 * X
    elif kind == "uniform":
        rho = 1.3 + 0.0 * X
        vx, vy = 0.5 * np.sin(2 * np.pi * X) * np.cos(np.pi * Y), 0.3 * np.cos(2 * np.pi * X)
        p = 10.0 + 0.5 * np.sin(np.pi * Y)
    else:
        rho = 1.0 + 0.3 * np.sin(2 * np.pi * X) * np.cos(np.pi * Y)
        vx, vy = 0.5 * np.sin(2 * np.pi * X) * np.cos(np.pi * Y), 0.3 * np.cos(2 * np.pi * X) * np.sin(np.pi * Y)
        p = 10.0 * (1.0 + 0.2 * np.cos(2 * np.pi * X) * np.sin(np.pi * Y))
    vz = 0.0 * X
    E = p / (g - 1.0) + 0.5 * rho * (vx ** 2 + vy ** 2 + vz ** 2)
    return np.stack([rho, rho * vx, rho * vy, rho * vz, E])


def face(np, a, ax):
    return (-np.roll(a, 1, ax) + 9.0 * a + 9.0 * np.roll(a, -1, ax) - np.roll(a, -2, ax)) / 16.0


def grad4(np, a, ax, d):
    return (np.roll(a, 1, ax) - 27.0 * a + 27.0 * np.roll(a, -1, ax) - np.roll(a, -2, ax)) / (24.0 * d)


def div(np, fl, ax, d):
    return (fl - np.roll(fl, 1, ax)) / d


def rel(np, a, b):
    return float(np.linalg.norm(np.ravel(a - b)) / max(np.linalg.norm(np.ravel(b)), 1e-300))


def main():
    import numpy as np
    t0 = time.time()
    cx = LC.make_ctx(N, CHI)
    import jax.numpy as jnp
    from e2_wrapper import build_residual
    sc, dx = cx.ops.sc, cx.ops.sc.dx
    print("context %s built in %.0f s; patches %s" % (cx.case_name, time.time() - t0, cx.info["patches"]), flush=True)
    g, R = sc.g, sc.R
    # heat flux
    u = state(np, cx)
    rho = u[0]
    T = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho) / (rho * R)
    want = sum(div(np, CHI * face(np, rho, a) * grad4(np, T, a, dx[a]), a, dx[a]) for a in range(3))
    fG = np.asarray(cx.ops._fG(jnp.asarray(u)))
    check("heat_flux", rel(np, fG[4], want) < 1e-12 and np.max(np.abs(fG[:4])) == 0.0, rel=rel(np, fG[4], want))
    # viscous, pure shear
    S = cx.S
    RV = build_residual(S.case, S.num, "V", S.lane_limiters, False, S.t, S.h_rk3)
    us = state(np, cx, "shear")
    fv = np.asarray(RV.f(jnp.asarray(us)))
    rs, vx = us[0], us[1] / us[0]
    tau = PH.NU * face(np, rs, 1) * grad4(np, vx, 1, dx[1])
    wmx = div(np, tau, 1, dx[1])
    wE = div(np, face(np, vx, 1) * tau, 1, dx[1])
    check("visc_shear", rel(np, fv[1], wmx) < 1e-12 and rel(np, fv[4], wE) < 1e-12,
          rel_mx=rel(np, fv[1], wmx), rel_E=rel(np, fv[4], wE))
    # viscous, uniform rho: patched == rho0 x unpatched (constant mu = nu)
    import lk_patch
    from jaxfluids.solvers.source_term_solver import SourceTermSolver as STS
    pv, ph = STS.compute_viscous_flux_xi, STS.compute_heat_flux_xi
    v0, h0 = lk_patch.STATE["transport"]["orig"]
    uu = state(np, cx, "uniform")
    fv_p = np.asarray(RV.f(jnp.asarray(uu)))
    STS.compute_viscous_flux_xi, STS.compute_heat_flux_xi = v0, h0
    try:
        RV0 = build_residual(S.case, S.num, "V", S.lane_limiters, False, S.t, S.h_rk3)
        fv_0 = np.asarray(RV0.f(jnp.asarray(uu)))
    finally:
        STS.compute_viscous_flux_xi, STS.compute_heat_flux_xi = pv, ph
    check("visc_scaling", rel(np, fv_p, 1.3 * fv_0) < 1e-13, rel=rel(np, fv_p, 1.3 * fv_0))
    # the solves' exact energy row == the preconditioner's Lk(chi rho_f)
    import e6_core as C
    from integrators.rhs import jaxfluids_heat as JH
    uj = jnp.asarray(u)
    prob = JH.make_problem(cx, cx.norm_weights)
    L = prob.Lmake(uj)
    y = jnp.asarray(np.random.default_rng(3).standard_normal(u.shape[1:]))
    Ky = np.asarray(L.er._K(L.er.params, y))
    Lky = np.asarray(sc.Lk(sc.kf_rho(uj[0]), y))
    check("exact_row", L.er.mode == "exact_5field" and rel(np, Ky, Lky) < 1e-12, mode=L.er.mode, rel=rel(np, Ky, Lky),
          picard_kf_rel=rel(np, np.asarray(L.erp.kf[0]), np.asarray(sc.kf_rho(uj[0])[0])))
    # J_G vs FD of the patched set G
    v = jnp.asarray(np.random.default_rng(5).standard_normal(u.shape)) * jnp.asarray(np.abs(u).max(axis=(1, 2, 3)))[
        :, None, None, None] * 1e-3
    jg = np.asarray(cx.ops._jG(uj, v))
    e = 1e-5
    fd = (np.asarray(cx.ops._fG(uj + e * v)) - np.asarray(cx.ops._fG(uj - e * v))) / (2 * e)
    check("jg_fd", rel(np, jg, fd) < 1e-6, rel=rel(np, jg, fd))
    # solves: true residual against the patched J_G
    dt = 50.0 * cx.S.h_rk3
    out = {}
    ok = True
    for gname, gg in (("ark3_gamma", 0.4358665215084590), ("herm_pole", complex(C.G23))):
        b = v if not isinstance(gg, complex) else v.astype(jnp.complex128)
        w, its = L.solve(gg, b, dt)
        if isinstance(gg, complex):
            Jw = cx.ops._jG(uj, jnp.real(w)) + 1j * cx.ops._jG(uj, jnp.imag(w))
        else:
            Jw = cx.ops._jG(uj, w)
        r = float(jnp.linalg.norm(w - gg * dt * Jw - b) / jnp.linalg.norm(b))
        out[gname] = dict(its=its, true_rel=r)
        ok = ok and r <= 1e-9
    check("solve", ok, **{k + "_its": v_["its"] for k, v_ in out.items()},
          **{k + "_rel": v_["true_rel"] for k, v_ in out.items()})
    # hidden rho-free use
    try:
        sc.kappa_faces(jnp.asarray(T))
        hid = False
    except RuntimeError:
        hid = True
    check("hidden", hid)
    bad = [k for k, v_ in RES.items() if not v_["ok"]]
    print("test_lk_transport: %d checks, %d failed %s (%.0f s)" % (len(RES), len(bad), bad, time.time() - t0))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
