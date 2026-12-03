"""rc_valid.py -- the check that replaces the paper validation for the radiative law K = lambda T^3 / rho (the paper's
V phase validated chi = 2e-5, K = chi rho; this law is not the paper's).  Real modules (JAX-Fluids of the env, e2_wrapper,
e6_core, rhs/jaxfluids_heat.L3D, x3_heatpc + lk_mg), float64, the slab N x 2N x 5 with NON-uniform rho and T.
  heat_flux   heat-only residual (set G) == numpy  d_t E = sum_a D_a(lam T_f^3 / rho_f G4_a T)              (rel 1e-12)
  visc_shear  viscous-only residual (set V) on a pure shear == numpy (mu = nu rho_f, unchanged law)         (rel 1e-12)
  exact_row   L3D's exact energy row K y = (J_G[0,0,0,0, rho c_v y])_E == jax.jvp_T of RScalar.Hrho (an independent
              implementation of the same discrete flux): the dK/dT term is in HERM's L                     (rel 1e-12)
  picard_gap  the MG preconditioner's frozen-K row Lk(kf(uP)) differs from the exact row by the dK/dT term (recorded;
              must be > 0: the preconditioner is frozen, the operator is exact)
  jg_fd       J_G v vs a central finite difference of set G                                                  (1e-6)
  solve       L3D.solve real shift and HERM's complex pole: true residual vs the exact J_G                       (1e-9)
  conserve    full RHS (set C, HLLC): sum over cells of d_t(rho, rho u, rho v, rho w, E) / sum |.|               (1e-12)
  order       manufactured T = T0 (1 + 0.1 sin(2 pi x) cos(pi y)), rho = 1 + 0.2 cos(2 pi x): set G vs the analytic
              div(lam T^3 / rho grad T) at the cell centres on N and 2N: observed order >= 1.8
  hidden      RScalar's T-only entry points raise outside an EnergyRow build
    <jax py> -B rc_chain.py entry rc_valid.py --N 16 [--out JSON]     Exit 0 all ok, 1 a check failed."""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LKD = os.path.join(os.path.dirname(HERE), "lecoanet_kh2d")
for _d in (LKD, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

LAM = 0.01
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-11s %s  %s" % (name, "ok  " if ok else "FAIL", {k: (("%.3e" % v) if isinstance(v, float) else v)
                                                            for k, v in info.items()}), flush=True)
    return ok


def face(np, a, ax):
    return (-np.roll(a, 1, ax) + 9.0 * a + 9.0 * np.roll(a, -1, ax) - np.roll(a, -2, ax)) / 16.0


def grad4(np, a, ax, d):
    return (np.roll(a, 1, ax) - 27.0 * a + 27.0 * np.roll(a, -1, ax) - np.roll(a, -2, ax)) / (24.0 * d)


def div(np, fl, ax, d):
    return (fl - np.roll(fl, 1, ax)) / d


def rel(np, a, b):
    return float(np.linalg.norm(np.ravel(a - b)) / max(np.linalg.norm(np.ravel(b)), 1e-300))


def grid(np, N, PH):
    sh = PH.shape_of(N)
    dx = PH.dx_of(N)
    x = (np.arange(sh[0]) + 0.5) * dx[0]
    y = (np.arange(sh[1]) + 0.5) * dx[1]
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X[:, :, None] + np.zeros(sh), Y[:, :, None] + np.zeros(sh), dx


def state(np, N, PH, kind="mixed"):
    X, Y, _dx = grid(np, N, PH)
    g = PH.PAPER["gamma"]
    if kind == "shear":
        rho = 1.0 + 0.3 * np.sin(np.pi * Y)
        vx, vy, p = 0.7 * np.sin(np.pi * Y) + 0.2 * np.cos(2 * np.pi * Y), 0.0 * X, 10.0 + 0.0 * X
    elif kind == "mms":
        rho = 1.0 + 0.2 * np.cos(2 * np.pi * X)
        vx, vy = 0.0 * X, 0.0 * X
        p = rho * 10.0 * (1.0 + 0.1 * np.sin(2 * np.pi * X) * np.cos(np.pi * Y))
    else:
        rho = 1.0 + 0.3 * np.sin(2 * np.pi * X) * np.cos(np.pi * Y)
        vx, vy = 0.5 * np.sin(2 * np.pi * X) * np.cos(np.pi * Y), 0.3 * np.cos(2 * np.pi * X) * np.sin(np.pi * Y)
        p = 10.0 * (1.0 + 0.2 * np.cos(2 * np.pi * X) * np.sin(np.pi * Y))
    E = p / (g - 1.0) + 0.5 * rho * (vx ** 2 + vy ** 2)
    return np.stack([rho, rho * vx, rho * vy, 0.0 * X, E])


def mms_exact(np, N, PH):
    """div(lam T^3 / rho grad T) analytic at the cell centres, T = 10 (1 + 0.1 s c), rho = 1 + 0.2 cos(2 pi x)"""
    X, Y, _dx = grid(np, N, PH)
    pi = np.pi
    T = 10.0 * (1.0 + 0.1 * np.sin(2 * pi * X) * np.cos(pi * Y))
    Tx = 10.0 * 0.1 * 2 * pi * np.cos(2 * pi * X) * np.cos(pi * Y)
    Ty = -10.0 * 0.1 * pi * np.sin(2 * pi * X) * np.sin(pi * Y)
    Txx = -10.0 * 0.1 * (2 * pi) ** 2 * np.sin(2 * pi * X) * np.cos(pi * Y)
    Tyy = -10.0 * 0.1 * pi ** 2 * np.sin(2 * pi * X) * np.cos(pi * Y)
    rho = 1.0 + 0.2 * np.cos(2 * pi * X)
    rx = -0.2 * 2 * pi * np.sin(2 * pi * X)
    K = LAM * T ** 3 / rho
    Kx = LAM * (3 * T ** 2 * Tx / rho - T ** 3 * rx / rho ** 2)
    Ky = LAM * 3 * T ** 2 * Ty / rho
    return Kx * Tx + K * Txx + Ky * Ty + K * Tyy


def run(N):
    import numpy as np
    import lk_ctx as LC
    import lk_phys as PH
    import rc_phys as RP
    t0 = time.time()
    cx = LC.make_ctx(N, LAM)
    import jax
    import jax.numpy as jnp
    from e2_wrapper import build_residual
    sc, dx = cx.ops.sc, cx.ops.sc.dx
    print("context %s built in %.0f s; scalar %s" % (cx.case_name, time.time() - t0, type(sc).__name__), flush=True)
    assert getattr(sc, "radiative", False), "rc_valid must run under rc_chain.py entry"
    g, R = sc.g, sc.R
    u = state(np, N, PH)
    rho = u[0]
    T = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho) / (rho * R)
    want = sum(div(np, LAM * face(np, T, a) ** 3 / face(np, rho, a) * grad4(np, T, a, dx[a]), a, dx[a]) for a in range(3))
    fG = np.asarray(cx.ops._fG(jnp.asarray(u)))
    check("heat_flux", rel(np, fG[4], want) < 1e-12 and np.max(np.abs(fG[:4])) == 0.0, rel=rel(np, fG[4], want))
    S = cx.S
    RV = build_residual(S.case, S.num, "V", S.lane_limiters, False, S.t, S.h_rk3)
    us = state(np, N, PH, "shear")
    fv = np.asarray(RV.f(jnp.asarray(us)))
    rs, vx = us[0], us[1] / us[0]
    tau = PH.NU * face(np, rs, 1) * grad4(np, vx, 1, dx[1])
    check("visc_shear", rel(np, fv[1], div(np, tau, 1, dx[1])) < 1e-12 and
          rel(np, fv[4], div(np, face(np, vx, 1) * tau, 1, dx[1])) < 1e-12,
          rel_mx=rel(np, fv[1], div(np, tau, 1, dx[1])))
    import e6_core as C
    from integrators.rhs import jaxfluids_heat as JH
    uj = jnp.asarray(u)
    prob = JH.make_problem(cx, cx.norm_weights)
    L = prob.Lmake(uj)
    y = jnp.asarray(np.random.default_rng(3).standard_normal(u.shape[1:]))
    Ky = np.asarray(L.er._K(L.er.params, y))
    Tj, rj = jnp.asarray(T), uj[0]
    jv = np.asarray(jax.jvp(lambda tt: sc.Hrho_pure(tt, rj), (Tj,), (y,))[1])
    check("exact_row", L.er.mode == "exact_5field" and rel(np, Ky, jv) < 1e-12, mode=L.er.mode, rel=rel(np, Ky, jv))
    Lky = np.asarray(sc.Lk(sc.kf_of(Tj, rj), y))
    gap = rel(np, Lky, Ky)
    check("picard_gap", gap > 1e-6, rel_frozen_vs_exact=gap)
    v = jnp.asarray(np.random.default_rng(5).standard_normal(u.shape)) * jnp.asarray(np.abs(u).max(axis=(1, 2, 3)))[
        :, None, None, None] * 1e-3
    jg = np.asarray(cx.ops._jG(uj, v))
    e = 1e-5
    fd = (np.asarray(cx.ops._fG(uj + e * v)) - np.asarray(cx.ops._fG(uj - e * v))) / (2 * e)
    check("jg_fd", rel(np, jg, fd) < 1e-6, rel=rel(np, jg, fd))
    dt = 50.0 * cx.S.h_rk3
    out, ok = {}, True
    for gname, gg in (("ark3_gamma", 0.4358665215084590), ("herm_pole", complex(C.G23))):
        b = v if not isinstance(gg, complex) else v.astype(jnp.complex128)
        w, its = L.solve(gg, b, dt)
        Jw = (cx.ops._jG(uj, jnp.real(w)) + 1j * cx.ops._jG(uj, jnp.imag(w))) if isinstance(gg, complex) else \
            cx.ops._jG(uj, w)
        r = float(jnp.linalg.norm(w - gg * dt * Jw - b) / jnp.linalg.norm(b))
        out[gname] = dict(its=its, true_rel=r)
        ok = ok and r <= 1e-9
    check("solve", ok, **{k + "_rel": v_["true_rel"] for k, v_ in out.items()},
          **{k + "_its": v_["its"] for k, v_ in out.items()})
    fc = np.asarray(cx.ops._f(uj))
    cons = [float(abs(fc[i].sum()) / max(np.abs(fc[i]).sum(), 1e-300)) for i in range(5)]
    check("conserve", max(cons) < 1e-12, max_rel=max(cons), per_field=[float("%.2e" % c) for c in cons])
    errs = []
    for n in (N, 2 * N):
        cxn = cx if n == N else LC.make_ctx(n, LAM)
        um = state(np, n, PH, "mms")
        fm = np.asarray(cxn.ops._fG(jnp.asarray(um)))[4]
        ex = mms_exact(np, n, PH)
        errs.append(float(np.sqrt(np.mean((fm - ex) ** 2)) / np.sqrt(np.mean(ex ** 2))))
    p = math.log(errs[0] / errs[1], 2) if errs[1] > 0 else float("inf")
    check("order", p >= 1.8, err_N=errs[0], err_2N=errs[1], order=p)
    try:
        sc.kappa_faces(Tj)
        hid = False
    except RuntimeError:
        hid = True
    check("hidden", hid)
    return dict(N=N, lam=LAM, law=RP.LAW, wall_s=time.time() - t0, checks=RES)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.N)
    bad = [k for k, v in RES.items() if not v["ok"]]
    res.update(ok=not bad, failed=bad)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
    print("rc_valid N %d: %d checks, %d failed %s (%.0f s)" % (a.N, len(RES), len(bad), bad, res["wall_s"]), flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
