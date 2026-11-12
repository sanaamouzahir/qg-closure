"""test_rec_fields.py -- rec_fields.make_field_recorder on R's toys (toy_fixture), against independent numpy.

    <py> -B test_rec_fields.py        (CPU; exit 0 = all pass)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rec_fields as rf  # noqa: E402
import toy_fixture as tf  # noqa: E402
import grid_study as gs  # noqa: E402

G, R = tf.GAS_TRUTH
MU, K0 = 1e-6, 3e-3


def prim(u):
    rho = u[0]
    v = u[1:4] / rho
    p = (G - 1.0) * (u[4] - 0.5 * rho * np.sum(v * v, axis=0))
    return rho, v, p, p / (rho * R)


def cd(a, ax, N):
    return (np.roll(a, -1, ax) - np.roll(a, 1, ax)) * (N / 2.0)


def rec(N, case, **kw):
    mu = kw.pop("mu", MU)
    return rf.make_field_recorder(np, N, tf.GAS_TRUTH, mu, K0, case, **kw)


def test_meta_complete():
    for case, toy in (("TG", tf.toy_tg_state), ("KH", tf.toy_kh_state)):
        fn, meta = rec(16, case)
        out = fn(toy(16))
        ext = set(meta["external"])
        assert not (set(out) & ext), set(out) & ext                    # no duplicate of grid_study's spectra.npz keys
        assert ext == set(gs.SHELL_KEYS) | set(gs.SHELL_SCALARS) | {"meta_mode_count"}
        assert set(out) | ext == set(meta["units"]) == set(meta["cadence"]), (set(out) | ext) ^ set(meta["units"])
        assert sorted(sum(meta["items"].values(), [])) == sorted(set(out) | ext)
        assert len(meta["items"]) + len(meta["missing"]) == 9
        for k, a in out.items():
            a = np.asarray(a)
            assert a.dtype == (np.float32 if k.startswith("slice_") else np.float64), (k, a.dtype)
    print("ok meta complete (units, cadence, items + missing = 9 ids, dtypes)")


def test_tg_mirror():
    N = 32
    fn, _ = rec(N, "TG")
    o = fn(tf.toy_tg_state(N))
    ks = [k for k in o if k.startswith("mirror_")]
    assert len(ks) == 24
    worst = max(float(o[k]) for k in ks)
    assert worst < 1e-13, worst
    ob = fn(tf.toy_tg_state(N, broken=1e-3))
    # independent: every residual by explicit index maps (cell i -> N-1-i), all 12 x (max, l2)
    rho, v, p, T = prim(tf.toy_tg_state(N, broken=1e-3))
    fl = [N - 1 - i for i in range(N)]
    F = dict(u=v[0], v=v[1], w=v[2], rho=rho, T=T, p=p)
    flip = (lambda a: a[fl], lambda a: a[:, fl], lambda a: a[:, :, fl])
    n_broken = 0
    for nm, ax in (("u", 0), ("v", 1), ("w", 2)):
        r = F[nm] + flip[ax](F[nm])
        assert abs(float(ob["mirror_%s_odd_%s_max" % (nm, "xyz"[ax])]) - np.abs(r).max()) < 1e-15
        assert abs(float(ob["mirror_%s_odd_%s_l2" % (nm, "xyz"[ax])]) - math.sqrt(np.mean(r * r))) < 1e-15
        n_broken += np.abs(r).max() > 1e-5
    for nm in ("rho", "T", "p"):
        for ax in range(3):
            r = F[nm] - flip[ax](F[nm])
            assert abs(float(ob["mirror_%s_even_%s_max" % (nm, "xyz"[ax])]) - np.abs(r).max()) < 1e-15
            assert abs(float(ob["mirror_%s_even_%s_l2" % (nm, "xyz"[ax])]) - math.sqrt(np.mean(r * r))) < 1e-15
            n_broken += np.abs(r).max() > 1e-5
    # the toy's break leaves T even in y (its T term sin(2 pi (x + 2z)) has no y): 11 of 12 broken
    assert n_broken == 11 and float(ob["mirror_T_even_y_max"]) < 1e-13, n_broken
    print("ok TG mirror residuals: symmetric max %.1e; broken: 11/12 > 1e-5 (T even-in-y unbroken by the toy), "
          "all equal to explicit index maps" % worst)


def test_kh_symmetry():
    N = 32
    fn, _ = rec(N, "KH")
    o = fn(tf.toy_kh_state(N))
    ks = [k for k in o if k.startswith("sym")]
    assert len(ks) == 36
    worst = max(float(o[k]) for k in ks)
    assert worst < 1e-13, worst
    ob = fn(tf.toy_kh_state(N, broken=1e-3))
    rho, v, p, T = prim(tf.toy_kh_state(N, broken=1e-3))
    F = dict(rho=rho, u=v[0], v=v[1], w=v[2], p=p, T=T)
    ia = [(i + N // 2) % N for i in range(N)]
    ib = [(i + N // 4) % N for i in range(N)]
    fl = [N - 1 - j for j in range(N)]
    for nm in rf.PRIM:                                # independent residuals by explicit index maps
        f = F[nm]
        sb, sc = (-1.0 if nm == "v" else 1.0), (-1.0 if nm == "w" else 1.0)
        for lab, r in (("a", f - f[ia]), ("b", f - sb * f[ib][:, fl]), ("c", f - sc * f[:, :, fl])):
            assert abs(float(ob["sym%s_%s_max" % (lab, nm)]) - np.abs(r).max()) < 1e-15, (lab, nm)
            assert abs(float(ob["sym%s_%s_l2" % (lab, nm)]) - math.sqrt(np.mean(r * r))) < 1e-15, (lab, nm)
    for lab in "abc":                                 # each residual family sees the break
        m = max(float(ob["sym%s_%s_max" % (lab, nm)]) for nm in rf.PRIM)
        assert m > 1e-5, (lab, m)
    assert float(ob["syma_v_max"]) > 1e-4             # the kx = 1 subharmonic breaks (a) in v
    print("ok KH symmetry residuals (a, b, c): symmetric max %.1e; broken: each of a, b, c > 1e-5; all equal "
          "to explicit index maps" % worst)


def test_parseval_and_split():
    N = 32
    fn, _ = rec(N, "TG")
    u = tf.toy_tg_state(N, broken=0.02)
    o = dict(fn(u))
    grid = gs.shell_grid(np, N)                       # the shell spectra the run writes (grid_study, imported)
    o.update(gs.shell_spectra(np, u, G, R, grid), mode_count=gs.mode_count(np, grid))
    rho, v, p, T = prim(u)
    e = 0.5 * np.mean(np.sum(v * v, axis=0))
    assert abs(o["E_u"].sum() - e) < 1e-13 * e
    assert np.max(np.abs(o["E_u_sol"] + o["E_u_dil"] - o["E_u"])) < 1e-14 * e
    assert o["E_u_dil"].sum() > 1e-6 * e                         # the toy has a dilatational part
    assert abs(o["E_rho"].sum() - 0.5 * np.var(rho)) < 1e-12 * np.var(rho)
    assert abs(o["E_T"].sum() - 0.5 * np.var(T)) < 1e-12 * np.var(T)
    assert int(o["mode_count"].sum()) == N ** 3
    # 1-D spectra: one-sided Parseval on the interpolated plane, and vs a direct DFT
    j0, j1, w = rf.y_interp_weights(N, 0.25)
    assert (j0, j1, w) == (7, 8, 0.5)
    pl = (1 - w) * v[0][:, j0, :] + w * v[0][:, j1, :]
    assert abs(o["E1x_u_y250"].sum() - np.mean(pl ** 2)) < 1e-13
    assert abs(o["E1z_u_y250"].sum() - np.mean(pl ** 2)) < 1e-13
    x = np.arange(N)
    k = 3
    a = np.array([np.sum(pl[:, iz] * np.exp(-2j * np.pi * k * x / N)) / N for iz in range(N)])
    assert abs(o["E1x_u_y250"][k] - 2.0 * np.mean(np.abs(a) ** 2)) < 1e-15
    print("ok Parseval: sum E_u = <|u|^2>/2, sol + dil = total per shell, E_rho/E_T, 1-D one-sided, direct DFT")


def test_1d_cross_grid():
    """smooth toy: the 1-D spectra at the interpolated heights agree across grids; the gap shrinks at 2nd order (the
    linear y-interpolation error), and on a field linear in y around the height they agree to round-off"""
    out = {}
    for N in (32, 64, 128):
        fn, _ = rec(N, "TG")
        out[N] = fn(tf.toy_tg_state(N))
    for key in ("E1x_u_y500", "E1z_T_y500", "E1x_rho_y750", "E1z_v_y250", "E1x_p_y250"):   # (u vanishes at y = 1/4)
        d1 = np.max(np.abs(out[32][key][:6] - out[64][key][:6]))
        d2 = np.max(np.abs(out[64][key][:6] - out[128][key][:6]))
        sc = np.max(np.abs(out[128][key][:6]))
        assert d2 < 2e-3 * sc, (key, d2 / sc)
        assert d2 == 0 or 3.0 < d1 / d2 < 5.0, (key, d1 / d2)
    # exact: a field whose y-dependence is linear across the straddling rows -> interpolation exact on every grid
    res = []
    for N in (16, 32, 64):
        x = (np.arange(N) + 0.5) / N
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        vx = (0.1 + 0.3 * Y) * np.sin(2 * np.pi * 2 * X) * (1 + 0.2 * np.cos(2 * np.pi * Z))
        rho = np.ones_like(X)
        p = np.ones_like(X)
        u = tf._cons(rho, vx, 0 * X, 0 * X, p, G)
        fn, _ = rec(N, "TG")
        res.append(fn(u)["E1x_u_y250"][:4])
    assert np.max(np.abs(res[0] - res[1])) < 1e-15 and np.max(np.abs(res[1] - res[2])) < 1e-15
    print("ok 1-D spectra cross-grid: 2nd-order agreement on the smooth toy, exact on a y-linear field")


def ns_rhs(u, N, mu):
    """independent compressible NS momentum + mass RHS, conservative fluxes, 2nd-order central (bulk viscosity 0)"""
    rho, v, p, T = prim(u)
    Gm = [[cd(v[i], j, N) for j in range(3)] for i in range(3)]
    th = Gm[0][0] + Gm[1][1] + Gm[2][2]
    tau = [[mu * (Gm[i][j] + Gm[j][i] - (2.0 / 3.0 if i == j else 0.0) * th) for j in range(3)] for i in range(3)]
    fr = -sum(cd(rho * v[j], j, N) for j in range(3))
    fm = [-sum(cd(rho * v[i] * v[j] + (p if i == j else 0.0) - tau[i][j], j, N) for j in range(3)) for i in range(3)]
    return np.stack([fr] + fm + [0 * fr])


def test_ke_budget():
    """on an exact toy (smooth KH, fluctuations on, mu = 0.01) with fu = the exact central-difference NS RHS, the
    budget terms sum to the measured d/dt of <rho> k~: the residual is O(dx^2) (ratio ~4 per grid doubling)"""
    rr = []
    for N in (32, 64, 128):
        u = tf.toy_kh_state(N, delta=0.08, broken=0.05)
        fn, _ = rec(N, "KH", mu=0.01, delta=0.08)
        o = fn(u, ns_rhs(u, N, 0.01))
        sc = max(np.max(np.abs(o[k])) for k in ("keb_production", "keb_dissipation", "keb_pressure_dilatation",
                                                  "keb_transport", "keb_dKt_dt"))
        rr.append(np.max(np.abs(o["keb_residual"])) / sc)
        assert abs(np.sum(o["keb_transport"])) < 1e-12 * sc * N           # pure divergence: sums to 0 over y
        assert abs(np.sum(o["keb_mean_convection"])) < 1e-12 * sc * N
        if N == 32:
            rho, v, p, T = prim(u)
            pa = lambda a: a.mean(axis=(0, 2))                            # noqa: E731
            ut = pa(rho * v[0]) / pa(rho)
            vt = pa(rho * v[1]) / pa(rho)
            Ruv = pa(rho * v[0] * v[1]) - pa(rho) * ut * vt                # <rho u''v''> by the algebraic identity
            Rvv = pa(rho * v[1] * v[1]) - pa(rho) * vt * vt
            wt = pa(rho * v[2]) / pa(rho)
            Rwv = pa(rho * v[2] * v[1]) - pa(rho) * wt * vt
            P = -(Ruv * cd(ut, 0, N) + Rvv * cd(vt, 0, N) + Rwv * cd(wt, 0, N))
            assert np.max(np.abs(P - o["keb_production"])) < 1e-12 * sc
            assert np.max(np.abs(Ruv - o["prof_favre_stress_uv"])) < 1e-14
            kt = 0.5 * (pa(rho * np.sum(v * v, axis=0)) - pa(rho) * (ut ** 2 + vt ** 2 + wt ** 2))
            assert np.max(np.abs(kt - o["keb_rhok"])) < 1e-13
            assert abs(np.mean(o["keb_rhs_sum"]) - np.mean(o["keb_dKt_dt"])) < 0.2 * sc
    print("ok KE budget: residual/scale %s, ratios %.2f %.2f" % (["%.2e" % r for r in rr], rr[0] / rr[1], rr[1] / rr[2]))
    # 2nd-order convergence (ratio -> 4; 3.15, 3.28 measured: the toy v bumps have width 0.05 = 6 cells at 128)
    assert rr[2] < 3e-2 and rr[0] / rr[1] > 2.8 and rr[1] / rr[2] > rr[0] / rr[1], rr
    fn, _ = rec(16, "KH")
    assert np.all(np.isnan(fn(tf.toy_kh_state(16))["keb_residual"]))


def test_profiles_hist_slices():
    N = 32
    fn, meta = rec(N, "KH")
    u = tf.toy_kh_state(N, broken=0.01)
    o = fn(u)
    rho, v, p, T = prim(u)
    pa = lambda a: a.mean(axis=(0, 2))                                    # noqa: E731
    assert np.max(np.abs(o["prof_favre_u"] - pa(rho * v[0]) / pa(rho))) < 1e-15
    Tt = pa(rho * T) / pa(rho)
    vt = pa(rho * v[1]) / pa(rho)
    assert np.max(np.abs(o["prof_turb_heat_flux_vT"] - (pa(rho * v[1] * T) - pa(rho) * vt * Tt))) < 1e-13
    assert np.max(np.abs(o["prof_rms_T"] - T.std(axis=(0, 2)))) < 1e-12
    assert np.max(np.abs(o["prof_lambda_dTdy"] - pa(K0 * T ** 3 * cd(T, 1, N)))) < 1e-13
    for nm, fld in (("rho", rho), ("T", T), ("p", p)):
        lo, hi = rf.hist_ranges("KH", tf.GAS_TRUTH, dict(rf.DEFAULTS))[nm]
        c, _ = np.histogram(fld.ravel(), 200, (lo, hi))
        assert np.array_equal(o["hist_" + nm], c)
        assert o["hist_" + nm].sum() + o["hist_%s_under" % nm] + o["hist_%s_over" % nm] == N ** 3
    assert np.array_equal(meta["static"]["hist_edges_rho"], np.linspace(0.0, 2.0, 201))
    fn2, meta2 = rec(64, "KH")                                             # same ranges on every grid
    assert all(np.array_equal(meta["static"][k], meta2["static"][k]) for k in meta["static"] if k.startswith("hist_e"))
    fn3, meta3 = rec(32, "KH", dU=0.2, T_hot=1.0)                          # E3-style params change the ranges
    assert meta3["static"]["hist_edges_T"][-1] == 2.0 and meta3["static"]["hist_edges_omega_mag"][-1] < 100.0
    s = o["slice_x0p5"]
    assert s.dtype == np.float32 and s.shape == (10, N, N)
    assert np.max(np.abs(s[5] - (0.5 * (T[N // 2 - 1] + T[N // 2])).astype(np.float32))) == 0.0
    s0 = o["slice_x0"]
    assert np.max(np.abs(s0[0] - (0.5 * (rho[N - 1] + rho[0])).astype(np.float32))) == 0.0
    sz = o["slice_z0p5"]
    th = cd(v[0], 0, N) + cd(v[1], 1, N) + cd(v[2], 2, N)
    assert np.max(np.abs(sz[9] - (0.5 * (th[:, :, N // 2 - 1] + th[:, :, N // 2])).astype(np.float32))) < 1e-6
    print("ok profiles, Favre, heat flux, histograms (fixed config ranges), slices (face averages, float32)")


def test_jax_matches_numpy():
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
    except Exception as e:                                                  # pragma: no cover
        print("skip jax (%s)" % e)
        return
    N = 16
    for case, toy in (("TG", tf.toy_tg_state), ("KH", tf.toy_kh_state)):
        u = toy(N, broken=0.01)
        fn_n, _ = rf.make_field_recorder(np, N, tf.GAS_TRUTH, 0.01, K0, case)
        fn_j, _ = rf.make_field_recorder(jnp, N, tf.GAS_TRUTH, 0.01, K0, case)
        a = fn_n(u)
        b = fn_j(jnp.asarray(u))
        for k in a:
            bk = np.asarray(b[k])
            assert bk.dtype == np.asarray(a[k]).dtype, k
            ok = np.allclose(bk, a[k], rtol=1e-12, atol=1e-14, equal_nan=True)
            assert ok, (case, k, np.max(np.abs(bk - a[k])))
    print("ok jax.jit recorder == numpy recorder (TG, KH)")


if __name__ == "__main__":
    for t in (test_meta_complete, test_tg_mirror, test_kh_symmetry, test_parseval_and_split, test_1d_cross_grid,
              test_ke_budget, test_profiles_hist_slices, test_jax_matches_numpy):
        t()
    print("ALL PASS")
