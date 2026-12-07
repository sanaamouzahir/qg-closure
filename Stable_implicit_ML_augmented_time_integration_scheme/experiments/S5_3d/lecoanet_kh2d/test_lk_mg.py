"""test_lk_mg.py -- ruling 1 (23 Nov): the x-y multigrid (lk_mg) against the LOCKED cubic one (x3_heatpc, unchanged).
  levels        (numpy) the x-y hierarchy accepts the slabs N x 2N x 5 (N = 128, 256, 512, 1024) and the 64^3 cube; the
                locked one still refuses the slabs (test_lk_slab.py) and is unchanged after install/uninstall
  helpers       lk_patch.hf_fraction == cs_case.hf_fraction on a 64^3 cube; lk_patch.grid_of on slab and stock labels
  cube          (jax, real modules) on the 64^3 Taylor-Green case of ctx16 (kappa 0.05 T^3, its own transport; no lk
                transport patch): rhs/jaxfluids_heat.L3D.solve with the locked MG, then with the x-y MG, same state,
                same right side, for the ARK3 / ARK4 real shifts and the HERM factor shifts (real G1, complex G23 / G45)
                at dt = 10, 50, 200 h_RK3: both solves meet GMRES's own stop (the TRUE relative residual of the
                energy-row system <= SOLVE_TOL 1e-10, as reported by L3D); their solutions differ by <= 1e-8 relative
                (solve tolerance x a conditioning margin); the five-field residual |w - g dt J_G w - b| / |b| of both
                is recorded (<= 1e-8: the energy-row reduction's conditioning); GMRES iterations side by side
                -> LK_MG_CUBE json (env, default ./lk_mg_cube.json)
    <jax py> -B test_lk_mg.py [--no-cube]"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lk_mg  # noqa: E402

RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-10s %s  %s" % (name, "ok  " if ok else "FAIL", info), flush=True)


def levels():
    import numpy as np
    X = lk_mg.x3()
    out = {}
    for sh in ((128, 256, 5), (256, 512, 5), (512, 1024, 5), (1024, 2048, 5), (64, 64, 64)):
        n = sh
        dx = (1.0 / n[0], 2.0 / n[1], 4.0 / n[0])
        # the hierarchy is built from shapes only: small proxies of the same shape class are too slow to allocate at
        # 1024 x 2048 x 5 in a unit test, so the level shapes are derived on a strided view of one allocation
        D = np.broadcast_to(np.float64(1.0), n)
        kf = tuple(np.broadcast_to(np.float64(2e-5), n) for _ in range(3))
        levs = lk_mg.build_levels_xy(np, kf, D, dx)
        out[str(sh)] = [tuple(int(s) for s in L["D"].shape) for L in levs]
    ok = (out[str((128, 256, 5))][-1] == (8, 16, 5) and len(out[str((1024, 2048, 5))]) == 8 and
          out[str((64, 64, 64))][-1] == (8, 8, 64))
    locked_ok = X.build_levels.__module__ == "x3_heatpc" and not lk_mg.STATE["installed"]
    check("levels", ok and locked_ok, shapes={k: (v[0], v[-1], len(v)) for k, v in out.items()})


def helpers():
    import numpy as np
    import lk_patch as LP
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "nn2_inloop1", "cs16"))
    import cs_case
    u = np.random.default_rng(1).standard_normal((5, 64, 64, 64))
    a, b = LP.hf_fraction(u, np), cs_case.hf_fraction(u, np)
    g = (LP.grid_of("LKH_256_c2em05"), LP.grid_of("KHk0p048_64"), LP.cells_of("LKH_256_c2em05"))
    check("helpers", max(abs(x - y) for x, y in zip(a, b)) < 1e-14 and g == (256, 64, 256 * 512 * 5),
          hf_maxdiff=max(abs(x - y) for x, y in zip(a, b)), grid_of=g)


def cube(out_json):
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
    import ctx16
    t0 = time.time()
    cx = ctx16.make_ctx("TGV16", N=64)
    import jax.numpy as jnp
    import e6_core as C
    from integrators.rhs import jaxfluids_heat as JH
    print("  64^3 TGV context %.0f s, h_RK3 %.3e" % (time.time() - t0, cx.S.h_rk3), flush=True)
    u = cx.S.u
    prob = JH.make_problem(cx, cx.norm_weights)
    rng = np.random.default_rng(11)
    b = jnp.asarray(rng.standard_normal(u.shape) * np.abs(np.asarray(u)).max(axis=(1, 2, 3))[:, None, None, None])
    shifts = (("ARK3 gamma", 0.4358665215084590), ("ARK4 gamma", 0.25), ("HERM G1", float(C.G1)),
              ("HERM G23", complex(C.G23)), ("HERM G45", complex(C.G45)))
    rows = []
    sols = {}
    for mode in ("locked", "xy"):
        if mode == "xy":
            lk_mg.install()
        else:
            lk_mg.uninstall()
        L = prob.Lmake(u)
        for M in (10, 50, 200):
            dt = M * cx.S.h_rk3
            for nm, g in shifts:
                bb = b.astype(jnp.complex128) if isinstance(g, complex) else b
                t1 = time.perf_counter()
                w, its = L.solve(g, bb, dt)
                wall = time.perf_counter() - t1
                Jw = (cx.ops._jG(u, jnp.real(w)) + 1j * cx.ops._jG(u, jnp.imag(w))) if isinstance(g, complex) \
                    else cx.ops._jG(u, w)
                tr = float(jnp.linalg.norm(w - g * dt * Jw - bb) / jnp.linalg.norm(bb))
                rec = prob.take()[-1]
                sols[(mode, M, nm)] = w
                rows.append(dict(mode=mode, M=M, shift=nm, its=int(its), true_rel=tr, rel_true_solver=rec["rel_true"],
                                 wall_s=wall))
                print("    %-6s M %4d %-10s its %3d  true rel %.2e  (%.2f s)" % (mode, M, nm, its, tr, wall), flush=True)
    lk_mg.uninstall()
    table, ok = [], True
    for M in (10, 50, 200):
        for nm, _g in shifts:
            a, c = sols[("locked", M, nm)], sols[("xy", M, nm)]
            d = float(jnp.linalg.norm(a - c) / jnp.linalg.norm(a))
            ra = [r for r in rows if r["mode"] == "locked" and r["M"] == M and r["shift"] == nm][0]
            rc = [r for r in rows if r["mode"] == "xy" and r["M"] == M and r["shift"] == nm][0]
            good = (d <= 1e-8 and ra["rel_true_solver"] <= JH.SOLVE_TOL and rc["rel_true_solver"] <= JH.SOLVE_TOL and
                    ra["true_rel"] <= 1e-8 and rc["true_rel"] <= 1e-8)
            ok = ok and good
            table.append(dict(M=M, shift=nm, its_locked=ra["its"], its_xy=rc["its"], sol_rel_diff=d,
                              true_rel_locked=ra["true_rel"], true_rel_xy=rc["true_rel"],
                              solver_rel_locked=ra["rel_true_solver"], solver_rel_xy=rc["rel_true_solver"], ok=good))
    vc = dict(locked=dict(nlev=lk_mg.x3().mg_nlev(64), fine_eq_per_vcycle=lk_mg.x3().vcycle_cost(lk_mg.x3().mg_nlev(64))),
              xy=lk_mg.vcycle_level_apps_xy((64, 64, 64)))
    rec = dict(case="TGV16 scaled to 64^3 (ctx16: kappa 0.05 T^3, u(0)), right side: seeded normal x per-field max",
               tolerance=JH.SOLVE_TOL, rows=rows, table=table, vcycle=vc, ok=ok,
               rule="both solves: L3D's own true residual <= SOLVE_TOL; five-field residual <= 1e-8; solution "
                    "difference <= 1e-8 relative")
    with open(out_json, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("  side by side (GMRES iterations, locked | x-y):")
    for r in table:
        print("    M %4d %-10s %3d | %3d   diff %.1e" % (r["M"], r["shift"], r["its_locked"], r["its_xy"],
                                                         r["sol_rel_diff"]))
    check("cube", ok, n=len(table), json=out_json)


def main():
    levels()
    helpers()
    if "--no-cube" not in sys.argv:
        cube(os.environ.get("LK_MG_CUBE", os.path.abspath("lk_mg_cube.json")))
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_lk_mg: %d checks, failed %s" % (len(RES), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
