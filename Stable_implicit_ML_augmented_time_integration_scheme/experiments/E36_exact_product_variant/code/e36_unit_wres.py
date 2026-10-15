"""WRES unit checks (laptop CPU, seconds): e31_run.install_fwr / install_sweno on a SMALL 3D state with the STOCK
JAX-Fluids WENO5Z instance (u1reg stock src, nh = 3, real smoothness / polynomials / eps = 1e-30) carrying the
production stable tangent (cost_step_count_run_stats/code/e2_weno_tangent.patch_weno5z_tangent), inside a fake
residual f(u) = - sum_axes (F_{i+1/2} - F_{i-1/2}) / dx of a scalar conservation law with a SMOOTH flux
(Lax-Friedrichs, constant alpha, g(u) = u^2 / 2 + 0.1 sin 3u), periodic 8^3, data with a jump (so the WENO weights are strongly
nonlinear).  The only non-smooth pieces of this f are the WENO5-Z weights, so it isolates what +fwr and +sweno change.
Checks:
  1. install_fwr: live f and exact tangent bitwise unchanged (its own asserts); f_frz(u0; W(u0)) == f(u0);
  2. +fwr residual smooth within a step: the frozen tangent J_frz v equals the central finite difference of
     f_frz(. ; W) to <= 1e-7 relative (h sweep, best h reported) -- the Jacobian consistency test of the spec;
     the same test on the LIVE f (stable tangent) reported beside it (it need not pass: weights switch);
  3. frozen weights from another state (u0 + perturbation): f_frz is affine-linear in u -> FD exact for every h;
  4. install_sweno(k): ops._f retraced (clear_caches), tangent vs FD <= 1e-7 for k = 4, 6; installed-off (k=None)
     bitwise equal to the stock f;
  5. wrapper-off identity: a context with install_fwr installed and no mode set gives the stock f / tangent bitwise.
    python e36_unit_wres.py [out.json]     (u1venv python, PYTHONPATH = u1reg stock src; exit 1 on any failure)
"""
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
E2C = os.path.join(EXP, "cost_step_count_run_stats", "code")
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("E31_LANE", "R")
sys.path.insert(0, E31C)
sys.path.insert(0, E2C)
import e31_run as R  # noqa: E402  (pure python at import)
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jaxfluids.stencils.reconstruction.shock_capturing.weno.weno5_z import WENO5Z  # noqa: E402
import e2_weno_tangent as E2T  # noqa: E402

N, NH, ALPHA = 8, 3, 1.5
DX = 1.0 / N


def norm(a):
    return float(jnp.sqrt(jnp.sum(a * a)))


def make_cx(seed=3):
    rs = WENO5Z(nh=NH, inactive_axes=[])
    E2T.patch_weno5z_tangent(rs)                      # the production stable tangent on the stock instance
    assert rs.eps == 1e-30

    def pad(u):
        return jnp.pad(u, NH, mode="wrap")

    def flux(uL, uR):
        return 0.5 * (g(uL) + g(uR)) - 0.5 * ALPHA * (uR - uL)

    def g(w):                                          # smooth, non-polynomial: central FD has an O(h^2) error
        return 0.5 * w * w + 0.1 * jnp.sin(3.0 * w)

    def f(u):
        b = pad(u)
        out = jnp.zeros_like(u)
        for ax in range(3):
            uL = rs.reconstruct_xi(b, ax, 0)
            uR = rs.reconstruct_xi(b, ax, 1)
            Fx = flux(uL, uR)
            sl_hi = [slice(None)] * 3
            sl_lo = [slice(None)] * 3
            sl_hi[ax], sl_lo[ax] = slice(1, None), slice(0, -1)
            out = out - (Fx[tuple(sl_hi)] - Fx[tuple(sl_lo)]) / DX
        return out
    cfs = types.SimpleNamespace(reconstruction_stencil=rs)
    RC = types.SimpleNamespace(f=f, ss=types.SimpleNamespace(convective_flux_solver=cfs))
    x = (np.arange(N) + 0.5) / N
    X, Y, Zg = np.meshgrid(x, x, x, indexing="ij")
    rng = np.random.RandomState(seed)
    u0 = np.where(X < 0.5, 1.0, 0.2) + 0.1 * np.sin(2 * np.pi * Y) * np.cos(2 * np.pi * Zg) + 0.01 * rng.randn(N, N, N)
    u0 = jnp.asarray(u0)
    ops = types.SimpleNamespace(RC=RC, _f=jax.jit(f), _jC=jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1]))
    return types.SimpleNamespace(ops=ops, S=types.SimpleNamespace(u=u0, h_rk3=1e-3)), rs


class Norm:
    def __init__(self, u):
        pass

    def __call__(self, a):
        return norm(a)


def fd_test(fun, jv, u, v, hs):
    """central FD of fun along v vs jv; returns per-h relative errors and the best."""
    out = {}
    nj = norm(jv)
    for h in hs:
        fd = (fun(u + h * v) - fun(u - h * v)) / (2 * h)
        out["%.0e" % h] = norm(fd - jv) / nj
    best = min(out.values())
    return out, best


def main():
    R.Z = types.SimpleNamespace(jax=jax, jnp=jnp, np=np, S6=types.SimpleNamespace(sync=lambda a: a, Norm=Norm),
                                F=types.SimpleNamespace(finite=lambda a: bool(jnp.all(jnp.isfinite(a)))))
    res, ok = {}, True
    rng = np.random.RandomState(11)
    hs = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    # reference context without wrappers
    cx0, _ = make_cx()
    u0 = cx0.S.u
    v = jnp.asarray(rng.randn(N, N, N))
    f_ref = np.asarray(cx0.ops._f(u0))
    j_ref = np.asarray(cx0.ops._jC(u0, v))
    # 1 + 5: install_fwr
    cx, rs = make_cx()
    R.FWR.update(on=True, enabled=True, src="p", fix=False, W=None)
    info = R.install_fwr(cx)
    f1, j1 = np.asarray(cx.ops._f(u0)), np.asarray(cx.ops._jC(u0, v))
    _, W0 = R.FWR["wcap"](u0)
    ff = np.asarray(R.FWR["f"](u0, W0))
    r1 = {"install_info": info, "f_stock_bitwise_with_wrapper": bool(np.array_equal(f1, f_ref)),
          "tangent_stock_bitwise_with_wrapper": bool(np.array_equal(j1, j_ref)),
          "f_frz_at_own_weights_bitwise": bool(np.array_equal(ff, f_ref)),
          "f_frz_at_own_weights_rel": float(np.linalg.norm(ff - f_ref) / np.linalg.norm(f_ref)),
          "reconstruction_calls_per_f": len(W0)}
    ok &= r1["f_stock_bitwise_with_wrapper"] and r1["tangent_stock_bitwise_with_wrapper"] and \
        r1["f_frz_at_own_weights_rel"] <= 1e-13 and len(W0) == 6
    res["1_install_fwr"] = r1
    # 2: Jacobian consistency of the frozen residual (weights frozen at u0) vs the live residual
    jfz = R.FWR["jC"](u0, v, W0)
    fz = jax.jit(lambda u: R.FWR["f"](u, W0))
    tab_frz, best_frz = fd_test(fz, jfz, u0, v, hs)
    tab_live, best_live = fd_test(cx.ops._f, cx.ops._jC(u0, v), u0, v, hs)
    r2 = {"frozen_fd_rel_err_by_h": tab_frz, "frozen_best": best_frz, "live_fd_rel_err_by_h": tab_live,
          "live_best": best_live, "frozen_vs_live_tangent_rel": norm(jfz - cx.ops._jC(u0, v)) / norm(jfz),
          "criterion": "frozen best <= 1e-7"}
    ok &= best_frz <= 1e-7
    res["2_fd_jacobian_frozen_residual"] = r2
    # 3: weights frozen at ANOTHER state (as at u^P): f_frz(.; W(uP)) is affine in u -> FD error at round-off level
    uP = u0 + 0.05 * jnp.asarray(rng.randn(N, N, N))
    _, WP = R.FWR["wcap"](uP)
    fzP = jax.jit(lambda u: R.FWR["f"](u, WP))
    tab_P, best_P = fd_test(fzP, R.FWR["jC"](u0, v, WP), u0, v, hs)
    lin = norm(fzP(u0 + v) - fzP(u0) - R.FWR["jC"](u0, v, WP)) / norm(R.FWR["jC"](u0, v, WP))
    r3 = {"fd_rel_err_by_h": tab_P, "best": best_P,
          "affinity_defect_rel": lin, "note": "f_frz(.; W) is linear in the buffer -> f_frz(u + v) - f_frz(u) - J v is "
          "the flux nonlinearity only: not zero; the FD test is the criterion"}
    ok &= best_P <= 1e-7
    res["3_fd_jacobian_weights_from_other_state"] = r3
    R.FWR.update(on=False, enabled=False, W=None)
    # 4: sweno
    r4 = {}
    for k in (None, 6, 4):
        cxs, rss = make_cx()
        R.SWENO.update(on=False, delta=None, k=None)
        inf = R.install_sweno(cxs, k)
        fs = cxs.ops._f(u0)
        js = cxs.ops._jC(u0, v)
        tab_s, best_s = fd_test(cxs.ops._f, js, u0, v, hs)
        e = {"install_info": inf, "fd_rel_err_by_h": tab_s, "best": best_s,
             "f_rel_change_vs_stock": float(np.linalg.norm(np.asarray(fs) - f_ref) / np.linalg.norm(f_ref))}
        if k is None:
            e["bitwise_equal_stock_f"] = bool(np.array_equal(np.asarray(fs), f_ref))
            e["bitwise_equal_stock_tangent"] = bool(np.array_equal(np.asarray(js), j_ref))
            ok &= e["bitwise_equal_stock_f"] and e["bitwise_equal_stock_tangent"]
        else:
            ok &= best_s <= 1e-7 and inf["ops_f_retraced_equals_fresh_jit_bitwise"] and not inf["f_u0_bitwise_equal_stock"]
        r4["off" if k is None else "k%d" % k] = e
        R.SWENO.update(on=False, delta=None, k=None)
    res["4_sweno"] = r4
    res["PASS"] = bool(ok)
    print(json.dumps(res, indent=1, default=str))
    if len(sys.argv) > 1:
        os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True)
        with open(sys.argv[1], "w", newline="\n") as fh:
            json.dump(res, fh, indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
