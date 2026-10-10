"""E29 check: dt L_lin reproduces the linear part of dt J (spec 1: 'to 1e-10').
J = Jacobian of the REAL linear-weight JAX-Fluids residual (convective + viscous + heat); its linear (non-heat) part
J - L with L = the exact heat JVP.  Compared against L_lin = L_conv (upwind-5 derivative of the cell flux Jacobian +
Roe |A| dissipation, e29_ops.ConvLin) + L_visc (jvp of the production viscous residual).
  (a) UNIFORM state with a mean flow in all three directions (rho 1, u (0.3, -0.2, 0.15), p 0.6) and with heat on:
      J is exactly linear there; J v by jvp (exact) and by the production FD product (eps 1e-7, f_n reused).
      Pass: |dt (J - L) v - dt L_lin v| / |dt (J - L) v| <= 1e-10 (jvp).
  (b) the developed small-grid TGV state (non-uniform): the same ratio, reported (not a pass criterion: L_lin is the
      frozen-coefficient operator; the difference is the variable-coefficient / characteristic-reconstruction part).
Random smooth and white-noise directions v.  Output results/P3/llin_check.json."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e29_jxf as JX  # noqa: E402
import e29_ops as O  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def check(S, label, rng):
    ops = JX.make_ops(S)
    g, Rg = JX.gas_of(S)
    gas = O.Gas(g, Rg)
    un = S.u
    N = un.shape[1]
    dx = 1.0 / N
    cl = O.ConvLin(gas, un, dx)
    conv = jax.jit(cl.apply_real)
    Llin = lambda v: conv(v) + ops._jV(un, v)  # noqa: E731
    fn = ops._f(un)
    unl2 = float(jnp.linalg.norm(un))
    out = []
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    scale = np.asarray(jnp.max(jnp.abs(un.reshape(5, -1)), axis=1)).reshape(5, 1, 1, 1)
    dirs = {"smooth": np.stack([np.sin(2 * np.pi * (X + 2 * Y) + k) * np.cos(2 * np.pi * Z * (k + 1)) for k in range(5)]),
            "white": rng.standard_normal(un.shape)}
    for nm, v in dirs.items():
        v = jnp.asarray(v * scale)
        Jv = ops._jC(un, v)
        Lv = ops._jG(un, v)
        e = 1e-7 * (1.0 + unl2) / float(jnp.linalg.norm(v))
        Jfd = (ops._f(un + e * v) - fn) / e
        ref = Jv - Lv
        ll = Llin(v)
        den = float(jnp.linalg.norm(ref))
        rec = {"state": label, "dir": nm, "jvp_vs_Llin": float(jnp.linalg.norm(ref - ll)) / den,
               "fd_vs_Llin": float(jnp.linalg.norm(Jfd - Lv - ll)) / den,
               "fd_vs_jvp": float(jnp.linalg.norm(Jfd - Jv)) / float(jnp.linalg.norm(Jv)),
               "visc_share": float(jnp.linalg.norm(ops._jV(un, v))) / den}
        print(json.dumps(rec), flush=True)
        out.append(rec)
    return out


def main():
    rng = np.random.default_rng(7)
    res = []
    for N in (16,):
        S = JX.LapState("TGV", N)
        g, Rg = JX.gas_of(S)
        rho, vel, p = 1.0, (0.3, -0.2, 0.15), 0.6
        E = p / (g - 1) + 0.5 * rho * sum(a * a for a in vel)
        ub = np.array([rho, rho * vel[0], rho * vel[1], rho * vel[2], E])
        S.u = jnp.asarray(np.broadcast_to(ub[:, None, None, None], (5, N, N, N)).copy())
        res += check(S, "uniform_flow_%d" % N, rng)
        try:
            Sd = JX.developed_state("TGV", N)
            res += check(Sd, "TGV_developed_%d_t%.2f" % (N, Sd.t), rng)
        except Exception as ex:  # state not built yet
            print("developed state unavailable:", repr(ex)[:200])
    os.makedirs(os.path.join(E29, "results", "P3"), exist_ok=True)
    json.dump({"doc": __doc__, "rows": res, "pass_uniform_1e-10": all(r["jvp_vs_Llin"] <= 1e-10 for r in res
                                                                      if r["state"].startswith("uniform"))},
              open(os.path.join(E29, "results", "P3", "llin_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
