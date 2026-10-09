"""E5f: finite-difference Jacobian products in the E5d scheme (spec 1-2; decisions G1-G7).  Called from E5's
e5_worker with its Ctx `cx`.  Imports jax -> Slurm only.

  F1  accuracy of FD products vs the stable-tangent JVP for v in {f^P, u4, random unit, first three Krylov vectors},
      one-sided eps in {1e-6, 1e-7, 1e-8}, central eps in {1e-4, 1e-5}; max cell-wise difference / field max and its
      location; h per product and the round-off estimate eps_mach ||f^P|| / (h ||v||) (G4); G3 switch proxy
  F2  time per product: FD one-sided, FD central, JVP (t_f of the same job)
  F3  (DSOLVE rows with cfg['fd'])        F4  (E5e march rows with cfg['fd'])
"""
import numpy as np

import e5d_scheme as D
import e5d_work as DW
import e5_core as C
import jax
import jax.numpy as jnp

E = C.E
EPS = float(np.finfo(np.float64).eps)
ONE = (1e-6, 1e-7, 1e-8)
CEN = (1e-4, 1e-5)


def _n(x):
    return C._f(C._norm(x))


def run_F1(cx, e):
    m = int(e["h_mult"])
    h, dt, sch, uP, fP, Nd, rg, N4, S, r = DW._setup_step(cx, m)
    ops = cx.ops
    sch.fP = fP
    nuP = _n(uP)
    # first three Krylov vectors of the outer solve (Arnoldi on A, MGS, v1 = r / ||r||)
    V = [r / _n(r)]
    for j in range(2):
        w = sch.A_horner(V[j])
        for vi in V:
            w = w - C._f(jnp.vdot(vi, w)) * vi
        V.append(w / _n(w))
    dirs = {"fP": fP, "u4": rg["u4"], "random": E.random_unit(uP.shape, 9401), "krylov1": V[0], "krylov2": V[1],
            "krylov3": V[2]}
    grad_rho = None
    out = {}
    for name, v in dirs.items():
        Jv = ops._jC(uP, v)
        nJ = _n(Jv)
        nv = _n(v)
        rows = {}
        fdv = {}
        for kind, epss in (("one", ONE), ("central", CEN)):
            for eps in epss:
                hh = eps * (1.0 + nuP) / nv
                if kind == "one":
                    fd = (ops.f(uP + hh * v) - fP) / hh
                else:
                    fd = (ops.f(uP + hh * v) - ops.f(uP - hh * v)) / (2.0 * hh)
                fdv[(kind, eps)] = fd
                d = fd - Jv
                fm = jnp.max(jnp.abs(Jv), axis=(1, 2, 3))
                cell = jnp.max(jnp.abs(d) / jnp.maximum(fm[:, None, None, None], 1e-300), axis=0)
                idx = np.unravel_index(int(jnp.argmax(cell)), cell.shape)
                rows["%s_%g" % (kind, eps)] = {"rel_l2": _n(d) / nJ, "max_cell_over_field_max": C._f(jnp.max(cell)),
                                               "argmax_cell": [int(i) for i in idx], "h": hh,
                                               "roundoff_estimate": EPS * _n(fP) / (hh * nv)}
        # G3 proxy: cells where the one-sided (1e-7) and central (1e-5) differences disagree by more than 100 x the
        # one-sided round-off scale (non-smooth response = a limiter / stencil switch crossed inside the difference)
        a, b = fdv[("one", 1e-7)], fdv[("central", 1e-5)]
        h7 = 1e-7 * (1.0 + nuP) / nv
        scale = EPS * jnp.max(jnp.abs(fP)) / h7
        sw = jnp.max(jnp.abs(a - b), axis=0) > 100.0 * scale
        rows["switch_proxy_cells"] = int(jnp.sum(sw))
        out[name] = rows
    # where are the worst cells: density-gradient percentile at the argmax of the random direction (shock / edge?)
    rho = np.asarray(uP[0])
    gr = np.sqrt(sum((np.roll(rho, -1, a) - np.roll(rho, 1, a)) ** 2 for a in range(3)))
    pct = {}
    for name in out:
        c = out[name]["one_1e-07"]["argmax_cell"]
        pct[name] = float((gr < gr[tuple(c)]).mean())
    return {"status": "ok", "products": out, "argmax_density_gradient_percentile_one_1e-07": pct,
            "t_f_job_ms": cx.t_f}, {
        "h": "eps (1 + ||u^P||) / ||v|| (stacked 2-norm, G4)", "switch_proxy": "G3: JAX-Fluids does not expose the "
        "per-cell limiter / WENO state without modification; proxy = cells where one-sided (1e-7) and central (1e-5) "
        "differ by > 100 x eps_mach max|f^P| / h (deviation E5f-1)"}


def run_F2(cx, e):
    m = int(e["h_mult"])
    h, dt, sch, uP, fP, Nd, rg, N4, S, r = DW._setup_step(cx, m)
    ops = cx.ops
    v = rg["u4"]
    nv = _n(v)
    hh = 1e-7 * (1.0 + _n(uP)) / nv
    fj = jax.jit(ops.RC.f)
    r1, _ = E.time_callable(lambda: (fj(uP + hh * v) - fP) / hh, ntimed=10)
    r2, _ = E.time_callable(lambda: (fj(uP + hh * v) - fj(uP - hh * v)) / (2.0 * hh), ntimed=10)
    r3, _ = E.time_callable(lambda: ops._jC(uP, v), ntimed=10)
    tf = cx.t_f
    return {"status": "ok", "fd_one_ms": r1["mean_ms"], "fd_central_ms": r2["mean_ms"], "jvp_ms": r3["mean_ms"],
            "fd_one_over_t_f": r1["mean_ms"] / tf, "fd_central_over_t_f": r2["mean_ms"] / tf,
            "jvp_over_t_f": r3["mean_ms"] / tf, "t_f_job_ms": tf}, {"timing": "1 warm-up + 10 timed, block_until_ready"}
