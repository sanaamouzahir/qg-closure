"""integrators.rhs.jaxfluids_split -- RHS adapters for the baselines on the JAX-Fluids stack (E31 / E26 case context):

  flow_rhs(cx)          f - f_heat and the counted full / heat residuals (the split's flow RHS; e12 counted_rhs)
  conduction(...)       the conduction half step of the corrected split (E19 arm ii): the energy row with rho, m, ke
                        fixed, kappa and the Jacobi diagonal re-evaluated at every SDIRK2 stage, <= pic_max fixed-point
                        updates to pic_tol, Jacobi-CG to tau; the SDIRK2 formula itself is integrators.baseline.strang
  acoustic_dt_max(...)  0.9 dx_min / max(c + max_i |v_i|) (the split's sub-step limit, e12 split_tools.dt_ac)
  sbdf2_solver(...)     L = the exact heat Jacobian at u_n and the energy-row GMRES(10) solve of (I - (2/3) dt L) u = b
                        (e8 pred_sbdf2_exact); the SBDF2 formula itself is integrators.baseline.sbdf2

Physics only; every statement is the source's (cited per function).  Imports jax / e6_core inside the functions:
call them after the E31 / E26 context exists (the same e6_core / e8_scheme module objects the context uses are passed
in or found in sys.modules).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(HERE)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(HERE)))
from integrators.baseline import strang as ST  # noqa: E402


def flow_rhs(cx, count=None):
    """(f_full, f_heat, f_full - f_heat); count: a dict with keys 'fC', 'fG' incremented per (traced) call, as
    e12_gpu.counted_rhs."""
    ops = cx.ops

    def fC(x):
        if count is not None:
            count["fC"] += 1
        return ops.RC.f(x)

    def fG(x):
        if count is not None:
            count["fG"] += 1
        return ops.RG.f(x)

    def fdiff(x):
        return fC(x) - fG(x)
    return fC, fG, fdiff


def conduction(cx, kern_cache, tau, pic_max, pic_tol, cg_its, pic, kev, counter=None):
    """cond(u, hc): the corrected split's conduction step of size hc.  Source: experiments/E19_split_order/code/
    e19_gpu.py make_cond_nl (solve / stage verbatim; the two stages through baseline.strang.sdirk2).
    kern_cache: the dict holding the 'kern_picard' kernels (E19 uses e8_scheme._KERN); cg_its, pic, kev: the lists /
    counter the source appends to; counter: dict with key 'cond' (E15 SPC) or None."""
    import math  # noqa: F401
    import types
    import numpy as np
    import jax.numpy as jnp
    import e6_core as C
    ops = cx.ops
    sc = ops.sc
    gs = ST.GAMMA
    assert gs == 1.0 - 1.0 / math.sqrt(2.0)
    cnp = np.asarray([1.0, -gs])
    cc = jnp.asarray(cnp)

    def solve(kp, kf, D, hc, rhs, y0):
        dS = jnp.asarray(C.jacobi_diag(types.SimpleNamespace(dK=sc.diagK(kf), D=D), cnp, hc))
        y, it, _ = kp.cg((kf, D), cc, hc, rhs, y0, jnp.asarray(tau), jnp.asarray(C.INNER_MAXIT), dS, jnp.asarray(True))
        cg_its.append(int(it))
        return y

    def stage(kp, kf, D, hc, rhs, rec):
        y = solve(kp, kf, D, hc, rhs, jnp.zeros_like(rhs))       # first solve with the latest kappa, zero start
        n, rel = 0, None
        for _ in range(pic_max):
            kf = sc.kappa_faces(y)
            kev[0] += 1
            yn = solve(kp, kf, D, hc, rhs, y)
            rel = float(jnp.linalg.norm(yn - y)) / max(float(jnp.linalg.norm(yn)), 1e-300)
            y, n = yn, n + 1
            if rel <= pic_tol:
                break
        rec.append({"updates": n, "last_rel_change": rel})
        return y

    def cond(u, hc):
        erp = C.EnergyRow(ops, u, "picard")                       # kappa(T_n), D = rho c_v (production)
        if "kern_picard" not in kern_cache:
            kern_cache["kern_picard"] = C.Kernels(erp)
        kp = kern_cache["kern_picard"]
        ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]
        en = u[4] - ke
        hold = {}

        def stage_solve(rhs, k):
            if k == 1:
                y1 = stage(kp, erp.kf, erp.D, hc, rhs, pic)
                hold["y1"] = y1
                return erp.D * y1
            kf1 = sc.kappa_faces(hold["y1"])                      # stage 2 starts from kappa(T of stage 1)
            kev[0] += 1
            y2 = stage(kp, kf1, erp.D, hc, rhs, pic)
            return erp.D * y2
        e2 = ST.sdirk2(stage_solve, en, gs)
        if counter is not None:
            counter["cond"] += 1
        return u.at[4].set(e2 + ke)
    return cond


def acoustic_dt_max(cx, prims, cfl=0.9, counter=None):
    """dt_ac(u) = cfl dx_min / max(sqrt(g p / rho) + max_i |v_i|); prims = the JAX-Fluids primitive map (WK._prims).
    Source: e12_gpu.split_tools.dt_ac."""
    import jax.numpy as jnp
    g, R_ = cx.gas
    dxm = min(cx.ops.sc.dx)

    def dt_ac(u):
        if counter is not None:
            counter["dt_ac"] += 1
        rho, vel, p, _ = prims(u, g, R_)
        cmax = float(jnp.max(jnp.sqrt(g * p / rho) + jnp.max(jnp.abs(vel), axis=0)))
        return cfl * dxm / cmax
    return dt_ac


def sbdf2_solver(ops, un, dt, tau, e8s):
    """(Lx, solve): Lx = e8s.Lop(ops, un, 'exact') (= ops._jG(u_n, .) on all five fields) and solve(b, coeffs) ->
    (u, rec) by the energy-row reduction + GMRES(10) to tau.  Source: e8_scheme.pred_sbdf2_exact (e8s = that module,
    which owns the kernel cache _KERN and imports e6_core as C)."""
    C = e8s.C
    Lx = e8s.Lop(ops, un, "exact")

    def solve(b, coeffs):
        ops.un = un                                     # EnergyRow('exact').coupling uses ops.L -> J_G at ops.un
        er = C.EnergyRow(ops, un, "exact")
        key = "kern_exact_" + er.mode
        if key not in e8s._KERN:
            e8s._KERN[key] = C.Kernels(er)
        kern = e8s._KERN[key]
        kern.er = er
        fs = C.FactorSolver(ops, er, kern, dt)
        uP, _, rec = fs.solve(b, coeffs, "gmres10", tau)
        return uP, rec
    return Lx, solve
