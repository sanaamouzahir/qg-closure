"""ol3.py -- job 3 of the order-loss investigation (PLAN.md section 6, verdict rules written before the run): every
remaining candidate cause of the order cap, tested on the real JAX-Fluids f.  Record only, nothing priced.

  march --case C --arm A   the order study of ol.h3 (exact history, own RK3 h/32 reference of the SAME f, formula /
                           member / RK3 ladders) on a modified f.  Arms (installed once at c0, before the reference):
                             stock      the production f (no change)
                             lflive     Riemann flux -> Rusanov with the LIVE local wave speed max(|u_L|+c_L, |u_R|+c_R)
                                        (abs and max: Lipschitz kinks, like the stock HLLC / Einfeldt min-max)
                             lfsoft     Rusanov with a SMOOTH local wave speed 0.5 (sqrt(u_L^2+d^2)+c_L + sqrt(u_R^2+d^2)
                                        +c_R), d = 0.1 x mean sound speed at u(c0): C-infinity in u (the proposed fix)
                             nolim      JAX-Fluids positivity limiters OFF (flux limiter and interpolation limiter
                                        switches set False at trace time), flux unchanged
                             fix        nolim + lfsoft
  aux --case C             the cheap checks on the stock f: limiter census along the trajectory (per state, h/4
                           spacing, interpolation-limited faces and flux-limiter sum); heater source at stage times vs
                           the frozen buffer (bitwise); dependence of f on the closed-over dt (x0.5, x2); float32 / f16
                           in the jaxpr of f and of J v; periodic translation equivariance of f (boundary handling);
                           t-independence of prob.f
    <jax python> -B ol3.py march|aux --case C [--arm A] --out OUT
Every command writes OUT/<arm or aux>/json/... (skips when complete); exit 0 ok, 1 failed."""
import argparse
import json
import math
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import ol  # noqa: E402  (ol's env constants OL_LEAD / OL_WIN / OL_M / OL_M_RK3 / OL_ERR_MIN apply)

CASES = ("KHr_64", "TGVL_64", "H1_64", "Q1a_64", "HOT_64")
C0_OF = {"KHr_64": 200, "TGVL_64": 200, "H1_64": 100, "Q1a_64": 100, "HOT_64": 100}   # stored reference files exist
ARMS = ("stock", "lflive", "lfsoft", "nolim", "fix")
SOFT_D = 0.1                                   # d = SOFT_D x mean sound speed at u(c0)


def gamma_of(case):
    return float(case.cx.gas[0])


def install_flux(case, jax, u_at, kind):
    """Riemann solve -> Rusanov with a live ('lflive') or smooth ('lfsoft') local wave speed; jit caches cleared.
    Raises when f or J v did not change (patch not active)."""
    import jax.numpy as jnp
    rsol = case.cx.ops.RC.ss.convective_flux_solver.riemann_solver
    em = rsol.equation_manager
    g = gamma_of(case)
    rho, vel, p, c = ol.prims(case, u_at)
    d = SOFT_D * float(jnp.mean(c))
    f_before = case.prob._f(u_at)
    j_before = case.prob.jvp(u_at, f_before)

    def rus(primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kw):
        FL = em.get_fluxes_xi(primitives_L, conservatives_L, axis)
        FR = em.get_fluxes_xi(primitives_R, conservatives_R, axis)
        uL, uR = primitives_L[1 + axis], primitives_R[1 + axis]
        aL = jnp.sqrt(g * primitives_L[4] / primitives_L[0])
        aR = jnp.sqrt(g * primitives_R[4] / primitives_R[0])
        if kind == "lflive":
            alpha = jnp.maximum(jnp.abs(uL) + aL, jnp.abs(uR) + aR)
        else:
            alpha = 0.5 * (jnp.sqrt(uL * uL + d * d) + aL + jnp.sqrt(uR * uR + d * d) + aR)
        return 0.5 * (FL + FR) - 0.5 * alpha * (conservatives_R - conservatives_L), None, None
    rsol._solve_riemann_problem_xi_single_phase = rus
    jax.clear_caches()
    f_after = case.prob._f(u_at)
    rf = float(jnp.linalg.norm(f_after - f_before) / jnp.linalg.norm(f_before))
    rj = float(jnp.linalg.norm(case.prob.jvp(u_at, f_before) - j_before) / jnp.linalg.norm(j_before))
    ok = bool(jnp.all(jnp.isfinite(f_after)))
    if not ok or not rf > 1e-10 or not rj > 1e-10:
        raise RuntimeError("%s patch not active (rel change f %.3g, J v %.3g, finite %s)" % (kind, rf, rj, ok))
    return dict(flux=kind, d=d if kind == "lfsoft" else None, rel_change_of_f=rf, rel_change_of_jv=rj,
                rule="Rusanov, alpha = " + ("max(|u_L|+c_L, |u_R|+c_R) (live)" if kind == "lflive" else
                                            "0.5 (sqrt(u_L^2+d^2)+c_L + sqrt(u_R^2+d^2)+c_R) (smooth)"))


def install_nolim(case, jax, u_at):
    """positivity flux limiter and interpolation limiter OFF (trace-time switches); records the change of f at u_at
    (0 when no limiter fires there: not an error)"""
    import jax.numpy as jnp
    ss = case.cx.ops.RC.ss
    f_before = case.prob._f(u_at)
    was = dict(is_flux_limiter=bool(ss.is_flux_limiter),
               is_interpolation_limiter=bool(ss.convective_flux_solver.is_interpolation_limiter))
    ss.is_flux_limiter = False
    ss.convective_flux_solver.is_interpolation_limiter = False
    jax.clear_caches()
    f_after = case.prob._f(u_at)
    return dict(limiters_before=was, limiters_after="off",
                rel_change_of_f_at_c0=float(jnp.linalg.norm(f_after - f_before) / jnp.linalg.norm(f_before)),
                finite=bool(jnp.all(jnp.isfinite(f_after))))


def make_installer(arm):
    def inst(case, jax, u_at):
        info = {"arm": arm}
        if arm in ("nolim", "fix"):
            info["nolim"] = install_nolim(case, jax, u_at)
        if arm in ("lflive", "lfsoft", "fix"):
            info["flux"] = install_flux(case, jax, u_at, "lflive" if arm == "lflive" else "lfsoft")
        return info
    return inst


def march(a):
    """ol.h3 on the arm's f: the arm is installed through ol's install hook (flux 'smooth' path of ol.h3), the stock
    arm runs ol.h3's stock path (with its stored-reference harness)"""
    ol.C0 = C0_OF[a.case]
    out = os.path.join(a.out, a.arm)
    if a.arm == "stock":
        return ol.h3(argparse.Namespace(case=a.case, flux="stock", out=out))
    ol.install_smooth_flux = make_installer(a.arm)
    return ol.h3(argparse.Namespace(case=a.case, flux="smooth", out=out))


def aux(a):
    fp = os.path.join(a.out, "aux", "json", "aux_%s.json" % a.case)
    if ol.done(fp):
        ol.say("aux %s: done" % a.case)
        return 0
    FS, NJ, jax, case, RF = ol.wire(a.case)
    import jax.numpy as jnp
    import re
    C0 = C0_OF[a.case]
    RC = case.cx.ops.RC
    u = case.ref_state(C0)
    out = dict(case=a.case, c0=C0, h_rk3=case.h, commit=ol.git_commit(), job=os.environ.get("SLURM_JOB_ID"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), RC_t=float(RC.t), RC_dt=float(RC.dt),
               heater=RC.forcing_buffers is not None)

    def rel(x, y):
        n = float(jnp.linalg.norm(y))
        return float(jnp.linalg.norm(x - y)) / n if n > 0 else float(jnp.linalg.norm(x - y))

    def block(name, fn):
        try:
            out[name] = fn()
        except Exception as ex:                           # noqa: BLE001
            out[name] = dict(error="%s: %s" % (type(ex).__name__, str(ex)[:300]), tb=traceback.format_exc()[-1200:])
        ol.say("aux %s %s: %s" % (a.case, name, json.dumps(out[name], default=str)[:400]))
        ol.wjson(fp, out)

    # 1. limiter census along the trajectory, per state (RK3 h/4 of the stock f over ol.REFWIN h from c0)
    states = {}

    def census():
        Z = case.R31.Z
        if getattr(Z.L, "jnp", None) is None:
            Z.L.jnp = Z.jnp
        fc = jax.jit(Z.L.make_counted(RC))
        from integrators.baseline import rk3 as RK
        step = RK.make_rk3(case.prob._f, jit=jax.jit)
        uu, ser = u, []
        for j in range(4 * ol.REFWIN + 1):
            if j:
                uu = step(uu, case.h / 4)
            _, c = fc(uu)
            ser.append([j / 4.0, float(c[0]), float(c[1])])
            if j in (0, 2 * ol.REFWIN, 4 * ol.REFWIN):
                states[j] = uu
        lim = [x for x in ser if x[1] > 0 or x[2] > 0]
        jmax = max(ser, key=lambda x: x[1] + x[2])
        if jmax[1] + jmax[2] > 0:                         # keep the most-limited state for the dt check
            k = int(round(4 * jmax[0]))
            uu = u
            for _ in range(k):
                uu = step(uu, case.h / 4)
            states["most_limited"] = uu
        return dict(spacing_h=0.25, span_h=ol.REFWIN, n_states=len(ser), n_states_limited=len(lim),
                    max_interp_limited=max(x[1] for x in ser), max_flux_limiter_sum=max(x[2] for x in ser),
                    first_limited_c=(C0 + lim[0][0]) if lim else None, most_limited=jmax,
                    series=[x for x in ser if x[1] > 0 or x[2] > 0][:400])
    block("census", census)

    # 2. heater source: stage times vs the frozen buffer (bitwise)
    def source():
        if RC.forcing_buffers is None:
            return dict(applies=False, note="no forcing in this case")
        S0 = RC.source_array()
        fcomp = RC.sm.forcings_computer
        res = []
        for lab, t in (("t_state", RC.t), ("t+h/2", RC.t + 0.5 * case.h), ("t+h", RC.t + case.h),
                       ("t+100h", RC.t + 100 * case.h), ("t+1", RC.t + 1.0)):
            S = fcomp.compute_custom_forcing(None, t)
            S = jnp.reshape(S, S0.shape) if S.size == S0.size else S
            res.append(dict(at=lab, max_abs_diff=float(jnp.max(jnp.abs(S - S0))), shape=list(S.shape)))
        return dict(applies=True, rows=res, source_lambda_uses_t=None, S_max=float(jnp.max(S0)))
    block("source", source)

    # 3. dependence of f on the closed-over dt (JAX-Fluids flux limiter: lambda_pos = dt sigma / dx)
    def dtdep():
        rows = []
        dt0 = RC.dt
        try:
            for lab, us in [("c0", u)] + [(str(k), v) for k, v in states.items() if k != 0]:
                f0 = jax.jit(lambda x: RC.f(x))(us)
                r = dict(state=lab)
                for fac in (0.5, 2.0):
                    RC.dt = dt0 * fac
                    jax.clear_caches()
                    r["x%g" % fac] = float(jnp.max(jnp.abs(jax.jit(lambda x: RC.f(x))(us) - f0)))
                    RC.dt = dt0
                    jax.clear_caches()
                rows.append(r)
        finally:
            RC.dt = dt0
            jax.clear_caches()
        return dict(rows=rows, dt_closed_over=dt0)
    block("dt_dependence", dtdep)

    # 4. low precision anywhere in f / J v
    def precision():
        jf = str(jax.make_jaxpr(RC.f)(u))
        jj = str(jax.make_jaxpr(lambda x, v: jax.jvp(RC.f, (x,), (v,))[1])(u, u))
        pat = re.compile(r"\b(f32|f16|bf16)\[")
        return dict(f_low_precision_vars=len(pat.findall(jf)), jv_low_precision_vars=len(pat.findall(jj)),
                    f_f64_vars=len(re.findall(r"\bf64\[", jf)), x64=bool(jax.config.jax_enable_x64),
                    out_dtype=str(case.prob._f(u).dtype))
    block("precision", precision)

    # 5. boundary handling: periodic translation equivariance of f (heater source subtracted: it is not invariant)
    def boundary():
        S = RC.source_array() if RC.forcing_buffers is not None else 0.0
        fu = case.prob._f(u) - S
        rows = []
        for sh, ax in ((7, 1), (13, 2), (21, 3), (32, 1)):
            a_ = case.prob._f(jnp.roll(u, sh, axis=ax)) - S
            rows.append(dict(shift=sh, axis=ax, rel=rel(a_, jnp.roll(fu, sh, axis=ax))))
        return dict(rows=rows, max_rel=max(r["rel"] for r in rows))
    block("boundary", boundary)

    # 6. t-independence of the problem's f
    def tdep():
        return dict(max_abs=float(jnp.max(jnp.abs(case.prob.f(u, 0.0) - case.prob.f(u, case.t0 + 1e3)))))
    block("t_dependence", tdep)
    out["complete"] = True
    ol.wjson(fp, out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("march", "aux"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", required=True, choices=CASES)
    ap.add_argument("--arm", default="stock", choices=ARMS)
    a = ap.parse_args(argv)
    try:
        return {"march": march, "aux": aux}[a.cmd](a)
    except Exception as ex:                               # noqa: BLE001
        print("FAILED %s: %s\n%s" % (a.cmd, ex, traceback.format_exc()), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
