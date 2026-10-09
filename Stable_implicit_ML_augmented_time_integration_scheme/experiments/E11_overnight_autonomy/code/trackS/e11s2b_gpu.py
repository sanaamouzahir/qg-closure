"""E11 Track S2b (coordinator follow-up 2026-10-07): is WENO-Z weight switching what makes f non-smooth in time?
Imports jax -> Slurm GPU jobs only (--remaining / --groups import no jax).
    python e11s2b_gpu.py --group <G>  |  --remaining  |  --groups
Groups, in chain order:
  L   Taylor-Green 128^3, kappa0/100, LINEAR-WEIGHT reconstruction (UPWIND5 of e11s_gpu: JAX-Fluids WENO5Base with the
      weights fixed at d = 1/10, 6/10, 3/10), limiters as in the lane (on), stock JVP (exact for fixed weights).
  Z6  Taylor-Green 128^3, kappa0/100, WENO5-Z with eps = 1e-6 instead of JAX-Fluids' value: a subclass of JAX-Fluids'
      WENO5Z whose __init__ sets self.eps = 1e-6 (registered in memory as "WENO5-Z-EPS1E-6"; class __name__ kept
      "WENO5Z" so the stable-tangent installer accepts it; the tangent reads rs.eps at install = 1e-6).  Live value
      read back.
  W   (lower priority) weak heater 128^3, kappa0/100, linear weights, positivity limiters OFF (E8b clean switch:
      State.lane_limiters = 'off' -> e2_wrapper.numerical_setup_for pops the positivity block).
Each arm (ONE change against the Track S Taylor-Green run; W = Track S weak-heater run with limiters off):
  setup  read-back of the parsed / live reconstruction (and eps / limiters); faithfulness of the counting f; limiter
         activation counts at u0 and (L, Z6) of the BASELINE WENO-Z f along the Track S Taylor-Green reference states,
         (W) of the limiter-ON linear-weight f along the Track S weak-heater reference states.
  ref    fresh compensated SSP-RK3 marches at h/16, h/8, h/4, h/2 in THIS discretisation; Richardson (h/8 vs h/4) and
         Kahan h/16; own errors with p = 3 AND re-estimated with the observed order p of the fine marches; observed
         orders log2(|h/2-h/4|/|h/4-h/8|) and log2(|h/4-h/8|/|h/8-h/16|) at every kept time; limiter counts per level.
  rk3    RK3 alone (counting copy of e6_core.make_rk3), global to t0 + 64h and one step from t0 + JN h; counts.
  local|EX, EX|M*  new scheme, exact slope (e8b make_variant 'EX'), stop |G| <= 1e-9 |G0|, cap 50; counts per step.
Limiter count = what JAX-Fluids' compute_rhs returns in its PositivityCounter (discarded by E2Residual.f): the number
of interpolation-limited cell faces, and the flux-limiter sum of (1 - theta) (0 when inactive).  Population: every f
evaluation of the run (scheme: all f calls incl. FD perturbations; JVPs not counted; RK3: its 3 stage evaluations).
"""
import argparse
import copy
import gc
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e11s_gpu as B                                  # read-only reuse of Track S helpers (globals re-pointed below)

E11 = B.E11
RES = os.path.join(E11, "results", "trackS2b")
B.RES, B.ENT, B.CACHE, B.LOGS = RES, os.path.join(RES, "entries"), os.path.join(RES, "refcache"), \
    os.path.join(E11, "logs", "trackS2b")
TRACKS_CACHE = os.path.join(E11, "results", "trackS", "refcache")      # Track S references, READ-ONLY
MS = B.MS
B.JN.update({"L": 8, "Z6": 8, "W": 64})
Z6_KEY, Z6_EPS = "WENO5-Z-EPS1E-6", 1e-6


def plan():
    out = []
    for a in ("L", "Z6", "W"):
        out.append((a, ["%s|setup" % a, "%s|ref" % a, "%s|rk3" % a, "%s|local|EX" % a]
                    + ["%s|EX|M%d" % (a, m) for m in MS]))
    return out


def remaining():
    return sum(0 if B.done(e) else 1 for _, ents in plan() for e in ents)


# ================================================================================================ jax part
def _imports():
    global G, np, P, S6, WK, E, ST, jax, jnp
    B._imports()
    G, np, P, S6, WK, E, ST, jax, jnp = B.G, B.np, B.P, B.S6, B.WK, B.E, B.ST, B.jax, B.jnp
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES, "histories")), ("STEPS_DIR", os.path.join(RES, "steps")),
                 ("LOGS_DIR", B.LOGS), ("PROGRESS_LOG", os.path.join(B.LOGS, "e8_redirect.log")),
                 ("STOP_FILE", os.path.join(RES, "STOP"))):
        setattr(P, k, v)


def make_counted(R):
    """Copy of e2_wrapper.E2Residual.f (same stage sequence) that ALSO returns JAX-Fluids' positivity counter as
    [interpolation-limited faces, flux-limiter sum (1 - theta)] (None -> 0)."""
    def fc(u):
        nh = R.nh
        cons = jnp.pad(u, ((0, 0), (nh, nh), (nh, nh), (nh, nh)), mode="wrap")
        prim = R.em.get_primitives_from_conservatives(cons)
        fe, fv = R.hm.fill_edge_halos_material, R.hm.fill_vertex_halos_material
        prim, cons = R.hm.perform_halo_update_material(prim, R.t, fe, fv, cons, ml_setup=R.ml_setup)
        T = None
        if R.is_T:
            T = R.mm.get_temperature(prim)
            T = R.hm.perform_outer_halo_update_temperature(T, R.t, fe, fv)
        rhs, pc, _ = R.ss.compute_rhs(cons, prim, T, R.t, R.dt, forcing_buffers=R.forcing_buffers,
                                      ml_setup=R.ml_setup)
        out = rhs.euler_buffers.conservatives
        if out.shape == R.padded_shape:
            out = R.interior(out)
        z = jnp.zeros((), dtype=out.dtype)
        ci = z if pc.interpolation_limiter is None else jnp.asarray(pc.interpolation_limiter, dtype=out.dtype)
        cf = z if pc.flux_limiter is None else jnp.asarray(pc.flux_limiter, dtype=out.dtype)
        return out, jnp.stack([ci, cf])
    return jax.jit(fc)


def install_counter(cx):
    """cx.ops._f -> counting wrapper (same f); counts accumulated on device in cx.cnt."""
    fc = make_counted(cx.ops.RC)
    cx.fc = fc
    cx.cnt = {"c": jnp.zeros(2), "n": 0}

    def fcount(u):
        out, c = fc(u)
        cx.cnt["c"] = cx.cnt["c"] + c
        cx.cnt["n"] += 1
        return out
    cx.ops._f = fcount

    def rk3c(u, dt):
        k0, c0 = fc(u)
        u1 = u + dt * k0
        k1, c1 = fc(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k1)
        k2, c2 = fc(u2)
        return u / 3.0 + (2.0 / 3.0) * (u2 + dt * k2), c0 + c1 + c2
    cx.rk3c = jax.jit(rk3c)


def cnt_now(cx):
    return [float(x) for x in np.asarray(cx.cnt["c"])], cx.cnt["n"]


def cdiff(a, b):
    return {"interp_faces": b[0][0] - a[0][0], "flux_sum": b[0][1] - a[0][1], "n_f": b[1] - a[1]}


# ------------------------------------------------------------------------------------------------ contexts
def ctx_arm(arm):
    reg = B.register_upwind5()
    import jaxfluids.stencils as JS
    from jaxfluids.stencils.reconstruction.shock_capturing.weno.weno5_z import WENO5Z as JXF_WENO5Z
    if Z6_KEY not in JS.DICT_SPATIAL_RECONSTRUCTION:
        class WENO5Z(JXF_WENO5Z):
            """JAX-Fluids WENO5Z with eps = 1e-6 (only change)."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.eps_jaxfluids = getattr(self, "eps", None)
                self.eps = Z6_EPS
        WENO5Z.__qualname__ = "WENO5Z_eps1e-6"
        JS.DICT_SPATIAL_RECONSTRUCTION[Z6_KEY] = WENO5Z
    key = {"L": B.UPW, "Z6": Z6_KEY, "W": B.UPW}[arm]
    orig = ST.State

    class ArmState(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.num = copy.deepcopy(self.num)
            gd = self.num["conservatives"]["convective_fluxes"]["godunov"]
            self.recon_original = gd["reconstruction_stencil"]
            gd["reconstruction_stencil"] = key
            if arm == "W":
                self.lane_limiters_registry = self.lane_limiters
                self.lane_limiters = "off"

        def residual(self, term_set, stable_tangent):
            return super().residual(term_set, stable_tangent and arm == "Z6")   # linear: stock JVP is exact
    ST.State = ArmState
    try:
        cx = WK.Ctx("TGVr" if arm in ("L", "Z6") else "Q1a", 128, "kappa/100")
    finally:
        ST.State = orig
    RC = cx.ops.RC
    parsed = RC.im.numerical_setup.conservatives.convective_fluxes.godunov.reconstruction_stencil
    live = RC.ss.convective_flux_solver.reconstruction_stencil
    from e2_weno_tangent import is_installed
    from e2_wrapper import positivity_readback
    info = {"arm": arm, "registry_key": key, "registration_upwind5": reg, "setup_original": cx.S.recon_original,
            "parsed_setup_class": getattr(parsed, "__qualname__", str(parsed)),
            "parsed_is_registered_class": parsed is JS.DICT_SPATIAL_RECONSTRUCTION[key],
            "live_class": type(live).__qualname__, "live_is_registered_class":
                type(live) is JS.DICT_SPATIAL_RECONSTRUCTION[key],
            "live_eps": getattr(live, "eps", None), "jaxfluids_eps_before_override": getattr(live, "eps_jaxfluids", None),
            "stable_tangent_installed": bool(is_installed(live)), "jvp_rule": cx.ops.jvp_rule,
            "lane_limiters": cx.S.lane_limiters, "positivity_readback": positivity_readback(RC)}
    assert info["parsed_is_registered_class"] and info["live_is_registered_class"], info
    if arm == "Z6":
        assert info["live_eps"] == Z6_EPS and info["stable_tangent_installed"], info
    cx.recon_info = info
    install_counter(cx)
    return cx


def counts_along(Rf, names_js):
    fc = make_counted(Rf)
    out = {}
    for nm, j in names_js:
        p = os.path.join(TRACKS_CACHE, "%s_j%04d.npy" % (nm, j))
        if os.path.exists(p):
            _, c = fc(jnp.asarray(np.load(p)))
            out["%s_j%d" % (nm, j)] = [float(x) for x in np.asarray(c)]
    return out


def run_setup(cx, arm):
    info = dict(cx.recon_info)
    u = cx.S.u
    f0 = S6.sync(cx.ops.RC.f(u))
    out, c = cx.fc(u)
    info["counting_f_vs_E2Residual_f_rel_l2"] = WK.rel_l2(out, f0)
    info["counts_at_u0"] = [float(x) for x in np.asarray(c)]
    if arm in ("L", "Z6"):
        Sw = ST.State("TGVr", 128, allow_unverified=P.tgv128_verified() is True)
        tag, js = "S1", (0, 1, 2, 4, 6, 7, 8, 9, 10, 12, 16, 64)
        what = "baseline WENO-Z (JAX-Fluids eps), limiters on, Taylor-Green kappa0/100, at the Track S reference states"
    else:
        Sw = ST.State("Q1a", 128)
        Sw.num = copy.deepcopy(Sw.num)
        Sw.num["conservatives"]["convective_fluxes"]["godunov"]["reconstruction_stencil"] = B.UPW
        tag, js = "S2", (0, 1, 2, 4, 8, 56, 60, 62, 63, 64, 65, 66, 68, 72)
        what = "linear weights, limiters ON (the Track S weak-heater discretisation), at the Track S reference states"
    tc = Sw.case["material_properties"]["transport"]["thermal_conductivity"]
    tc["value"] = "lambda T: 0.01*(%s)(T)" % tc["value"]
    Rw = Sw.residual("C", arm in ("L", "Z6") and False)
    info["counts_comparison_population"] = what
    info["counts_comparison"] = counts_along(Rw, [("%s_R" % tag, j) for j in js])
    info["status"] = "ok"
    del Rw, Sw
    gc.collect()
    return info


# ------------------------------------------------------------------------------------------------ reference
def kmarch_c(cx, u0, nh, h, k, keep):
    """Counting copy of e11s_gpu.kmarch (compensated SSP-RK3 at h/k)."""
    fc = cx.fc

    def step(hi, lo, dt):
        k0, c0 = fc(hi + lo)
        k1, c1 = fc(hi + (lo + dt * k0))
        k2, c2 = fc(hi + (lo + 0.25 * dt * (k0 + k1)))
        inc = (dt / 6.0) * (k0 + k1 + 4.0 * k2)
        s = hi + inc
        bb = s - hi
        err = (hi - (s - bb)) + (inc - bb)
        lo = lo + err
        s2 = s + lo
        lo = lo - (s2 - s)
        c = c0 + c1 + c2
        return s2, lo, c, (jnp.sum(c) > 0).astype(c.dtype)
    stepj = jax.jit(step)
    hi, lo = u0, jnp.zeros_like(u0)
    tot, nz = jnp.zeros(2), jnp.zeros(())
    out = {0: np.asarray(u0)} if 0 in keep else {}
    for j in range(1, nh + 1):
        for _ in range(k):
            hi, lo, c, z = stepj(hi, lo, h / k)
            tot, nz = tot + c, nz + z
        if j in keep:
            out[j] = np.asarray(S6.sync(hi + lo))
            if not np.isfinite(out[j]).all():
                raise FloatingPointError("Kahan march non-finite at j=%d (h/%d)" % (j, k))
    return out, {"interp_faces": float(tot[0]), "flux_sum": float(tot[1]), "substeps_with_activation": float(nz),
                 "substeps": nh * k}


def build_ref(cx, tag):
    h, u0 = cx.S.h_rk3, cx.S.u
    keep = set(B.keep_set(tag))
    nh = max(keep)
    t0 = time.perf_counter()
    mk, cnt = {}, {}
    for k in (16, 8, 4, 2):
        t1 = time.perf_counter()
        mk[k], cnt["h/%d" % k] = kmarch_c(cx, u0, nh, h, k, keep)
        B.log("   %s ref march h/%d to %d h done in %.0f s" % (tag, k, nh, time.perf_counter() - t1))
    est = {}
    for j in sorted(keep):
        f16, f8, f4, f2 = mk[16][j], mk[8][j], mk[4][j], mk[2][j]
        R = f8 + (f8 - f4) / 7.0
        R4 = f4 + (f4 - f2) / 7.0
        B.save(B.rname(tag, "R"), j, R)
        B.save(B.rname(tag, "K16"), j, f16)
        nrm = S6.Norm(jnp.asarray(R))
        d42, d84, d168 = (nrm(jnp.asarray(x)) for x in (f4 - f2, f8 - f4, f16 - f8))
        e = {"estA": d84 / 7.0, "estB": nrm(jnp.asarray(R - R4)), "estK16": d168 / 7.0,
             "K16_minus_R": nrm(jnp.asarray(f16 - R)), "d_h2_h4": d42, "d_h4_h8": d84, "d_h8_h16": d168}
        if d84 > 0 and d168 > 0 and d42 > 0:
            p = math.log2(d84 / d168)
            q = 2.0 ** p - 1.0
            e.update({"p_obs_h4_h8_h16": p, "p_obs_h2_h4_h8": math.log2(d42 / d84),
                      "errK16_obs_p": d168 / q if q > 0 else None,
                      "errR_obs_p": d84 / q * abs(1.0 - q / 7.0) if q > 0 else None})
        est[str(j)] = e
    del mk
    gc.collect()
    spec = {}
    for nm, j in (("t0", 0), ("t_end", nh)):
        u = B.ld(B.rname(tag, "R"), j) if j else u0
        r = WK._arnoldi_ritz(lambda v: cx.ops._jG(u, v), u, 40, 7001)
        spec[nm] = {k: r[k] for k in ("extreme", "extreme_abs", "extreme_rel_residual", "steps")}
    lam = max(spec[n]["extreme_abs"] for n in spec)
    return {"status": "ok", "reference": "compensated SSP-RK3 h/16, h/8, h/4, h/2 in this discretisation; Richardson "
            "p=3 of h/8 vs h/4; Kahan h/16", "h_rk3": h, "keep": sorted(keep), "est": est, "limiter_counts": cnt,
            "L_spectrum_arnoldi40": spec, "max_abs_lambda_L": lam, "max_x_at_M": {str(m): lam * m * h for m in MS},
            "wall_s": time.perf_counter() - t0, "t_f_ms": cx.t_f, "unit": cx.unit}


def run_rk3(cx, tag):
    h, u0 = cx.S.h_rk3, cx.S.u
    jn = B.JN[tag]
    glob, loc = {}, {}
    for M in MS:
        u, tot = u0, jnp.zeros(2)
        for _ in range(B.T_END // M):
            u, c = cx.rk3c(u, M * h)
            tot = tot + c
        u = S6.sync(u)
        glob[str(M)] = dict(B.errs_vs_refs(tag, u, B.T_END), steps=B.T_END // M, finite=bool(S6._isfin(u)),
                            counts=[float(x) for x in np.asarray(tot)])
        u1, c = cx.rk3c(B.ld(B.rname(tag, "R"), jn), M * h)
        u1 = S6.sync(u1)
        loc[str(M)] = dict(B.errs_vs_refs(tag, u1, jn + M), finite=bool(S6._isfin(u1)),
                           counts=[float(x) for x in np.asarray(c)])
    out = {"status": "ok", "global": glob, "local": loc, "t_n_over_h": jn, "h_rk3": h, "t_f_ms": cx.t_f,
           "rk3": "counting copy of e6_core.make_rk3 (same SSP-RK3 formula)"}
    for lab, _ in B.REFS:
        out["global_slopes_vs_" + lab] = B.slopes([glob[str(m)]["err_vs_" + lab] for m in MS], MS)
        out["local_slopes_vs_" + lab] = B.slopes([loc[str(m)]["err_vs_" + lab] for m in MS], MS)
    return out


def run_global(cx, tag, M):
    h, u0 = cx.S.h_rk3, cx.S.u
    cls = G.make_variant("EX")
    cfg = B.cfg9()
    hist = cx.start_hist(u0, B.ld(B.rname(tag, "R"), M))
    steps, u = [], None
    nst = B.T_END // M - 1
    t0 = time.perf_counter()
    for _ in range(nst):
        a = cnt_now(cx)
        u1, f1, info, st = G.one_step(cx, cls, hist, M * h, cfg)
        steps.append(dict(G.step_summary(info, st), limiter=cdiff(a, cnt_now(cx))))
        if not bool(S6._isfin(u1)):
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1, "fn": f1}
        u = u1
        gc.collect()
    fin = u is not None and len(steps) == nst
    row = {"status": "ok" if fin else "nonfinite", "slope": "EX", "M": M, "dt": M * h, "T_over_h": B.T_END,
           "steps_after_start": nst, "max_x": B.max_x(tag, M, h), "passes": [s["passes"] for s in steps],
           "passes_mean": float(np.mean([s["passes"] for s in steps])) if steps else None,
           "n_capped": sum(s["capped"] for s in steps), "n_stalled": sum(s["stalled"] for s in steps),
           "n_nonfinite": sum(s["status"] == "nonfinite" for s in steps) + (0 if fin else 1),
           "max_G_final_over_G0": max((s["G_final_over_G0"] or 0) for s in steps) if steps else None,
           "limiter_interp_faces_per_step": [s["limiter"]["interp_faces"] for s in steps],
           "limiter_flux_sum_per_step": [s["limiter"]["flux_sum"] for s in steps],
           "steps": steps, "wall_s": time.perf_counter() - t0, "t_f_ms": cx.t_f}
    if fin:
        row.update(B.errs_vs_refs(tag, u, B.T_END))
    return row


def run_local(cx, tag):
    h = cx.S.h_rk3
    jn = B.JN[tag]
    cls = G.make_variant("EX")
    cfg = B.cfg9()
    per = {}
    for M in MS:
        hist = cx.start_hist(B.ld(B.rname(tag, "R"), jn - M), B.ld(B.rname(tag, "R"), jn))
        a = cnt_now(cx)
        u1, _, info, st = G.one_step(cx, cls, hist, M * h, cfg)
        per[str(M)] = dict(G.step_summary(info, st), **B.errs_vs_refs(tag, u1, jn + M), max_x=B.max_x(tag, M, h),
                           limiter=cdiff(a, cnt_now(cx)))
        gc.collect()
    out = {"status": "ok", "slope": "EX", "t_n_over_h": jn, "per_M": per, "t_f_ms": cx.t_f}
    for lab, _ in B.REFS:
        out["slopes_vs_" + lab] = B.slopes([per[str(m)]["err_vs_" + lab] for m in MS], MS)
    return out


# ------------------------------------------------------------------------------------------------ groups
def run_group(g):
    ents = dict(plan())[g]
    if all(B.done(e) for e in ents):
        return
    guard = float(os.environ.get("E11S_GUARD_S", "19800"))
    tj = float(os.environ.get("E11S_JOB_T0", time.time()))
    _imports()
    E.assert_l40s()
    try:
        cx = ctx_arm(g)
    except Exception as ex:
        import traceback
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not B.done(e):
                B.write(e, {"status": "error:context:%s" % type(ex).__name__, "error": E.short_error(ex),
                            "traceback": tb[-3000:]})
        return
    for e in ents:
        if B.done(e):
            continue
        if time.time() - tj > guard:
            B.log("guard reached before %s: leaving it to the successor job" % e)
            return
        B.log("start %s" % e)
        p = e.split("|")
        tag = p[0]
        if p[1] == "setup":
            row = B.guarded(run_setup, cx, tag)
        elif p[1] == "ref":
            row = B.guarded(build_ref, cx, tag)
        elif not B.ref_ok(tag):
            row = {"status": "not_run:reference_missing"}
        elif p[1] == "rk3":
            row = B.guarded(run_rk3, cx, tag)
        elif p[1] == "local":
            row = B.guarded(run_local, cx, tag)
        else:
            row = B.guarded(run_global, cx, tag, int(p[2][1:]))
        row.setdefault("unit", cx.unit)
        row.setdefault("reconstruction", cx.recon_info)
        B.write(e, row)
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
        return
    if a.groups:
        print(" ".join(g for g, _ in plan()))
        return
    run_group(a.group)


if __name__ == "__main__":
    main()
