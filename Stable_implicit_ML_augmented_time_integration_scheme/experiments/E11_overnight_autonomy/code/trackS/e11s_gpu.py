"""E11 Track S (spec/SPEC.md "Track S: order of accuracy on a SMOOTH real problem").  Imports jax -> Slurm GPU jobs
only, NEVER the login node (--remaining / --groups import no jax).
    python e11s_gpu.py --group <G>  |  --remaining  |  --groups
Groups, in chain order: S1 (Taylor-Green 128^3, kappa0/100), S2 (weak heater 128^3, kappa0/100, linear-weight
reconstruction registered in memory).

Imports READ-ONLY: the E8 production code (Step8, Ctx, helpers; E8's module-level output paths are redirected IN MEMORY
to E11 results/trackS, nothing is written into E8 or E8b), and the E8b order-test module e8b_gpu (the slope-variant
subclass make_variant: FD = production Step8 unchanged, EX = J f(u) by ops._jC, the JVP with the stable WENO tangent;
one_step; step_summary).  The compensated (TwoSum/Kahan) SSP-RK3 march is a copy of e8b_gpu2.kmarch.

Reference (both groups): compensated SSP-RK3 marches from u0 at h/16, h/8, h/4, h/2 (h = the case's h_RK3).
  R    = Richardson p = 3 of h/8 against h/4 = f8 + (f8 - f4)/7                     ("Richardson")
  K16  = the plain h/16 march (Kahan summation)                                       ("Kahan h/16")
Own errors, all in the scheme norm (Norm(R): RMS over the 5 fields of RMS over cells of x / max|R_field|):
  estA = |f8 - f4|/7 (error of f8), estB = |R - R(h/4,h/2)| (bounds R's error), estK16 = |f16 - f8|/7 (error of K16),
  K16_minus_R = |K16 - R|.
Runs (each M in 1, 2, 4, 8; dt = M h; end time t0 + 64 h; start step from the reference at t0 + M h, as in E8/E8b):
  RK3 alone: plain production RK3 (cx.rk3) at dt; one step from R(t0 + JN h) over dt.
  New scheme: E8 production configuration with the stop |G| <= 1e-9 |G0| (arm T9), outer cap 50; slope FD or EX.
  One-step: from (R(t0 + (JN - M) h), R(t0 + JN h)) over dt, error at t0 + (JN + M) h.
S2: JAX-Fluids' stencils/reconstruction/upwind/upwind5.py is EMPTY (0 bytes, no class), so there is nothing to register
from it.  The linear-weight reconstruction is supplied here instead: UPWIND5 = a subclass of JAX-Fluids' own WENO5Base
(its _dr = (1/10, 6/10, 3/10), its polynomials p_k, its stencil slices) returning sum_k d_k p_k (the WENO5-Z weights
replaced by the optimal linear weights = the classical 5th-order upwind-biased reconstruction).  It is inserted IN
MEMORY into jaxfluids.stencils.DICT_SPATIAL_RECONSTRUCTION (the same dict object read_conservatives validates against
and instantiates from), the lane setup's godunov.reconstruction_stencil is set to "UPWIND5" in memory (State subclass),
and the parsed setup and the live convective solver are read back and asserted to be UPWIND5.  No solver file edited.
The stable WENO tangent (e2_weno_tangent, WENO5Z-only) is not installed for S2: with linear weights the stock JVP has no
weight derivatives, so ops._jC is the exact JVP.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E11 = os.path.dirname(os.path.dirname(HERE))
EXPS = os.path.dirname(E11)
E8B_CODE = os.path.join(EXPS, "E8b_order_diagnosis", "code")
E8_CODE = os.path.join(EXPS, "E8_implicit_slope_first_march", "code")
RES = os.path.join(E11, "results", "trackS")
ENT = os.path.join(RES, "entries")
CACHE = os.path.join(RES, "refcache")
LOGS = os.path.join(E11, "logs", "trackS")

MS = (1, 2, 4, 8)
T_END = 64
JN = {"S1": 8, "S2": 64}                 # one-step test state t0 + JN h (E8b: Taylor-Green 8, weak heater 64)
UPW = "UPWIND5"


def keep_set(tag):
    jn = JN[tag]
    return sorted({0, T_END} | set(MS) | {jn + s * m for m in MS for s in (-1, 0, 1)})


def plan():
    return [("S1", ["S1|ref", "S1|rk3", "S1|local|EX", "S1|local|FD"]
             + ["S1|%s|M%d" % (v, m) for v in ("EX", "FD") for m in MS]),
            ("S2", ["S2|setup", "S2|ref", "S2|rk3", "S2|local|EX"] + ["S2|EX|M%d" % m for m in MS])]


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


# ================================================================================================ jax part
def _imports():
    """e8b_gpu._jax_imports (read-only module) sets E8b's globals used by make_variant; then E8's output paths are
    re-pointed (in memory) at E11 results/trackS, so neither E8 nor E8b folders are ever written."""
    global G, np, P, C, S6, S8, WK, E, ST, jax, jnp
    sys.path.insert(0, E8B_CODE)
    import e8b_gpu as G_
    G = G_
    G._jax_imports()
    np, P, C, S6, S8, WK, E, jax, jnp = G.np, G.P, G.C, G.S6, G.S8, G.WK, G.E, G.jax, G.jnp
    for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES, "histories")), ("STEPS_DIR", os.path.join(RES, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES, "attempts")), ("CLAIMS_DIR", os.path.join(RES, "claims")),
                 ("LOGS_DIR", LOGS), ("PROGRESS_LOG", os.path.join(LOGS, "e8_redirect.log")),
                 ("REPORT_DIR", os.path.join(E11, "report")), ("STOP_FILE", os.path.join(RES, "STOP"))):
        setattr(P, k, v)
    import e6_state as ST_
    ST = ST_


def write(eid, row):
    os.makedirs(ENT, exist_ok=True)
    rec = {"entry_id": eid, "row": WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now()}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        row = {"status": "OOM" if E.classify(ex) == "OOM" else "error:%s" % type(ex).__name__,
               "error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def slopes(errs, Ms):
    return [math.log(b / a) / math.log(mb / ma) if (a and b and a > 0 and b > 0) else None
            for a, b, ma, mb in zip(errs[:-1], errs[1:], Ms[:-1], Ms[1:])]


def kmarch(cx, u0, nh, h, k, keep):
    """Copy of e8b_gpu2.kmarch: compensated SSP-RK3 at h/k from u0 over nh h; host copies at j in keep."""
    f = cx.ops.RC.f

    def step(hi, lo, dt):
        k0 = f(hi + lo)
        k1 = f(hi + (lo + dt * k0))
        k2 = f(hi + (lo + 0.25 * dt * (k0 + k1)))
        inc = (dt / 6.0) * (k0 + k1 + 4.0 * k2)
        s = hi + inc
        bb = s - hi
        err = (hi - (s - bb)) + (inc - bb)
        lo = lo + err
        s2 = s + lo
        lo = lo - (s2 - s)
        return s2, lo
    stepj = jax.jit(step)
    hi, lo = u0, jnp.zeros_like(u0)
    out = {0: np.asarray(u0)} if 0 in keep else {}
    for j in range(1, nh + 1):
        for _ in range(k):
            hi, lo = stepj(hi, lo, h / k)
        if j in keep:
            out[j] = np.asarray(S6.sync(hi + lo))
            if not np.isfinite(out[j]).all():
                raise FloatingPointError("Kahan march non-finite at j=%d (h/%d)" % (j, k))
    return out


def save(name, j, arr):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "%s_j%04d.npy" % (name, j))
    np.save(p + ".tmp.npy", arr)
    os.replace(p + ".tmp.npy", p)


def ld(name, j):
    return jnp.asarray(np.load(os.path.join(CACHE, "%s_j%04d.npy" % (name, j))))


def refrow(tag):
    return json.load(open(epath("%s|ref" % tag)))["row"]


def ref_ok(tag):
    return done("%s|ref" % tag) and refrow(tag).get("status") == "ok"


REFS = (("richardson", "R"), ("kahan16", "K16"))       # (label, cache prefix suffix)


def rname(tag, which):
    return "%s_%s" % (tag, which)


# ------------------------------------------------------------------------------------------------ reference
def build_ref(cx, tag):
    h, u0 = cx.S.h_rk3, cx.S.u
    keep = set(keep_set(tag))
    nh = max(keep)
    t0 = time.perf_counter()
    mk = {}
    for k in (16, 8, 4, 2):
        t1 = time.perf_counter()
        mk[k] = kmarch(cx, u0, nh, h, k, keep)
        log("   %s ref march h/%d to %d h done in %.0f s" % (tag, k, nh, time.perf_counter() - t1))
    est = {}
    for j in sorted(keep):
        f16, f8, f4, f2 = mk[16][j], mk[8][j], mk[4][j], mk[2][j]
        R = f8 + (f8 - f4) / 7.0
        R4 = f4 + (f4 - f2) / 7.0
        save(rname(tag, "R"), j, R)
        save(rname(tag, "K16"), j, f16)
        nrm = S6.Norm(jnp.asarray(R))
        est[str(j)] = {"estA": nrm(jnp.asarray((f8 - f4) / 7.0)), "estB": nrm(jnp.asarray(R - R4)),
                       "estK16": nrm(jnp.asarray((f16 - f8) / 7.0)), "K16_minus_R": nrm(jnp.asarray(f16 - R))}
    del mk
    gc.collect()
    spec = {}
    for nm, j in (("t0", 0), ("t_end", nh)):
        u = ld(rname(tag, "R"), j) if j else u0
        r = WK._arnoldi_ritz(lambda v: cx.ops._jG(u, v), u, 40, 7001)
        spec[nm] = {k: r[k] for k in ("extreme", "extreme_abs", "extreme_residual", "extreme_rel_residual", "steps")}
    lam = max(spec[n]["extreme_abs"] for n in spec)
    return {"status": "ok", "reference": "compensated SSP-RK3 at h/16, h/8, h/4, h/2 from u0; Richardson p=3 of h/8 vs "
            "h/4; Kahan h/16", "h_rk3": h, "t_state": cx.S.t, "keep": sorted(keep), "est": est,
            "L_spectrum_arnoldi40": spec, "max_abs_lambda_L": lam,
            "max_x_at_M": {str(m): lam * m * h for m in MS}, "wall_s": time.perf_counter() - t0, "t_f_ms": cx.t_f,
            "unit": cx.unit}


def max_x(tag, M, h):
    return refrow(tag)["max_abs_lambda_L"] * M * h


def errs_vs_refs(tag, u, j):
    out = {}
    for lab, w in REFS:
        R = ld(rname(tag, w), j)
        out["err_vs_" + lab] = S6.Norm(R)(u - R) if bool(S6._isfin(u)) else None
    return out


# ------------------------------------------------------------------------------------------------ RK3 alone
def run_rk3(cx, tag):
    h, u0 = cx.S.h_rk3, cx.S.u
    jn = JN[tag]
    glob, loc = {}, {}
    for M in MS:
        u = cx.march_rk3(u0, T_END // M, M * h)
        glob[str(M)] = dict(errs_vs_refs(tag, u, T_END), steps=T_END // M, finite=bool(S6._isfin(u)))
        u1 = S6.sync(cx.rk3(ld(rname(tag, "R"), jn), M * h))
        loc[str(M)] = dict(errs_vs_refs(tag, u1, jn + M), finite=bool(S6._isfin(u1)))
    out = {"status": "ok", "global": glob, "local": loc, "t_n_over_h": jn, "h_rk3": h, "t_f_ms": cx.t_f,
           "rk3": "production plain SSP-RK3 (e6_core.make_rk3)"}
    for lab, _ in REFS:
        out["global_slopes_vs_" + lab] = slopes([glob[str(m)]["err_vs_" + lab] for m in MS], MS)
        out["local_slopes_vs_" + lab] = slopes([loc[str(m)]["err_vs_" + lab] for m in MS], MS)
    est = refrow(tag)["est"]
    out["ref_est_end"] = est[str(T_END)]
    out["ref_est_local"] = {str(m): est[str(jn + m)] for m in MS}
    return out


# ------------------------------------------------------------------------------------------------ new scheme
def cfg9():
    return P.cfg(P.NEW, arm="T9", outer_cap=50)


def run_global(cx, tag, slope, M):
    h, u0 = cx.S.h_rk3, cx.S.u
    cls = G.make_variant(slope)
    cfg = cfg9()
    hist = cx.start_hist(u0, ld(rname(tag, "R"), M))
    steps, u = [], None
    nst = T_END // M - 1
    t0 = time.perf_counter()
    for _ in range(nst):
        u1, f1, info, st = G.one_step(cx, cls, hist, M * h, cfg)
        steps.append(G.step_summary(info, st))
        if not bool(S6._isfin(u1)):
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1, "fn": f1}
        u = u1
        gc.collect()
    fin = u is not None and len(steps) == nst
    row = {"status": "ok" if fin else "nonfinite", "slope": slope, "M": M, "dt": M * h, "T_over_h": T_END,
           "steps_after_start": nst, "max_x": max_x(tag, M, h), "ref_est_end": refrow(tag)["est"][str(T_END)],
           "passes": [s["passes"] for s in steps],
           "passes_mean": float(np.mean([s["passes"] for s in steps])) if steps else None,
           "n_capped": sum(s["capped"] for s in steps), "n_stalled": sum(s["stalled"] for s in steps),
           "n_not_ok": sum(s["status"] != "ok" for s in steps),
           "n_nonfinite": sum(s["status"] == "nonfinite" for s in steps) + (0 if fin else 1),
           "max_G_final_over_G0": max((s["G_final_over_G0"] or 0) for s in steps) if steps else None,
           "steps": steps, "wall_s": time.perf_counter() - t0, "t_f_ms": cx.t_f}
    if fin:
        row.update(errs_vs_refs(tag, u, T_END))
    return row


def run_local(cx, tag, slope):
    h = cx.S.h_rk3
    jn = JN[tag]
    cls = G.make_variant(slope)
    cfg = cfg9()
    per = {}
    for M in MS:
        hist = cx.start_hist(ld(rname(tag, "R"), jn - M), ld(rname(tag, "R"), jn))
        u1, _, info, st = G.one_step(cx, cls, hist, M * h, cfg)
        per[str(M)] = dict(G.step_summary(info, st), **errs_vs_refs(tag, u1, jn + M), max_x=max_x(tag, M, h),
                           ref_est=refrow(tag)["est"][str(jn + M)])
        gc.collect()
    out = {"status": "ok", "slope": slope, "t_n_over_h": jn, "per_M": per, "t_f_ms": cx.t_f}
    for lab, _ in REFS:
        out["slopes_vs_" + lab] = slopes([per[str(m)]["err_vs_" + lab] for m in MS], MS)
    return out


# ------------------------------------------------------------------------------------------------ S2 reconstruction
def make_upwind5(base):
    """Linear-weight WENO5 = 5th-order upwind-biased reconstruction, built on JAX-Fluids' WENO5Base (or a stand-in with
    the same interface for the laptop test).  Same slices / polynomials / _dr as WENO5-Z; weights = _dr exactly."""
    class UPWIND5(base):
        """sum_k d_k p_k with the optimal (linear) weights d = (1/10, 6/10, 3/10): no smoothness indicators."""

        def __init__(self, nh, inactive_axes, offset=0, **kwargs):
            super(UPWIND5, self).__init__(nh=nh, inactive_axes=inactive_axes, offset=offset)
            self.debug = False

        def reconstruct_xi(self, buffer, axis, j, dx=None, **kwargs):
            s1_ = self.s_[j][axis]
            p_0, p_1, p_2 = self.polynomials(buffer[s1_[0]], buffer[s1_[1]], buffer[s1_[2]], buffer[s1_[3]],
                                             buffer[s1_[4]])
            return self._dr[0] * p_0 + self._dr[1] * p_1 + self._dr[2] * p_2
    UPWIND5.__name__ = UPW
    UPWIND5.__qualname__ = UPW
    return UPWIND5


def register_upwind5():
    import jaxfluids.stencils as JS
    import jaxfluids.input.numerical_setup.read_conservatives as RCV
    from jaxfluids.stencils.reconstruction.shock_capturing.weno5_base import WENO5Base
    assert RCV.DICT_SPATIAL_RECONSTRUCTION is JS.DICT_SPATIAL_RECONSTRUCTION, "read_conservatives holds another dict"
    assert UPW not in JS.DICT_SPATIAL_RECONSTRUCTION or JS.DICT_SPATIAL_RECONSTRUCTION[UPW].__name__ == UPW
    if UPW not in JS.DICT_SPATIAL_RECONSTRUCTION:
        JS.DICT_SPATIAL_RECONSTRUCTION[UPW] = make_upwind5(WENO5Base)
    import inspect
    up_file = os.path.join(os.path.dirname(inspect.getfile(JS)), "reconstruction", "upwind", "upwind5.py")
    return {"registry": "jaxfluids.stencils.DICT_SPATIAL_RECONSTRUCTION (same object as read_conservatives')",
            "key": UPW, "class": JS.DICT_SPATIAL_RECONSTRUCTION[UPW].__name__, "base": "WENO5Base (JAX-Fluids)",
            "jaxfluids_upwind5_py_bytes": os.path.getsize(up_file) if os.path.exists(up_file) else None,
            "keys_now": sorted(JS.DICT_SPATIAL_RECONSTRUCTION.keys())}


def ctx_upwind5():
    reg = register_upwind5()
    orig = ST.State

    class LinState(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.num = copy.deepcopy(self.num)
            gd = self.num["conservatives"]["convective_fluxes"]["godunov"]
            self.recon_original = gd["reconstruction_stencil"]
            gd["reconstruction_stencil"] = UPW

        def residual(self, term_set, stable_tangent):
            return super().residual(term_set, False)            # stable tangent is WENO5Z-only; linear: stock = exact
    ST.State = LinState
    try:
        cx = WK.Ctx("Q1a", 128, "kappa/100")
    finally:
        ST.State = orig
    RC = cx.ops.RC
    parsed = RC.im.numerical_setup.conservatives.convective_fluxes.godunov.reconstruction_stencil
    live = RC.ss.convective_flux_solver.reconstruction_stencil
    try:
        parsed_G = cx.ops.RG.im.numerical_setup.conservatives.convective_fluxes.godunov.reconstruction_stencil
    except Exception as ex:                                     # informational only
        parsed_G = "readback failed: %s" % ex
    info = {"registration": reg, "setup_original": cx.S.recon_original, "setup_used": UPW,
            "parsed_setup_reconstruction_stencil": getattr(parsed, "__name__", str(parsed)),
            "live_convective_solver_stencil": type(live).__name__,
            "parsed_setup_heat_residual": getattr(parsed_G, "__name__", str(parsed_G)),
            "reconstruction_variable": str(getattr(RC.im.numerical_setup.conservatives.convective_fluxes.godunov,
                                                   "reconstruction_variable", None)),
            "jvp_rule": cx.ops.jvp_rule}
    assert info["parsed_setup_reconstruction_stencil"] == UPW and info["live_convective_solver_stencil"] == UPW, info
    cx.recon_info = info
    return cx


def run_S2_setup(cx):
    """Read-back of the registration + a numerical check that f changed (vs the WENO-Z lane f, same kappa patch)."""
    info = dict(cx.recon_info)
    Sw = ST.State("Q1a", 128)
    tc = Sw.case["material_properties"]["transport"]["thermal_conductivity"]
    tc["value"] = "lambda T: 0.01*(%s)(T)" % tc["value"]
    Rw = Sw.residual("C", True)
    u = cx.S.u
    fl = S6.sync(cx.ops._f(u))
    fw = S6.sync(jax.jit(Rw.f)(u))
    info["weno_z_stencil_in_comparison"] = type(Rw.ss.convective_flux_solver.reconstruction_stencil).__name__
    info["rel_l2_f_linear_vs_wenoz"] = WK.rel_l2(fl, fw)
    info["norm_scheme_f_linear_minus_wenoz_over_f"] = S6.Norm(fw)(fl - fw) / max(S6.Norm(fw)(fw), 1e-300)
    e = 1e-5 * (1.0 + G.f_(G._n2(u))) / G.f_(G._n2(fl))
    rk = WK.rel_l2(cx.ops._jC(u, fl), (cx.ops._f(u + e * fl) - cx.ops._f(u - e * fl)) / (2.0 * e))
    info["jvp_vs_central_fd_rel_l2"] = rk                    # sanity of the stock JVP (no stable tangent) on UPWIND5
    info["central_fd_e"] = e
    info["status"] = "ok"
    info["t_f_ms"] = cx.t_f
    info["unit"] = cx.unit
    del Rw, Sw
    gc.collect()
    return info


# ------------------------------------------------------------------------------------------------ groups
def run_group(g):
    ents = dict(plan())[g]
    if all(done(e) for e in ents):
        return
    guard = float(os.environ.get("E11S_GUARD_S", "19800"))
    tj = float(os.environ.get("E11S_JOB_T0", time.time()))
    _imports()
    E.assert_l40s()
    try:
        if g == "S1":
            cx = WK.Ctx("TGVr", 128, "kappa/100")
        elif g == "S2":
            cx = ctx_upwind5()
        else:
            raise ValueError(g)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not done(e):
                write(e, {"status": "error:context:%s" % type(ex).__name__, "error": E.short_error(ex),
                          "traceback": tb[-3000:]})
        return
    for e in ents:
        if done(e):
            continue
        if time.time() - tj > guard:
            log("guard reached before %s: leaving it to the successor job" % e)
            return
        log("start %s" % e)
        p = e.split("|")
        tag = p[0]
        if p[1] == "setup":
            row = guarded(run_S2_setup, cx)
        elif p[1] == "ref":
            row = guarded(build_ref, cx, tag)
        elif not ref_ok(tag):
            row = {"status": "not_run:reference_missing"}
        elif p[1] == "rk3":
            row = guarded(run_rk3, cx, tag)
        elif p[1] == "local":
            row = guarded(run_local, cx, tag, p[2])
        else:
            row = guarded(run_global, cx, tag, p[1], int(p[2][1:]))
        row.setdefault("unit", cx.unit)
        if g == "S2":
            row.setdefault("reconstruction", cx.recon_info)
        write(e, row)
        gc.collect()


def provenance():
    out = {}
    for d in (HERE, E8B_CODE, E8_CODE):
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".json", ".slurm", ".sh")):
                out[os.path.relpath(os.path.join(d, f), EXPS)] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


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
