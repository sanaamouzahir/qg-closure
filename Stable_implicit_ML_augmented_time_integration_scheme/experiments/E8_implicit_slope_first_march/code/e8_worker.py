"""E8 worker: one plan group (one entry) in a fresh process.  Imports jax -> Slurm GPU jobs only, never the login node.
    python e8_worker.py --group '<entry id>'
Utilities (record, progress, write_step, Ctx timing, RK3 marches) are copies of the E7 worker (e7_worker.py, sha in
PROVENANCE.txt); the entry kinds are new (instructions file Sections 1-4):
  MARCH     march of the new scheme (e8_step.Step8, arms S0/S1/S2) or of today's scheme (e8_scheme.Step6 = control),
            per-step log of instructions 0.6, reference = RK3 at dt/ceil(M) (= h_RK3 for integer M) from the same state
  G_WEIGHTS code weight numerators to 12 digits next to the instructions' Section 0.2; no-W_4 check
  G_ORDER   order on the weak heater with kappa_0/100 (original case's h_RK3), end time t0 + 64 h_RK3, refined-RK3 reference
  G_FD      FD products vs AD (stable WENO tangent) + additivity of A
  G_PRED    predictor out of the answer (1e-9 solve; exact-L / explicit AB2 / u_n predictors)
  G_ARN     40-vector Arnoldi on h_RK3 (J - L) (FD, and AD for Taylor-Green 64^3) with Ritz residuals
  SYNTH     builds the linear-wave and conduction states (results/states), their RK3 step and the wave's z at 1x
  SPLIT     split baseline: RK3 on f - f_G at acoustic CFL 0.9 + Strang SDIRK2 conduction on the energy row
Every entry is written the moment it is measured (atomic); recorded entries are skipped on resume.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import time
import traceback
from datetime import datetime, timezone

import numpy as np

import e8_paths as P
import e8_weights as W8
import e6_core as C            # jax, x64, read-only KB/E2/E4/E3 imports + signature pins (L012)
import e6_state as ST
import e8_scheme as S6
import e8_step as S8
import jax
import jax.numpy as jnp

E = C.E
EPS = float(np.finfo(np.float64).eps)
NTIMED = 10
STATUSES = ("ok", "pass", "fail", "not_converged", "nonfinite", "OOM", "wall_limit", "solve_failed", "cap_hit",
            "partial", "recorded")
COST_L, COST_LK = 0.055, 0.012          # instructions Section 4: t_f units of one L and one L_kappa application


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _py(x):
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _py(x.tolist())
    if isinstance(x, complex):
        return [x.real, x.imag]
    if isinstance(x, jax.Array):
        return _py(np.asarray(x).tolist())
    return x


REUSED = [(P.KB_CODE, f) for f in ("m_tarm.py", "kb_common.py", "kb_paths.py")] + \
         [(P.E2_CODE, f) for f in ("e2_common.py", "e2_krylov.py", "e2_wrapper.py", "e2_paths.py", "e2_weno_tangent.py")] + \
         [(P.E1_CODE, "e1_wrapper.py"), (P.E1_CODE, "e1_ad.py"), (P.E4_CODE, "e4_krylov.py"), (P.E3_CODE, "e3_common.py")] + \
         [(os.path.join(P.EXPERIMENTS, "E10_step_reuse", "code"), f) for f in ("e10_lev6.py", "e10_gpu.py")]


def reused_shas():
    out = {}
    for d, f in REUSED:
        try:
            out[os.path.relpath(os.path.join(d, f), P.EXPERIMENTS)] = hashlib.sha256(
                open(os.path.join(d, f), "rb").read()).hexdigest()
        except Exception as ex:
            out[f] = "unreadable: %s" % ex
    for f in sorted(os.listdir(P.HERE)):
        if f.endswith(".py") or f.endswith(".json"):
            out["E8/code/" + f] = hashlib.sha256(open(os.path.join(P.HERE, f), "rb").read()).hexdigest()
    return out


def progress(msg):
    os.makedirs(P.LOGS_DIR, exist_ok=True)
    with open(P.PROGRESS_LOG, "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))


def is_recorded(eid):
    return os.path.exists(P.entry_path(eid))


def _atomic_json(path, obj, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(_py(obj), fh, indent=indent, default=str)
    os.replace(tmp, path)


def record(entry, row, extra, ctx, hist=None):
    eid = entry["entry_id"]
    p = P.entry_path(eid)
    if os.path.exists(p):
        raise FileExistsError("entry already recorded: %s" % eid)
    st = str(row.get("status"))
    if not (st in STATUSES or st.startswith("error:") or st.startswith("not_run")):
        extra = dict(extra, unlisted_status=st)
        row = dict(row, status="error:unlisted_status:%s" % st)
    rec = {"entry": entry, "row": row, "extra": extra, "job_id": os.environ.get("SLURM_JOB_ID"),
           "finished_utc": _now(), "env": (ctx or {}).get("env_short"), "reused_sha256": (ctx or {}).get("reused"),
           "complete": True}
    if hist is not None:
        _atomic_json(P.hist_path(eid), hist, indent=None)
        rec["histories_path"] = P.hist_path(eid)
    _atomic_json(p, rec)
    progress("%s %s" % (eid, row.get("status")))
    print("   recorded %s status=%s" % (eid, row.get("status")), flush=True)


def write_step(e, k, rec):
    p = os.path.join(P.steps_dir(e["entry_id"]), "step_%03d.json" % k)
    _atomic_json(p, {"entry_id": e["entry_id"], "step": k, "job_id": os.environ.get("SLURM_JOB_ID"),
                     "written_utc": _now(), "rec": rec})
    progress("%s step %d %s err=%s" % (e["entry_id"], k, rec.get("status"), rec.get("step_err")))


def fd_prod(fun, u, base, v, unl2):
    nv = S6.f_(S6._n2(v))
    if nv == 0.0:
        return jnp.zeros_like(v)
    ep = S8.EPS_C * (1.0 + unl2) / nv
    return (fun(u + ep * v) - base) / ep


def rel_l2(a, b):
    return S6.f_(S6._n2(a - b)) / max(S6.f_(S6._n2(b)), 1e-300)


# ---------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, state, grid, variant=None):
        self.state, self.grid, self.variant = state, grid, variant
        self.ctx = {"reused": reused_shas()}
        kind = E.assert_l40s()
        env = E.env_info()
        self.ctx["env_short"] = {k: env.get(k) for k in ("device_kind", "jax", "jaxlib", "jaxfluids", "jaxfluids_commit",
                                                          "hostname", "slurm_job_id", "x64_enabled")}
        print("== E8 %s_%d %s on %s (job %s)" % (state, grid, variant, kind, os.environ.get("SLURM_JOB_ID")), flush=True)
        allow = (state, grid) == ("TGVr", 128) and P.tgv128_verified() is True        # E5 VSTEP (I13)
        self.S = ST.State(state, grid, allow_unverified=allow)
        self.patch = None
        if variant == "kappa/100":
            tc = self.S.case["material_properties"]["transport"]["thermal_conductivity"]
            assert tc["model"] == "CUSTOM" and str(tc["value"]).startswith("lambda"), tc
            orig = tc["value"]
            tc["value"] = "lambda T: 0.01*(%s)(T)" % orig
            self.patch = {"thermal_conductivity_original": orig, "thermal_conductivity_used": tc["value"]}
        elif variant is not None:
            raise ValueError(variant)
        self.ops = C.Ops(self.S)
        assert self.ops.sc is not None, ("scalar heat term required (M_heat, L_kappa)", self.ops.scalar_error)
        C.install_temperature_jvp(self.ops.sc)
        self.gas = (self.ops.sc.g, self.ops.sc.R)
        self.rk3 = C.make_rk3(self.ops)
        u = self.S.u
        r_tf, fC = E.time_jitted(self.ops.RC.f, (u,), ntimed=NTIMED, keep=True, xla=False)
        assert r_tf["status"] == "ok", r_tf
        if variant is None:
            fref = self.S.check_f_ref(fC)
            assert np.isfinite(fref) and fref <= 1e-12, ("f_C(u) vs stored f_C_lane", fref)
        else:
            fref = "skipped: kappa patched (%s)" % variant
        self.t_f = float(r_tf["mean_ms"])
        v = E.random_unit(u.shape, 5501)
        rL, _ = E.time_callable(lambda: self.ops._jG(u, v), ntimed=NTIMED)
        Lf = S6.Lop(self.ops, u, "frozen")
        rLf, _ = E.time_callable(lambda: Lf(v), ntimed=NTIMED)
        rG, _ = E.time_callable(lambda: self.ops._fG(u), ntimed=NTIMED)
        self.unit = {"t_f_ms": self.t_f, "t_f_std_ms": r_tf["std_ms"], "t_L_exact_ms": rL["mean_ms"],
                     "t_L_frozen_ms": rLf["mean_ms"], "t_fG_ms": rG["mean_ms"], "f_vs_stored_f_C_lane": fref,
                     "jvp_rule": self.ops.jvp_rule, "limiters": self.S.lane_limiters, "heater": self.S.has_heater,
                     "h_rk3": self.S.h_rk3, "t_state": self.S.t, "scalar_kappa": self.ops.sc.kappa_src,
                     "allow_unverified": allow, "variant": variant, "kappa_patch": self.patch,
                     "job": os.environ.get("SLURM_JOB_ID")}
        print("   t_f %.3f ms  t_L %.3f ms  t_Lk %.3f ms  t_fG %.3f ms" % (self.t_f, rL["mean_ms"], rLf["mean_ms"],
                                                                         rG["mean_ms"]), flush=True)
        del fC

    def march_rk3(self, u, nsteps, h):
        for _ in range(int(nsteps)):
            u = self.rk3(u, h)
        return S6.sync(u)

    def jf(self, u, fu):
        return fd_prod(self.ops._f, u, fu, fu, S6.f_(S6._n2(u)))

    def start_hist(self, un1, un):
        if not E.finite(un):
            raise FloatingPointError("history: non-finite start state")
        fn1, fn = S6.sync(self.ops._f(un1)), S6.sync(self.ops._f(un))
        return {"un1": un1, "un": un, "fn1": fn1, "fn": fn, "Jfn": S6.sync(self.jf(un, fn))}


def nsub_of(M):
    return max(1, int(math.ceil(float(M) - 1e-12)))


def step_once(cx, e, hist, dt, phase_diag=True):
    """One step of the configured scheme.  Returns (u_{n+1}, f_{n+1}, info, norm, st)."""
    c = e["cfg"]
    if c["scheme"] == "new":
        st = S8.Step8(cx, hist, dt, c)
        u1, f1, _, info = st.run(phase_diag=phase_diag)
        return u1, f1, info, st.norm, st
    st = S6.Step6(cx, {k: hist[k] for k in ("un", "un1", "fn", "fn1")}, dt, c)
    u1, f1, info, _ = st.run(phase_diag=phase_diag)
    ph = info["phases_s"]
    info["cost_split_s"] = {"predictor": ph.get("a_history", 0.0) + ph.get("b_predictor", 0.0),
                            "residual": sum(ph.get(k, 0.0) for k in ("c_slope", "d_rungs", "e_toprung", "f_F",
                                                                     "f_e_est", "h_G0", "j_update_f", "k_G")),
                            "inner": ph.get("i_solve", 0.0), "setup": ph.get("g_build", 0.0)}
    info["phys_uP"] = next(({k: d.get(k) for k in ("min_rho", "argmin_rho", "min_p", "argmin_p", "min_T", "argmin_T")}
                            if d.get("finite") else {"finite": False, "first_nonfinite": d.get("first_nonfinite")})
                           for d in info["phase_diag"] if d.get("phase") == "u^P") if info.get("phase_diag") else None
    info["fgmres_its_total"] = sum((o["fgmres_its"] or 0) for o in info["outer"])
    info["cg_its_total"] = sum(int(x[0]) for o in info["outer"] for app in (o.get("cg_its") or []) for x in app)
    return u1, f1, info, st.norm, st


def wave_amp(u, kw):
    """|Fourier coefficient| of the density perturbation at x-mode kw (x = field axis 0), averaged over y, z."""
    r = np.asarray(u[0])
    prof = r.mean(axis=(1, 2))
    return float(abs(np.fft.rfft(prof - prof.mean())[kw]) * 2.0 / prof.size)


def e4_band(q):
    """Grid-scale energy fraction (instructions of 2026-10-06): E4(q) = sum |q_hat_k|^2 over the Fourier modes whose
    largest INDEX component max(|kx|, |ky|, |kz|) equals N/4 (an index-defined band: the 4-cell modes), divided by
    sum |q_hat_k|^2 over all k != 0.  Population: every cell of the periodic box (no mask)."""
    a = np.asarray(q, dtype=np.float64)
    n = a.shape[0]
    Q = np.abs(np.fft.fftn(a)) ** 2
    k = np.abs(np.fft.fftfreq(n) * n).round().astype(int)
    kmax = np.maximum(np.maximum(k[:, None, None], k[None, :, None]), k[None, None, :])
    tot = Q.sum() - Q[0, 0, 0]
    band = Q[kmax == n // 4].sum()
    return float(band / tot) if tot > 0 else None


def e4_pr(u, g, R):
    rho, _, p, _ = _prims(np.asarray(u), g, R)
    return {"p": e4_band(p), "rho": e4_band(rho)}


def run_march(cx, e):
    M, c, nst = float(e["h_mult"]), e["cfg"], int(e["nsteps"])
    h = cx.S.h_rk3
    dt = M * h
    ns = nsub_of(M)
    hs = dt / ns
    un1 = cx.S.u
    hist0 = cx.start_hist(un1, cx.march_rk3(un1, ns, hs))
    t0w = time.perf_counter()
    step_once(cx, e, hist0, dt, phase_diag=False)                     # untimed warm-up step (compilation), discarded
    warm = time.perf_counter() - t0w
    hist = dict(hist0)
    uref = hist0["un"]
    ur2 = cx.march_rk3(un1, 2 * ns, hs / 2)
    p0 = S6.phys(hist0["un"], *cx.gas)
    kw = int(cx.S.meta.get("wave_kx", 0)) if e.get("wave") else None
    a0 = wave_amp(hist0["un"], kw) if kw else None
    e4_0 = e4_pr(hist0["un"], *cx.gas) if e.get("e4") else None
    steps = []
    status, n_nc, prev_err = "ok", 0, None
    for k in range(1, nst + 1):
        un_new, fn_new, info, nrm, st = step_once(cx, e, hist, dt)
        uref_new = cx.march_rk3(uref, ns, hs)
        ur2 = cx.march_rk3(ur2, 2 * ns, hs / 2)
        fin = bool(S6._isfin(un_new)) and info["status"] != "nonfinite"
        err = nrm(un_new - uref_new) if bool(S6._isfin(un_new)) else None
        err_rn = S6.Norm(uref_new)(un_new - uref_new) if bool(S6._isfin(un_new)) else None
        ratio = (err / prev_err) if (err is not None and prev_err is not None and np.isfinite(err)
                                     and np.isfinite(prev_err) and prev_err > 0) else None
        nL = info.get("n_L") or 0
        nLk = info.get("n_Lk") or 0
        rec = {"step": k, "finite": fin, "status": info["status"], "stop_fired": info["stop_fired"],
               "converged": bool(info["status"] == "ok" and not info.get("capped") and not info.get("stalled")),
               "capped": info.get("capped"), "capped_pass_cap": info.get("capped_pass_cap"),
               "capped_inner_any": info.get("capped_inner_any"), "stalled": info.get("stalled"),
               "passes": info["m_outer"], "inner_its_per_pass": [o.get("fgmres_its") for o in info["outer"]],
               "cg_its_total": info.get("cg_its_total"), "G0_abs": info["G0"], "G_norms": info["G_norms"],
               "G_final_over_G0": (info["G_norms"][-1] / info["G0"]) if (info["G0"] and np.isfinite(info["G0"])) else None,
               "floor": info.get("S0_floor"), "floor_over_G0": info.get("S0_floor_over_G0"),
               "dist_uP": info.get("dist_uP"), "phys_uP": info.get("phys_uP"), "phys_u_next": info.get("phys_u_next"),
               "first_nonfinite": info.get("first_nonfinite_any") or info.get("first_nonfinite"),
               "first_nonfinite_krylov": info.get("first_nonfinite_krylov"),
               "step_err": err, "step_err_refnorm": err_rn, "err_ratio": ratio,
               "rk3_ref_err_est": nrm(uref_new - ur2), "phys_ref": S6.phys(uref_new, *cx.gas),
               "n_f": info["n_f"], "n_L": nL, "n_Lk": nLk, "fgmres_its_total": info.get("fgmres_its_total"),
               "cost_tf_counted": info["n_f"] + COST_L * nL + COST_LK * nLk,
               "t_step_s": info["t_step_s"], "t_step_over_tf": info["t_step_s"] * 1e3 / cx.t_f,
               "cost_split_tf": {kk: v * 1e3 / cx.t_f for kk, v in (info.get("cost_split_s") or {}).items()},
               "chord_products_tf": (info.get("A_s") or 0.0) * 1e3 / cx.t_f,           # A v (2 FD products + L's)
               "precond_cg_tf": (info.get("Minv_s") or 0.0) * 1e3 / cx.t_f,            # M^-1 v (5 CG solves)
               "rk3_cost_tf_same_time": 3.0 * M,
               "pred": info.get("pred"), "passes_detail": [
                   {kk: o.get(kk) for kk in ("k", "fgmres_its", "fgmres_status", "G_norm", "G_over_G0", "ratio",
                                             "delta_norm", "e_est2", "S2_floor", "thr_S0", "thr_S1", "thr_S2",
                                             "S0_floor", "would_stop", "threshold", "e_est", "phys_u_k")}
                   for o in info["outer"]],
               "e_est2_u0": info.get("e_est2_u0"), "e_est2_kind": info.get("e_est2_kind"),
               "e_est_toprung": info.get("e_est"), "mass_drift": None, "energy_drift": None}
        if bool(S6._isfin(un_new)):
            ph = S6.phys(un_new, *cx.gas)
            rec["mass_drift"] = (ph["mass"] - p0["mass"]) / p0["mass"]
            rec["energy_drift"] = (ph["energy"] - p0["energy"]) / p0["energy"]
            if e.get("e4"):
                rec["E4"] = e4_pr(un_new, *cx.gas)
                rec["E4_ref"] = e4_pr(uref_new, *cx.gas)
            if kw:
                rec["wave_amp"] = wave_amp(un_new, kw)
                rec["wave_amp_ref"] = wave_amp(uref_new, kw)
        write_step(e, k, rec)
        steps.append(rec)
        if not fin:
            status = "nonfinite"
            break
        if not rec["converged"]:
            n_nc += 1
        prev_err = err
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": un_new,
                "fn": fn_new}
        uref = uref_new
        gc.collect()
    if status == "ok" and n_nc:
        status = "not_converged"
    row = {"status": status, "state": cx.state, "grid": cx.grid, "h_mult": M, "dt": dt, "h_rk3": h, "nsub_ref": ns,
           "cfg": c, "scheme": c["scheme"], "arm": e.get("arm"), "section": e.get("section"), "label": e.get("label"),
           "n_steps_done": len(steps), "n_steps_planned": nst, "n_capped": sum(1 for s in steps if s["capped"]),
           "n_stalled": sum(1 for s in steps if s["stalled"]), "n_converged": sum(1 for s in steps if s["converged"]),
           "nonfinite_at_step": next((s["step"] for s in steps if not s["finite"]), None), "t_f_job_ms": cx.t_f,
           "warmup_s": warm, "wave_kx": kw, "wave_amp0": a0, "E4_0": e4_0, "steps": steps, "peak_mem_GB": (E.peak_bytes() or 0) / 1e9,
           "ref": e.get("ref")}
    return row, {"unit": cx.unit, "note": "one untimed warm-up step precedes step 1; reference RK3 at dt/ceil(M) from the "
                 "same state (h_RK3 for integer M) and its half-step march for the reference's own error"}


# ---------------------------------------------------------------------------------------------- gate
SEC02 = {   # instructions file Section 0.2 as printed (13 significant digits), for the side-by-side print only
    "E": [1, -1.390269205682, 0.7731393857074, -0.2149743759298, 0.02988722548660, -0.001662051569492],
    "P": [1, -0.3902692056823, -0.1171298199749, 0.02969707360308, 0.01143767479676],
    "Wnp1": [29 / 48, -0.6274543117664, 0.2269162520229, -0.01844955068984, 0.001662051569492],
    "Wn": [5 / 12, -0.2792788357009, 0.02029165429711],
    "Wnm1": [-1 / 48, 0.01646394178505, -0.002536456787138],
    "Wd": [-1 / 8, 0.1154503173769, -0.03292788357009, 0.0016620515695],
}


def run_G_WEIGHTS(e):
    code = {"E": W8.ECO, "P": W8.PCO, "Wnp1": W8.WNP1, "Wn": W8.WN, "Wnm1": W8.WNM1, "Wd": W8.WD}
    rows, worst = {}, 0.0
    for k, pr in SEC02.items():
        cs = code[k]
        rr = []
        for i in range(max(len(cs), len(pr))):
            a = cs[i] if i < len(cs) else 0.0
            b = pr[i] if i < len(pr) else 0.0
            rel = abs(a - b) / max(abs(b), 1e-300) if b != 0 else abs(a)
            if k != "E" or i > 0:
                worst = max(worst, rel)
            rr.append({"power": i, "code_12_digits": "%.12e" % a, "instructions": "%r" % b, "rel_diff": rel})
        rows[k] = rr
    srcs = {}
    for f in ("e8_formulas.py", "e8_step.py"):
        txt = open(os.path.join(P.HERE, f)).read()
        code_lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("#")]
        srcs[f] = {"mentions_W4_in_code": any(("W.W4" in ln or "W4" in ln.split("#")[0]) and "no W_4" not in ln
                                              and "NO top rung" not in ln for ln in code_lines)}
    no_w4 = not hasattr(W8, "W4") and not any(v["mentions_W4_in_code"] for v in srcs.values())
    ok = bool(worst < 1e-11 and no_w4)
    return {"status": "pass" if ok else "fail", "table": rows, "worst_rel_vs_instructions": worst,
            "no_W4_term": no_w4, "source_scan": srcs, "weights_module": W8.summary()}, {
        "note": "instructions values printed to 13 significant digits; agreement expected to ~1e-12 relative"}


def run_G_FD(cx, e):
    u = cx.S.u
    ops = cx.ops
    unl2 = S6.f_(S6._n2(u))
    f0 = S6.sync(ops._f(u))
    out = []
    for i in range(5):
        v = E.random_unit(u.shape, 8101 + i)
        jfd = fd_prod(ops._f, u, f0, v, unl2)
        jad = ops._jC(u, v)
        jjfd = fd_prod(ops._f, u, f0, jfd, unl2)
        jjad = ops._jC(u, jad)
        out.append({"seed": 8101 + i, "J_rel_l2": rel_l2(jfd, jad), "JJ_rel_l2": rel_l2(jjfd, jjad)})
    M = float(e["h_mult"])
    ns = nsub_of(M)
    dt = M * cx.S.h_rk3
    hist = cx.start_hist(u, cx.march_rk3(u, ns, dt / ns))
    st = S8.Step8(cx, hist, dt, P.cfg(P.NEW))
    add = []
    for i in range(5):
        v = E.random_unit(u.shape, 8201 + i)
        w = E.random_unit(u.shape, 8301 + i)
        Av, Aw, Avw = st.A(v), st.A(w), st.A(v + w)
        add.append({"pair": i, "additivity_rel_l2": rel_l2(Avw, Av + Aw)})
    jmax = max(r["J_rel_l2"] for r in out)
    jjmax = max(r["JJ_rel_l2"] for r in out)
    amax = max(r["additivity_rel_l2"] for r in add)
    return {"status": "pass" if (jmax <= 1e-5 and jjmax <= 1e-5 and amax <= 1e-6) else "fail", "max_J_rel": jmax,
            "max_JJ_rel": jjmax, "max_additivity_rel": amax, "per_direction": out, "additivity": add,
            "A_at": "chord matrix of the step at %gx from the start history" % M}, {
        "unit": cx.unit, "AD": "jax.jvp of the full residual with the stable WENO tangent (ops._jC); J(Jv) by AD = "
                               "_jC(u, _jC(u, v)); FD eps = 1e-7 (1 + |u|)/|v| as in the scheme",
        "expected": "J, JJ <= 1e-5, additivity <= 1e-6 (instructions)"}


def run_G_PRED(cx, e):
    M = float(e["h_mult"])
    ns = nsub_of(M)
    dt = M * cx.S.h_rk3
    u = cx.S.u
    hist = cx.start_hist(u, cx.march_rk3(u, ns, dt / ns))
    res = {}
    sols = {}
    for nm, pk in (("a_exactL", "exactL_pc"), ("b_explicit_AB2", "ab2"), ("c_un", "un")):
        st = S8.Step8(cx, hist, dt, P.cfg(P.NEW, arm="T9", pred=pk, outer_cap=50))
        u1, _, _, info = st.run(phase_diag=False)
        sols[nm] = u1
        res[nm] = {"status": info["status"], "passes": info["m_outer"], "G_final_over_G0": info["G_final_over_G0"],
                   "inner_its_per_pass": [o["fgmres_its"] for o in info["outer"]], "capped": info["capped"],
                   "dist_uP": info["dist_uP"]}
        nrm = st.norm
    da_b = nrm(sols["a_exactL"] - sols["b_explicit_AB2"]) / nrm(sols["a_exactL"])
    da_c = nrm(sols["a_exactL"] - sols["c_un"]) / nrm(sols["a_exactL"])
    ok = bool(np.isfinite(da_b) and np.isfinite(da_c) and da_b <= 1e-7 and da_c <= 1e-7
              and all(r["status"] == "ok" for r in res.values()))
    return {"status": "pass" if ok else "fail", "rel_diff_a_b": da_b, "rel_diff_a_c": da_c, "runs": res}, {
        "unit": cx.unit, "solve": "|G| <= 1e-9 |G(u0)|, tau_in 1e-3, outer cap 50 (raised for this test, deviation)",
        "criterion": "differences at the solver tolerance level (~1e-9 relative expected; pass flag at <= 1e-7)"}


def _arnoldi_ritz(A, u, k, seed):
    K2 = C.K2
    H, info = K2.arnoldi(A, E.random_unit(u.shape, seed), k)
    kk = int(info["steps"])
    Hk = np.asarray(H)[:kk, :kk]
    th, Y = np.linalg.eig(Hk)
    beta = abs(np.asarray(H)[kk, kk - 1]) if kk < np.asarray(H).shape[0] else 0.0
    res = beta * np.abs(Y[kk - 1, :]) / np.maximum(np.linalg.norm(Y, axis=0), 1e-300)
    i = int(np.argmax(np.abs(th)))
    return {"steps": kk, "orth_loss": info.get("orth_loss"), "ritz": [[float(z.real), float(z.imag)] for z in th],
            "ritz_residual": [float(r) for r in res], "extreme": [float(th[i].real), float(th[i].imag)],
            "extreme_abs": float(abs(th[i])), "extreme_residual": float(res[i]),
            "extreme_rel_residual": float(res[i] / max(abs(th[i]), 1e-300))}


def run_G_ARN(cx, e):
    """40-vector Arnoldi on h_RK3 (J - L) at the stored state; Ritz residual of each Ritz pair = |h_{k+1,k}| |y_k|."""
    u = cx.S.u
    ops = cx.ops
    h = cx.S.h_rk3
    unl2 = S6.f_(S6._n2(u))
    f0, g0 = S6.sync(ops._f(u)), S6.sync(ops._fG(u))
    out = {"FD": _arnoldi_ritz(lambda v: h * (fd_prod(ops._f, u, f0, v, unl2) - fd_prod(ops._fG, u, g0, v, unl2)),
                               u, 40, 7001)}
    if cx.state == "TGVr":
        out["AD"] = _arnoldi_ritz(lambda v: h * (ops._jC(u, v) - ops._jG(u, v)), u, 40, 7001)
    return {"status": "ok", "h_rk3": h, "routes": out,
            "max_abs_zN_1x": {r: out[r]["extreme_abs"] for r in out}}, {"unit": cx.unit}


def refined(cx, u0, nh, h):
    """RK3 at h/8 over nh h, Richardson p = 3 with the h/4 march (E6 H2 recipe)."""
    fine = cx.march_rk3(u0, 8 * nh, h / 8)
    coarse = cx.march_rk3(u0, 4 * nh, h / 4)
    return fine + (fine - coarse) / 7.0, S6.f_(S6._n2(fine - coarse)) / 7.0


def run_G_ORDER(cx, e):
    """Two solve settings, each its own line: S0 (the march setting, |G| <= max(1e-6 |G0|, 10 floor)) and T9 (|G| <= 1e-9
    |G0|, outer cap 50) -- the 1e-6-relative rule leaves a solve error ~1e-6 |G(u^P)| per step, which can exceed the
    truncation error at dt = h_RK3 (seen on the laptop mock: 2e-9 vs 6e-12), so the scheme's order is read from T9."""
    h = cx.S.h_rk3                       # deviation (a): the ORIGINAL case's RK3 step (kappa_0 not rescaled in h)
    Tn = int(e["T_end_hrk3"])
    u0 = cx.S.u
    uref, rest = refined(cx, u0, Tn, h)
    nref = S6.Norm(uref)
    out = {}
    for arm, over in (("T9", {"arm": "T9", "outer_cap": 50}), ("S0", {})):
        per = {}
        for m in e["mults"]:
            dt = m * h
            un, _ = refined(cx, u0, m, h)
            hist = cx.start_hist(u0, un)
            nsteps = Tn // m - 1
            c = P.cfg(P.NEW, **over)
            st_list = []
            u = None
            for k in range(nsteps):
                st = S8.Step8(cx, hist, dt, c)
                u1, f1, _, info = st.run(phase_diag=False)
                st_list.append({"status": info["status"], "passes": info["m_outer"], "capped": info["capped"],
                                "stalled": info["stalled"]})
                if not bool(S6._isfin(u1)):
                    break
                hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u1,
                        "fn": f1}
                u = u1
                gc.collect()
            fin = u is not None and len(st_list) == nsteps and bool(S6._isfin(u))
            per[str(m)] = {"dt_over_hrk3": m, "steps_after_start": nsteps, "finite": fin,
                           "err_end": nref(u - uref) if fin else None,
                           "n_capped": sum(1 for s in st_list if s["capped"]),
                           "n_stalled": sum(1 for s in st_list if s["stalled"]),
                           "n_not_ok": sum(1 for s in st_list if s["status"] != "ok"),
                           "passes_mean": float(np.mean([s["passes"] for s in st_list])) if st_list else None}
        ms = [str(m) for m in e["mults"]]
        slopes = []
        for a, b in zip(ms[:-1], ms[1:]):
            ea, eb = per[a]["err_end"], per[b]["err_end"]
            ok_ab = ea is not None and eb is not None and np.isfinite(ea) and np.isfinite(eb) and ea > 0 and eb > 0
            slopes.append(float(math.log(eb / ea) / math.log(float(b) / float(a))) if ok_ab else None)
        out[arm] = {"slopes": slopes, "per_dt": per}
    ok = all(s is not None and s >= 3.8 for s in out["T9"]["slopes"])
    return {"status": "pass" if ok else "fail", "pass_read_from": "T9 (scheme order; S0 reported alongside)",
            "slopes_T9": out["T9"]["slopes"], "slopes_S0": out["S0"]["slopes"], "arms": out, "T_end_over_hrk3": Tn,
            "ref_richardson_abs_l2": rest, "kappa_patch": cx.patch}, {
        "unit": cx.unit, "reference": "RK3 at h/8 with Richardson p = 3 against h/4 (tight reference, E6 H2 recipe)",
        "start": "u_{n-1} = stored state, u_n = refined RK3 at t0 + dt; end time t0 + 64 h_RK3 for every dt "
                 "(63/31/15/7 steps after the start step)", "expected": "slopes >= 3.8"}


# ---------------------------------------------------------------------------------------------- synthetic states
def _write_state(name, grid, u, case, num, meta):
    d = ST.state_dir(name, grid)
    for sub in ("output", "setup"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    for fn, obj in (("setup/case.json", case), ("setup/numerical_setup.json", num)):
        _atomic_json(os.path.join(d, fn), obj)
    p = os.path.join(d, "output", "state.npy")
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(u, dtype=np.float64))
    os.replace(tmp, p)
    meta = dict(meta, u_sha256=E.sha256_file(p), verified=True)
    _atomic_json(os.path.join(d, "output", "state.json"), meta)
    return d


def _prims(u, g, R):
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
    return rho, vel, p, p / (rho * R)


def _centers(case, ax, n):
    lo, hi = (float(x) for x in case["domain"][ax]["range"])
    dx = (hi - lo) / n
    return lo + (np.arange(n) + 0.5) * dx, dx, hi - lo


def build_one(name, base, grid):
    B = ST.State(base, grid)
    case, num = copy.deepcopy(B.case), copy.deepcopy(B.num)
    eos = case["material_properties"]["equation_of_state"]
    g, R = float(eos["specific_heat_ratio"]), float(eos["specific_gas_constant"])
    ub = np.asarray(B.u)
    rho_b, _, p_b, T_b = (np.asarray(x) for x in _prims(ub, g, R))
    xs, dxs, Ls = zip(*[_centers(case, ax, grid) for ax in ("x", "y", "z")])
    X = xs[0][:, None, None] * np.ones((1, grid, grid))
    changes = {}
    if name == "WAVE":
        tc = case["material_properties"]["transport"]["thermal_conductivity"]
        changes["thermal_conductivity_original"] = copy.deepcopy(tc)
        case["material_properties"]["transport"]["thermal_conductivity"] = {"model": "CUSTOM", "value": "lambda T: 0.0*T"}
        rho0, p0 = float(rho_b.mean()), float(p_b.mean())
        c0 = math.sqrt(g * p0 / rho0)
        kw = grid // 16                                   # 16 cells per wavelength
        k = 2.0 * math.pi * kw / Ls[0]
        A = 1e-4
        s = np.sin(k * X)
        rho = rho0 * (1.0 + A * s)
        vx = c0 * A * s
        p = p0 * (1.0 + g * A * s)
        u = np.stack([rho, rho * vx, 0 * rho, 0 * rho, p / (g - 1.0) + 0.5 * rho * vx ** 2])
        ubg = np.stack([rho0 + 0 * rho, 0 * rho, 0 * rho, 0 * rho, p0 / (g - 1.0) + 0 * rho])
        desc = {"rho0": rho0, "p0": p0, "c0": c0, "amplitude": A, "wave_kx": kw, "k": k,
                "cells_per_wavelength": grid // kw, "background_from": "%s_%d means" % (base, grid)}
    else:
        Tbg, pbg = float(np.median(T_b)), float(np.median(p_b))
        sig = 6.0 * dxs[0]
        cx_ = [float(xx[0] - 0.5 * d + 0.5 * L) for xx, d, L in zip(xs, dxs, Ls)]     # domain centre
        r2 = ((xs[0] - cx_[0]) ** 2)[:, None, None] + ((xs[1] - cx_[1]) ** 2)[None, :, None] +             ((xs[2] - cx_[2]) ** 2)[None, None, :]
        T = Tbg * (1.0 + 3.0 * np.exp(-r2 / (2.0 * sig ** 2)))
        rho = pbg / (R * T)
        u = np.stack([rho, 0 * rho, 0 * rho, 0 * rho, pbg / (g - 1.0) + 0 * rho])
        ubg = None
        af = num.get("active_forcings")
        if isinstance(af, dict):
            changes["active_forcings_original"] = copy.deepcopy(af)
            for kk, vv in af.items():
                if vv is True:
                    af[kk] = False
        desc = {"T_background": Tbg, "p_uniform": pbg, "peak_over_background": 4.0, "sigma_cells": 6.0,
                "center": cx_, "background_from": "%s_%d medians" % (base, grid)}
    meta0 = {"t": 0.0, "h_RK3": 1.0, "lane_limiters": B.meta.get("lane_limiters"), "synthetic": name, "base_state":
             "%s_%d" % (base, grid), "desc": desc, "changes": changes}
    if name == "WAVE":
        meta0["wave_kx"] = desc["wave_kx"]
    rho_, vel_, p_, T_ = _prims(u, g, R)
    cmax = float(np.max(np.sqrt(g * p_ / rho_) + np.max(np.abs(vel_), axis=0)))
    h_ac = 0.9 * min(dxs) / cmax
    meta0["h_RK3"] = h_ac
    _write_state(name, grid, u, case, num, meta0)
    S = ST.State(name, grid)
    ops = C.Ops(S)
    assert ops.sc is not None, ops.scalar_error
    uj = S.u
    srcs = {"acoustic_CFL0.9": h_ac, "cmax": cmax}
    h = h_ac
    if name == "COND":
        pw = C.K2.power_iteration(lambda v: ops._jG(uj, v), E.random_unit(uj.shape, 5903), rtol=1e-3, maxit=300)
        lam = pw.get("lambda")
        lam_re = lam.get("re") if isinstance(lam, dict) else pw.get("rq")
        h_cond = 0.9 * 2.51 / abs(float(lam_re))
        srcs.update({"lambda_max_JG": lam_re, "conduction_RK3_0.9x2.51/|lambda|": h_cond,
                     "power_status": pw.get("status")})
        h = min(h_cond, h_ac)
        srcs["limiting"] = "conduction" if h_cond <= h_ac else "acoustic (conduction step larger: deviation)"
    meta = dict(meta0, h_RK3=h, h_RK3_sources=srcs)
    _write_state(name, grid, u, case, num, meta)
    S = ST.State(name, grid)
    ops = C.Ops(S)
    uj = S.u
    fC = S6.sync(ops._f(uj))
    d = ST.state_dir(name, grid)
    p = os.path.join(d, "output", "f_C_lane.npy")
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(fC))
    os.replace(tmp, p)
    if name == "WAVE":                                    # z of the wave at 1x: Arnoldi from the wave perturbation
        unl2 = S6.f_(S6._n2(uj))
        f0, g0 = fC, S6.sync(ops._fG(uj))
        A = lambda v: h * (fd_prod(ops._f, uj, f0, v, unl2) - fd_prod(ops._fG, uj, g0, v, unl2))
        H, info = C.K2.arnoldi(A, jnp.asarray(u - ubg), 2)
        th = np.linalg.eigvals(np.asarray(H)[:2, :2])
        i = int(np.argmax(np.abs(th.imag)))
        meta["wave_z1x"] = [float(th[i].real), float(th[i].imag)]
        meta["wave_z1x_all"] = [[float(z.real), float(z.imag)] for z in th]
        meta["wave_arnoldi_residual"] = float(abs(np.asarray(H)[2, 1]))
        _atomic_json(os.path.join(d, "output", "state.json"), dict(meta, u_sha256=E.sha256_file(
            os.path.join(d, "output", "state.npy")), verified=True))
    return {"state": name, "grid": grid, "dir": d, "h_RK3": h, "h_sources": srcs, "desc": desc, "changes": changes,
            "wave_z1x": meta.get("wave_z1x"), "wave_z1x_all": meta.get("wave_z1x_all")}


def run_SYNTH(e):
    E.assert_l40s()
    out = {}
    for name, base in (("WAVE", "TGVr"), ("COND", "Q1a")):
        try:
            out[name] = build_one(name, base, 64)
        except Exception as ex:
            out[name] = {"status": E.classify(ex), "error": E.short_error(ex), "traceback": traceback.format_exc()[-2000:]}
        gc.collect()
    ok = all("h_RK3" in v for v in out.values())
    return {"status": "ok" if ok else "fail", "states": out}, {"note": "states written to results/states"}


# ---------------------------------------------------------------------------------------------- split baseline
def run_SPLIT(cx, e):
    """Instructions Section 4: RK3 on the flow part f - f_G (heater source included) at the acoustic step
    dt = CFL min dx / max(|u_i| + c) (CFL 0.9, recomputed every step), Strang-split with conduction treated implicitly
    on the energy row: two-stage L-stable SDIRK (gamma = 1 - 1/sqrt 2) on d(eps)/dt = L_EE eps, eps = E - kinetic
    (rho, m frozen in the substep), L_EE = frozen-kappa operator at the substep start, each stage solved by the
    energy-row Jacobi-CG to tau_CG = 1e-6.  End time = that of the 50-step 20x march; reference = the same RK3 march."""
    ops, S = cx.ops, cx.S
    g, R = cx.gas
    h = S.h_rk3
    M, nm = float(e["h_mult"]), int(e["n_march_steps"])
    nref = int(round((nm + 1) * M))
    T_end = nref * h
    uref = cx.march_rk3(S.u, nref, h)
    fC, fG = ops.RC.f, ops.RG.f
    rk3f = jax.jit(lambda u, dt: (lambda f: (lambda u1: (lambda u2: u / 3.0 + (2.0 / 3.0) * (u2 + dt * f(u2)))(
        0.75 * u + 0.25 * (u1 + dt * f(u1))))(u + dt * f(u)))(lambda x: fC(x) - fG(x)))
    gs = 1.0 - 1.0 / math.sqrt(2.0)
    sc = ops.sc
    dxm = min(sc.dx)
    tau = float(e["tau_cg"])
    cg_its = []

    def cond(u, hc):
        erp = C.EnergyRow(ops, u, "picard")
        if "kern_picard" not in S6._KERN:
            S6._KERN["kern_picard"] = C.Kernels(erp)
        kp = S6._KERN["kern_picard"]
        cc = jnp.asarray([1.0, -gs])
        dS = jnp.asarray(C.jacobi_diag(erp, np.asarray([1.0, -gs]), hc))
        ke = 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0]
        en = u[4] - ke
        y1, i1, _ = kp.cg(erp.params, cc, hc, en, jnp.zeros_like(en), jnp.asarray(tau), jnp.asarray(C.INNER_MAXIT),
                          dS, jnp.asarray(True))
        e1 = erp.D * y1
        y2, i2, _ = kp.cg(erp.params, cc, hc, en + ((1.0 - gs) / gs) * (e1 - en), jnp.zeros_like(en), jnp.asarray(tau),
                          jnp.asarray(C.INNER_MAXIT), dS, jnp.asarray(True))
        cg_its.extend([int(i1), int(i2)])
        return u.at[4].set(erp.D * y2 + ke)

    def dt_ac(u):
        rho, vel, p, _ = _prims(u, g, R)
        cmax = float(jnp.max(jnp.sqrt(g * p / rho) + jnp.max(jnp.abs(vel), axis=0)))
        return float(e["cfl"]) * dxm / cmax
    u = S.u
    cond(u, 0.1 * h)                                                        # warm-up (compile), discarded
    rk3f(u, 0.1 * h)
    cg_its.clear()
    t, n, dts = 0.0, 0, []
    t0 = time.perf_counter()
    fin = True
    while t < T_end * (1 - 1e-14):
        dt = min(dt_ac(u), T_end - t)
        u = cond(u, 0.5 * dt)
        u = rk3f(u, dt)
        u = S6.sync(cond(u, 0.5 * dt))
        t += dt
        n += 1
        dts.append(dt)
        if not bool(S6._isfin(u)):
            fin = False
            break
    wall = time.perf_counter() - t0
    nrm = S6.Norm(uref)
    err = nrm(u - uref) if fin else None
    nLk = sum(i + 1 for i in cg_its)
    tfG = cx.unit["t_fG_ms"] / cx.t_f
    per_step = (3.0 * (1.0 + tfG) + COST_LK * nLk / max(n, 1))
    return {"status": "ok" if fin else "nonfinite", "n_acoustic_steps": n, "T_end": T_end, "T_end_over_hrk3": nref,
            "dt_mean_over_hrk3": float(np.mean(dts)) / h if dts else None, "dt_min_over_hrk3": min(dts) / h if dts else None,
            "err_end_refnorm": err, "rel_l2_end": rel_l2(u, uref) if fin else None, "cg_its_total": sum(cg_its),
            "cost_per_acoustic_step_tf_counted": per_step, "cost_total_tf_counted": per_step * n,
            "wall_per_step_over_tf": wall * 1e3 / cx.t_f / max(n, 1), "wall_total_over_tf": wall * 1e3 / cx.t_f,
            "rk3_cost_tf_same_time": 3.0 * nref, "t_fG_over_t_f": tfG,
            "phys_end": S6.phys(u, g, R) if fin else None}, {
        "unit": cx.unit, "method": run_SPLIT.__doc__,
        "error_norm": "spec-2.9 norm with the scales of u_ref(T_end) (the march rows carry step_err_refnorm in the "
                      "same convention)"}


# ---------------------------------------------------------------------------------------------- D2 chord refresh
def run_CHORD(cx, e):
    """Part D2 (diagnostic, arms labelled): new scheme, production settings; arms (a) A frozen at u_n (production,
    marches), (b) A refreshed at the iterate at every pass, (c) A refreshed once before pass 3.  Lockstep: at every
    step all arms start from the production arm's history; the one-step error is against RK3 from the same u_n."""
    M, nst = float(e["h_mult"]), int(e["nsteps"])
    h = cx.S.h_rk3
    dt = M * h
    ns = nsub_of(M)
    hs = dt / ns
    un1 = cx.S.u
    hist = cx.start_hist(un1, cx.march_rk3(un1, ns, hs))
    arms = (("a", "none"), ("b", "every"), ("c", "after2"))
    for _, rf in arms:                                                  # warm-up (compilation), discarded
        S8.Step8(cx, hist, dt, P.cfg(P.NEW, chord_refresh=rf)).run(phase_diag=False)
    steps = []
    status = "ok"
    for k in range(1, nst + 1):
        uref1 = cx.march_rk3(hist["un"], ns, hs)
        res, sols = {}, {}
        for nm, rf in arms:
            st = S8.Step8(cx, hist, dt, P.cfg(P.NEW, chord_refresh=rf))
            u1, f1, _, info = st.run()
            nrm = st.norm
            fin_ = bool(S6._isfin(u1))
            sols[nm] = (u1, f1, info, fin_)
            ph = info.get("phys_u_next") or {}
            nL, nLk = info.get("n_L") or 0, info.get("n_Lk") or 0
            res[nm] = {"stop_fired": info["stop_fired"], "status": info["status"], "passes": info["m_outer"],
                       "inner_its_per_pass": [o.get("fgmres_its") for o in info["outer"]],
                       "G_final_over_G0": info.get("G_final_over_G0"),
                       "contraction": [o.get("ratio") for o in info["outer"]],
                       "n_refresh": info.get("n_refresh"), "n_f": info["n_f"], "n_L": nL, "n_Lk": nLk,
                       "cost_tf_counted": info["n_f"] + COST_L * nL + COST_LK * nLk,
                       "t_step_over_tf": info["t_step_s"] * 1e3 / cx.t_f,
                       "min_rho": ph.get("min_rho"), "min_T": ph.get("min_T"), "min_p": ph.get("min_p"),
                       "one_step_err": nrm(u1 - uref1) if fin_ else None, "finite": fin_,
                       "first_nonfinite": info.get("first_nonfinite_any")}
        ua = sols["a"]
        for nm in ("b", "c"):
            ub = sols[nm]
            both = (ua[2]["stop_fired"] == "S0_rel1e-6" and ub[2]["stop_fired"] == "S0_rel1e-6" and ua[3] and ub[3])
            ose = res["a"]["one_step_err"]
            res[nm]["diff_vs_a_over_one_step_err"] = (S6.Norm(hist["un"])(ub[0] - ua[0]) / ose) if (both and ose) else None
        rec = {"step": k, "arms": res}
        write_step(e, k, rec)
        steps.append(rec)
        if not ua[3]:
            status = "nonfinite"
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": ua[0], "fn": ua[1]}
        gc.collect()
    n1e6 = {nm: sum(1 for s_ in steps if s_["arms"][nm]["stop_fired"] == "S0_rel1e-6") for nm, _ in arms}
    return {"status": status, "state": cx.state, "grid": cx.grid, "h_mult": M, "n_steps_done": len(steps),
            "met_1e-6_per_arm": n1e6, "steps": steps, "t_f_job_ms": cx.t_f, "label": e.get("label")}, {
        "unit": cx.unit, "method": run_CHORD.__doc__}


# ---------------------------------------------------------------------------------------------- dispatch
def run_one(cx, e):
    return {"MARCH": run_march, "G_FD": run_G_FD, "G_PRED": run_G_PRED, "G_ARN": run_G_ARN, "G_ORDER": run_G_ORDER,
            "SPLIT": run_SPLIT, "CHORD": run_CHORD}[e["kind"]](cx, e)


def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        out = fn(*a)
        row, extra = out[0], out[1]
    except Exception as ex:
        st = E.classify(ex)
        tb = traceback.format_exc()
        print("== entry raised:\n%s" % tb, flush=True)
        row = {"status": "OOM" if st == "OOM" else ("nonfinite" if isinstance(ex, FloatingPointError)
                                                    else "error:%s" % type(ex).__name__)}
        extra = {"error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row, extra


def run_group(gid, params, ents):
    for e in ents:
        if is_recorded(e["entry_id"]):
            continue
        if e.get("state") is None:
            fn = {"G_WEIGHTS": run_G_WEIGHTS, "SYNTH": run_SYNTH}[e["kind"]]
            row, extra = guarded(fn, e)
            record(e, row, extra, {"reused": reused_shas()})
            continue
        try:
            cx = Ctx(e["state"], e["grid"], e.get("variant"))
        except Exception as ex:
            record(e, {"status": "error:context:%s" % type(ex).__name__},
                   {"error": E.short_error(ex), "traceback": traceback.format_exc()[-3000:]}, {"reused": reused_shas()})
            continue
        row, extra = guarded(run_one, cx, e)
        extra.setdefault("unit", cx.unit)
        record(e, row, extra, cx.ctx)
        del cx
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    a = ap.parse_args()
    groups = {g: (p, ents) for g, p, ents in P.plan()}
    params, ents = groups[a.group]
    t0 = time.perf_counter()
    try:
        run_group(a.group, params, ents)
    except Exception:
        print("== E8 group %s raised:\n%s" % (a.group, traceback.format_exc()), flush=True)
        progress("%s worker raised: %s" % (a.group, traceback.format_exc().strip().splitlines()[-1]))
        raise
    print("== E8 group %s done in %.1f s, peak %.2f GB" % (a.group, time.perf_counter() - t0,
                                                            (E.peak_bytes() or 0) / 1e9), flush=True)


if __name__ == "__main__":
    main()
