"""E27 lane C1 (weekend program 2026-10-10): CHEAP STARTER arms on the heat-dominated gate cells.

ONE change vs the gate cell of the same M in results/GATE_T (pe_run weights + 6c in temperature form, guard + band, E26
cell code): the multistep history (u_{n-1}, N_{n-1}) at t0 is built from u0 alone instead of from M RK3 steps at h_RK3
(3M f calls).  The scheme then starts AT t0: the first scheme step goes t0 -> t0 + dt, so the window end is the gate
cell's and the march has ONE MORE scheme step (it replaces the RK3 interval).  Step, weights, preconditioner, stop rule,
guard, band, predictor: unchanged (the same E15/E16/E26 functions are called with the same arguments).

Step: E u_{n+1} - dt EW_{n+1} N_{n+1} - dt^2 EW_d Ndot_{n+1} = P u_n + dt EW_n N_n + dt EW_{n-1} N_{n-1},
N = f - L u, Ndot = J f - L f (L = exact heat Jacobian at u_n).  The step reads N_{n-1} = fn1 - L un1 from the history.
  ts1  un1 = u0 - dt f0,  fn1 = f0 - dt Jf0          =>  N_{-1} = N0 - dt Ndot0 exactly for ANY L (stiff terms cancel).
       Cost 2 f (f0 and the FD quotient Jf0).  Defect dt^2 Nddot/2 in N_{-1}: local O(dt^3) in one step.
  ts2  ts1, take the first step (u1*, f1* = f(u1*), Jf1* = the step's FD quotient), DISCARD it, redo the first step with
       un1 = u0 - dt f0 + (dt/2)(f1* - f0),  fn1 = f0 - dt Jf0 + (dt/2)(Jf1* - Jf0)
       => N_{-1} = N0 - dt Ndot0 + (dt/2)(Ndot1* - Ndot0) (Nddot0 by a forward difference): defect O(dt^3) in N_{-1},
       local O(dt^4) once (compatible with global order 4).  Cost 2 f + one step (counted in the start).
  ts0  un1 = u0, fn1 = f0  =>  N_{-1} = N0 (no slope term; for start layers, added after ts1 failed the hot bump at t0 = 0).
  tsl  ts1 with the slope term limited: N_{-1} = N0 - th dt Ndot0, th = min(1, 0.5 |f0| / |dt Jf0|) (scheme norm):
       the linear extrapolation is used only where its predicted change of f over dt is at most half of f itself.
  tsr  geometric ramp over the first interval with the scheme's own step (ramp_start): sizes hr, hr, 2hr, ..., dt/2,
       hr <= h_ramp step units; every ramp step after the first has N_{n-1} = N(t0) exactly; then the gate march from
       t0 + dt with history (u0, f0) (the RK3-start structure).  For start layers (hot bump at t0 = 0), where every
       history at full dt fails because the first Newton solve from u0 across the layer floors (G0 2090 vs 0.069).
  rk3  the gate's own start (RK3 at h_RK3 over the first interval), for arms that change something else.
Folder config "heat_pc": "fft" = heat-block factor CG with a diagonally scaled FFT preconditioner instead of Jacobi.
Folder config "s0_rel" / "e1_fac": ONE change of the S0 relative clause (1e-6) / the E1 test factor (0.1) (accept_install).
Folder config "extra_case" cases (EXTRA_CASES, from E30) + "refdir" (their reference folder).
Folder config "stall2g": true = the provisional-base stop rule stall2g (O2, adopted 2026-10-10 13:43).
Folder config "onepass_c": c1 = stop-rule DIAGNOSTIC: accept after pass 1 if |G1| <= c1 |G0| (decision support only).
Folder config "heat_rich": false = heat block without the 6c Richardson correction (wall lever arm).
Folder config "cfg": {"tau_cg": x} = one-change override of the heat-preconditioner CG tolerance (wall lever arms).
Accounting (o1_cost_equal.py compatible): start = the starter's f / wall (ts2: incl. the discarded step); the steps =
every kept scheme step (n_f, wall_s per step as in the gate cells).  Errors vs the same RK3 h/4 references.

Results go to results/C1_<starter>/entries/NEW__<case>__x<M>__<arm>.json (same ids as the gate, one folder per starter,
so code/o1_cost_equal.py reads them unchanged).  The folder's config.json: {"set", "heat_form", "kinds": ["NEW"],
"order", "ladder_override", "starter"}.  Entry dispatch = o1_gate.py's (imported; only run_new_gate is replaced).
Usage (GPU job only; GATE_RES must point at results/C1_<starter>):  python c1_gate.py --next | --remaining | --entry ID
"""
import gc
import hashlib
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
assert os.environ.get("GATE_RES", "").rstrip("/").split("/")[-1].startswith("C1_"), "GATE_RES must be results/C1_<starter>"
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import o1_gate as G1  # noqa: E402  (binds every output path to GATE_RES)

Z, F, O = G1.Z, G1.F, G1.O

# Extra cases (folder config "extra_case"): definitions copied from E30 code/e30_gpu.py NEWCASES (read-only there), so
# C1 can run one-change arms on them; their references live in E30's pool (folder config "refdir").
EXTRA_CASES = {
    "TGVm_64": {"state": "TGVm", "grid": 64, "kind": "flow", "arm": "gt", "fam": "TGVm", "family": "taylor_green",
                "name": "Taylor-Green P3 64^3 (largest-Mach state)", "t0": 0.3001465470681463,
                "h": 0.0002730562676330205},
}
for _c, _v in EXTRA_CASES.items():
    Z.CASES.setdefault(_c, dict(_v, K=400, ladder=[1, 2, 5, 10, 20, 50, 100], lock=[], cbase=[10], ref="own",
                                group="R"))
    G1.GB.STATE_FAMILY.setdefault(_v["state"], _v["family"])
    G1.LADDER.setdefault(_c, (_v["arm"], [1, 2, 5, 10, 20, 50, 100]))


def starter():
    s = G1.config().get("starter")
    assert s in ("ts1", "ts2", "ts0", "tsl", "tsr", "rk3"), s
    return s


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


TSL_C = 0.5
CFG_KEYS = ("tau_cg",)            # per-folder one-change overrides of the step configuration (config.json "cfg")


def cfg_override(cfg):
    o = G1.config().get("cfg") or {}
    assert set(o) <= set(CFG_KEYS), o
    for k, v in o.items():
        assert k in cfg, (k, cfg)
        cfg = dict(cfg, **{k: float(v)})
    return cfg
TS_DIAG = {}


def taylor_hist(cx, u0, dt):
    """ts1 history from u0 alone: (hist, f calls)."""
    S6 = Z.S6
    f0 = S6.sync(cx.ops._f(u0))
    if hasattr(cx, "jf"):
        Jf0 = S6.sync(cx.jf(u0, f0))
        nf = 2
    else:                                            # fallback: start_hist(u0, u0) = f(u0) twice + Jf(u0)
        h = cx.start_hist(u0, u0)
        f0, Jf0 = h["fn"], S6.sync(h["Jfn"])
        nf = 3
    nrm = S6.Norm(u0)
    a, b = nrm(f0), nrm(dt * Jf0)
    th = 1.0
    if starter() == "ts0":
        th = 0.0
    elif starter() == "tsr":
        th = 1.0                                  # the ramp's first (small) step uses the ts1 history
    elif starter() == "tsl":
        th = min(1.0, TSL_C * a / b) if b > 0 else 1.0
    hist = {"un1": u0 - (th * dt) * f0, "fn1": f0 - (th * dt) * Jf0, "un": u0, "fn": f0, "Jfn": Jf0}
    TS_DIAG.update(norm_f0=a, norm_dt_Jf0=b, ratio=(b / a if a > 0 else None), theta=th, tsl_c=TSL_C)
    return hist, nf


def ts2_hist(hist, dt, f1, q1):
    u0, f0, Jf0 = hist["un"], hist["fn"], hist["Jfn"]
    return {"un1": u0 - dt * f0 + (0.5 * dt) * (f1 - f0), "fn1": f0 - dt * Jf0 + (0.5 * dt) * (q1 - Jf0),
            "un": u0, "fn": f0, "Jfn": Jf0}


def make_start(cx, u0, dt, step_fn, conf_items):
    """Returns hist, mem, start record.  step_fn(hist, mem, j) -> (u, fu, q, info, mo, rec, st)."""
    X, S6 = F.X, Z.S6
    S6.sync(cx.start_hist(u0, u0)["Jfn"])          # warm-up of the history kernels (as the gate's march), discarded
    t1 = time.perf_counter()
    hist, nf = taylor_hist(cx, u0, dt)
    S6.sync(hist["Jfn"])
    w = time.perf_counter() - t1
    start = {"starter": starter(), "taylor_diag": dict(TS_DIAG), "wall_rk3_s": 0.0, "f_calls_rk3": 0, "f_calls_hist": nf, "wall_hist_s": w,
             "fcount_start": nf}
    mem = X.init_mem(conf_items, hist)
    return hist, mem, start


def ts2_redo(cx, hist, mem, dt, step_fn, start, conf_items):
    X = F.X
    t1 = time.perf_counter()
    u1, fu1, q1, info, mo, rec, st = step_fn(hist, dict(mem), 1)
    w = time.perf_counter() - t1
    keep = ("stop_fired", "passes", "inner_its_per_pass", "G_final_over_G0", "failed", "fail_reason", "n_f", "wall_s")
    start["ts2_first_step"] = {k: rec.get(k) for k in keep}
    start["f_calls_hist"] += int(rec.get("n_f") or 0)
    start["fcount_start"] = start["f_calls_hist"]
    start["wall_hist_s"] += w
    if rec.get("failed") or not F.finite(u1):
        return None, None
    h2 = ts2_hist(hist, dt, fu1, q1)
    del st, info, mo
    gc.collect()
    return h2, X.init_mem(conf_items, h2)


H_RAMP = 8.0                       # tsr: first ramp step <= H_RAMP step units (h_RK3 / dt_cond); config "h_ramp"


def ramp_start(cx, u0, dt, M, cls, cap, cfg, vcfg, arm, items, refload):
    """tsr: geometric ramp over the first interval, all with the scheme's own step: sizes hr, hr, 2hr, 4hr, ..., dt/2
    (K + 1 steps, sum = dt, hr = dt / 2^K, K = ceil(log2(M / h_ramp))).  Step 1 uses the ts1 history at size hr; every
    later ramp step of size s starts at t0 + s, so its N_{n-1} is N(t0) EXACTLY (history u0, f0).  After the ramp the
    march continues at dt from t0 + dt with history (u0, f0), the RK3-start structure.  Each new step size gets one
    untimed warm-up run (compilation excluded, as for the gate's warm-up step).  Returns (hist, mem, start), or
    (None, None, start) when a ramp step fails."""
    X, S6 = F.X, Z.S6
    hramp = float(G1.config().get("h_ramp") or H_RAMP)
    K = max(1, int(math.ceil(math.log2(max(M / hramp, 1.0000001)))))
    hr = dt / 2.0 ** K
    sizes = [hr] + [hr * 2.0 ** k for k in range(K)]
    assert abs(sum(sizes) - dt) <= 1e-12 * dt, (sizes, dt)
    S6.sync(cx.start_hist(u0, u0)["Jfn"])
    t1 = time.perf_counter()
    hist, nf = taylor_hist(cx, u0, hr)
    S6.sync(hist["Jfn"])
    w0 = time.perf_counter() - t1
    f0 = hist["fn"]
    start = {"starter": "tsr", "taylor_diag": dict(TS_DIAG), "wall_rk3_s": 0.0, "f_calls_rk3": 0, "f_calls_hist": nf,
             "wall_hist_s": w0, "fcount_start": nf, "ramp_K": K, "ramp_sizes_over_unit": [x / cx.S.h_rk3 for x in sizes],
             "h_ramp": hramp, "ramp_steps": [], "ramp_warm_s": 0.0}
    mem = X.init_mem(items, hist)
    u = fu = q = None
    for k, sk in enumerate(sizes):
        if k > 0:
            hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu, "Jfn": q}
            mem = X.init_mem(items, hist)
        tw = time.perf_counter()
        w_ = cls(cx, hist, sk, cfg, vcfg)
        w_.e_hist = []
        w_.run(dict(mem))
        del w_
        start["ramp_warm_s"] += time.perf_counter() - tw
        t1 = time.perf_counter()
        u, fu, q, info, mo, rec, st = F.run_step(cls, cap, cx, hist, sk, cfg, vcfg, mem, [], 1, M, arm)
        S6.sync(u)
        w = time.perf_counter() - t1
        keep = ("stop_fired", "passes", "inner_its_per_pass", "G0", "G_final_over_G0", "failed", "fail_reason", "n_f",
                "wall_s")
        rs = {kk: rec.get(kk) for kk in keep}
        rs["size_over_unit"] = sk / cx.S.h_rk3
        start["ramp_steps"].append(rs)
        start["f_calls_hist"] += int(rec.get("n_f") or 0)
        start["wall_hist_s"] += w
        del st, info, mo
        gc.collect()
        if rec.get("failed") or not F.finite(u):
            start["fcount_start"] = start["f_calls_hist"]
            return None, None, start
    start["fcount_start"] = start["f_calls_hist"]
    uref = refload(u.shape)
    start["err"] = S6.Norm(uref)(u - uref)
    del uref
    hist = {"un1": u0, "fn1": f0, "un": u, "fn": fu, "Jfn": q}     # as start_hist(u0, u1): Jfn for the step-1 estimate
    mem = X.init_mem(items, {"Jfn": q})
    return hist, mem, start


# ------------------------------------------------------------------------------------------------ heaters (E15 march)
def march_heater(cx, case, M, eid, nint, err, arm):
    """e15_gpu.march15 with the RK3 start replaced (no checkpoint / probe paths: every C1 cell is short)."""
    X, S6, P = F.X, Z.S6, F.P
    conf = F.arm_conf(case, arm)
    h, u0 = cx.S.h_rk3, cx.S.u
    assert u0.dtype == Z.jnp.float64
    cls, cap = F.make_e15_class(case, F.class_arm(arm))
    cfg = P.cfg(P.NEW, tau_in=conf["tau_in"])
    cfg = cfg_override(cfg)
    vcfg = {"items": conf["items"], "rec": None}
    dt = M * h

    def step_fn(hist, mem, j, e_hist=()):
        return F.run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, list(e_hist), j, M, arm)

    j0 = 1
    if starter() == "tsr":
        hist, mem, start = ramp_start(cx, u0, dt, M, cls, cap, cfg, vcfg, arm, conf["items"],
                                      lambda shp: F.load_ref(case, "h4", M, shp))
        if hist is None:
            return dict(status="failed_start", case=case, M=M, dt=dt, start=start, steps=[], n_intervals=nint)
        j0 = 2
    else:
        hist, mem, start = make_start(cx, u0, dt, step_fn, conf["items"])
    t1 = time.perf_counter()
    w_ = cls(cx, hist, dt, cfg, vcfg)              # untimed warm-up step (compilation), discarded
    w_.e_hist = []
    w_.run(dict(mem))
    del w_
    warm = time.perf_counter() - t1
    gc.collect()
    if starter() == "ts2":
        hist, mem = ts2_redo(cx, hist, mem, dt, step_fn, start, conf["items"])
        if hist is None:
            return dict(status="failed_start", case=case, M=M, dt=dt, start=start, steps=[], n_intervals=nint)
    steps, e_hist, status = [], [], "ok"
    for j in range(j0, nint + 1):
        u, fu, q, info, mo, rec, st = step_fn(hist, mem, j, e_hist)
        fin = F.finite(u) and info["status"] != "nonfinite"
        rec["finite"] = fin
        if not fin:
            rec["failed"], rec["fail_reason"] = True, rec["fail_reason"] or "non-finite iterate"
        if fin:
            rec["phys"] = F.phys3(u)
            rec["E4"] = F.WK.e4_pr(u, *cx.gas)
            if j in err:
                uref = F.load_ref(case, "h4", j * M, u.shape)
                rec["err"] = S6.Norm(uref)(u - uref)
                del uref
        F.write_step(eid, j, rec)
        steps.append(rec)
        G1.log("%s j=%d %s passes=%d G/G0=%.3g err=%s wall=%.2fs fail=%s" % (
            eid, j, rec["stop_fired"], rec["passes"], rec.get("G_final_over_G0") or float("nan"), rec.get("err"),
            rec["wall_s"], rec["failed"]))
        if rec["failed"]:
            status = "failed_step"
            break
        mem = mo
        if rec.get("e_raw_final") is not None and math.isfinite(rec["e_raw_final"]):
            e_hist = (e_hist + [float(rec["e_raw_final"])])[-3:]
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u, "fn": fu}
        del st, q, info
        gc.collect()
    stops = {}
    for s in steps:
        stops[s["stop_fired"]] = stops.get(s["stop_fired"], 0) + 1
    return {"status": status, "case": case, "M": M, "dt": dt, "h_rk3": h, "t0": cx.S.t, "arm": arm,
            "conf": {k: (list(v) if isinstance(v, tuple) else v) for k, v in conf.items()}, "cfg": cfg,
            "n_intervals": nint, "n_steps_planned": nint - j0 + 1, "n_steps_done": len(steps), "start": start,
            "warmup_s": warm,
            "steps": steps, "stops": stops, "failed_at_interval": next((s["j"] for s in steps if s["failed"]), None),
            "fail_reason": next((s["fail_reason"] for s in steps if s["failed"]), None),
            "n_E1": sum(1 for s in steps if s["stop_fired"] == "E1"), "t_f_ms": cx.t_f, "unit": cx.unit,
            "peak_mem_GB": (F.E.peak_bytes() or 0) / 1e9}


# ------------------------------------------------------------------------------------------------ hot bump (E16 march)
def march_hot(cx, M, eid):
    """e16_gpu.march16 (arm ii: u0 = u_n, no predictor) with the RK3 start replaced."""
    G = Z.G
    X, S6, P = G.X, Z.S6, G.P
    case = "HOT_64"
    arm = "ii"
    cs = G.PLAN[case]
    nint = cs["nsteps"] + 1
    conf = X.CONF["heater"]
    h, u0 = cx.S.h_rk3, cx.S.u
    cls, cap = G.make_e16_class(arm)
    cfg = P.cfg(P.NEW, tau_in=conf["tau_in"])
    cfg = cfg_override(cfg)
    vcfg = {"items": conf["items"], "rec": None}
    dt = M * h

    def step_fn(hist, mem, j, e_hist=()):
        return F.run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, list(e_hist), j, M, arm)

    j0 = 1
    if starter() == "tsr":
        hist, mem, start = ramp_start(cx, u0, dt, M, cls, cap, cfg, vcfg, arm, conf["items"],
                                      lambda shp: G.load_ref(case, M, shp))
        if hist is None:
            return dict(status="failed_start", case=case, M=M, dt=dt, start=start, steps=[], n_intervals=nint)
        j0 = 2
    else:
        hist, mem, start = make_start(cx, u0, dt, step_fn, conf["items"])
    t1 = time.perf_counter()
    w_ = cls(cx, hist, dt, cfg, vcfg)
    w_.e_hist = []
    w_.run(dict(mem))
    del w_
    warm = time.perf_counter() - t1
    gc.collect()
    if starter() == "ts2":
        hist, mem = ts2_redo(cx, hist, mem, dt, step_fn, start, conf["items"])
        if hist is None:
            return dict(status="failed_start", case=case, M=M, dt=dt, start=start, steps=[], n_intervals=nint)
    steps, e_hist, status = [], [], "ok"
    for j in range(j0, nint + 1):
        u, fu, q, info, mo, rec, st = step_fn(hist, mem, j, e_hist)
        G.e16_fields(st, rec)
        fin = F.finite(u) and info["status"] != "nonfinite"
        rec["finite"] = fin
        if not fin:
            rec["failed"], rec["fail_reason"] = True, rec["fail_reason"] or "non-finite iterate"
        if fin:
            uref = G.load_ref(case, j * M, u.shape)
            rec["err"] = S6.Norm(uref)(u - uref)
            del uref
        G.write_step(eid, j, rec)
        steps.append(rec)
        G1.log("%s j=%d %s passes=%d inner=%s G/G0=%s err=%s wall=%.2fs fail=%s" % (
            eid, j, rec["stop_fired"], rec["passes"], rec["inner_its_per_pass"], rec.get("G_final_over_G0"),
            rec.get("err"), rec["wall_s"], rec["failed"]))
        if rec["failed"]:
            status = "failed_step"
            break
        mem = mo
        if rec.get("e_raw_final") is not None and math.isfinite(rec["e_raw_final"]):
            e_hist = (e_hist + [float(rec["e_raw_final"])])[-3:]
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": u, "fn": fu}
        del st, q, info
        gc.collect()
    stops = {}
    for s in steps:
        stops[s["stop_fired"]] = stops.get(s["stop_fired"], 0) + 1
    return {"status": status, "case": case, "M": M, "dt": dt, "h_unit": h, "t0": cx.S.t, "arm": arm,
            "n_intervals": nint, "n_steps_planned": nint - j0 + 1, "n_steps_done": len(steps), "start": start,
            "warmup_s": warm, "steps": steps, "stops": stops, "conf": {k: (list(v) if isinstance(v, tuple) else v)
                                                                       for k, v in conf.items()}, "cfg": cfg,
            "failed_at_interval": next((s["j"] for s in steps if s["failed"]), None),
            "fail_reason": next((s["fail_reason"] for s in steps if s["failed"]), None),
            "t_f_ms": cx.t_f, "unit_costs": cx.unit, "peak_mem_GB": (F.E.peak_bytes() or 0) / 1e9}


# ------------------------------------------------------------------------------------------------ entry
def heat_rich_install():
    """Folder config "heat_rich": false = ONE change: the heat block's factors WITHOUT the 6c Richardson correction
    (one frozen-kappa CG solve per factor instead of solve + exact-L residual + second solve; MHeatR2.rich = False,
    O1's factor-only option).  Absent / true = production 6c."""
    hr = G1.config().get("heat_rich", True)
    if hr is False:
        orig = O.make_mheat_r2

        def mk(Base, poles):
            cls = orig(Base, poles)
            cls.rich = False
            return cls
        O.make_mheat_r2 = mk
    return hr


def accept_install():
    """Folder config "s0_rel": r = ONE change: the S0 relative clause |G| <= r |G0| (production 1e-6);
    "e1_fac": a = ONE change: the E1 test s_hat <= a e_est (production 0.1).  Both patch the ORIGINAL E15 E1Rule (the base
    of the guarded rule), so the guard, band and every other clause stay as they are.  Lane C1 / R1 lever for smooth cases
    at small M where production steps are solve-limited."""
    c = G1.config()
    r, a = c.get("s0_rel"), c.get("e1_fac")
    if r is None and a is None:
        return None
    base = next(c for c in type.mro(F.E1Rule) if c.__module__ == "e15_gpu" and "update" in c.__dict__
                and c.__name__ == "E1Rule")                 # the ORIGINAL E15 rule in the installed rule's MRO
    if r is not None:
        oi = base.__init__

        def init(self, g0, st, _oi=oi, _r=float(r)):
            _oi(self, g0, st)
            self.rel0 = _r
        base.__init__ = init
    if a is not None:
        import math as _m
        fa = float(a)

        def update(self, g):
            prev = self.hist[-1]
            self.hist.append(float(g))
            k = len(self.st._e1_d)
            if self.floor is None and _m.isfinite(g) and _m.isfinite(prev) and g >= 0.9 * prev:
                self.floor = float(min(x for x in self.hist[1:] if _m.isfinite(x)))
                self.stall_pass = len(self.hist) - 1
            ok_floor = self.floor is not None and self.floor <= self.FLOOR_MAX * self.g0
            thr = max(self.rel0 * self.g0, self.fac * self.floor if ok_floor else 0.0)
            e = self.st.s2_eest() if _m.isfinite(g) else None
            if e is not None and _m.isfinite(e):
                self.e_last = e
            rho, sh = self.shat()
            rec = {"pass": k, "G": float(g), "G_over_G0": float(g) / self.g0 if self.g0 > 0 else None,
                   "d": self.st._e1_d[-1] if self.st._e1_d else None, "rho": rho, "s_hat": sh, "e_raw": e,
                   "e_guarded": self.guard(e), "floor": self.floor, "forced_by_E1": k in self.st._e1_forced,
                   "e1_fac": fa}
            kind = None
            if _m.isfinite(g):
                if e is not None and _m.isfinite(e) and sh <= fa * e:
                    kind = "E1"
                elif g <= self.rel0 * self.g0:
                    kind = "S0_rel1e-6"
                elif self.floor is not None:
                    if ok_floor:
                        if g <= self.fac * self.floor:
                            kind = "S0_floor_passes"
                    else:
                        kind = "FAIL_floor_gt_1e-3"
            rec["clause"] = kind
            self.log.append(rec)
            return (kind is not None), kind, thr
        base.update = update
    return {"s0_rel": r, "e1_fac": a}


STALL = {}


def stall2g_install():
    """Folder config "stall2g": true = the provisional-base stop rule (ADOPTED 2026-10-10 13:43, lane O2): the floor is
    registered only after TWO consecutive passes without a 10 % decrease of the true |G|; divergence guard: fail at once
    if |G_k| > 10 |G0| or non-finite.  Logic copied verbatim from code/o2_cg.py make_stall2(guard=True) (importing o2_cg
    would re-bind the output paths); installed over the guarded E1 rule, under any C1 diagnostic rule."""
    if not G1.config().get("stall2g"):
        return False
    import math as _m
    base = F.E1Rule
    assert getattr(base, "_e25_guarded", False), "stall2g: install after the guarded rule"
    if getattr(base, "_c1_stall2g", False):
        return True
    if "FAIL_divergence_guard" not in Z.X.FAIL_KINDS:
        Z.X.FAIL_KINDS = tuple(Z.X.FAIL_KINDS) + ("FAIL_divergence_guard",)
        F.FAIL_KINDS = tuple(F.FAIL_KINDS) + ("FAIL_divergence_guard",)

    class Stall2Rule(base):
        _c1_stall2g = True

        def __init__(self, g0, st):
            super().__init__(g0, st)
            self._o2_run = 0
            self._o2_deferred = 0

        def update(self, g):
            if not _m.isfinite(g) or g > 10.0 * self.g0:
                acc, kind, thr = super().update(g)
                if self.log:
                    self.log[-1]["clause_base"] = kind
                    self.log[-1]["clause"] = "FAIL_divergence_guard"
                STALL["guard_fired"] = STALL.get("guard_fired", 0) + 1
                return True, "FAIL_divergence_guard", thr
            prev = self.hist[-1]
            defer = False
            if (self.floor is None and _m.isfinite(g) and _m.isfinite(prev) and g >= 0.9 * prev):
                self._o2_run += 1
                defer = self._o2_run < 2
            else:
                self._o2_run = 0
            if not defer:
                return super().update(g)
            self.hist.append(float("inf"))
            try:
                out = super().update(g)
            finally:
                del self.hist[-2]
            self._o2_deferred += 1
            STALL["deferred"] = STALL.get("deferred", 0) + 1
            if self.log:
                self.log[-1]["o2_stall_deferred"] = True
            return out
    Stall2Rule.__name__ = "Stall2Rule"
    F.E1Rule = Stall2Rule
    return True


def onepass_install():
    """Folder config "onepass_c": c1 = STOP-RULE DIAGNOSTIC (decision support for Sanaa, not adoptable by C1): accept
    after pass 1 when the true |G1| <= c1 |G0| (finite), where the ruled E1 + guard would ask for a second pass.  Every
    other clause unchanged (subclass of the installed guarded E1 rule)."""
    c1 = G1.config().get("onepass_c")
    if c1 is None:
        return None
    c1 = float(c1)
    base = F.E1Rule
    assert getattr(base, "_e25_guarded", False), "onepass: install after the guarded rule"
    if getattr(base, "_c1_onepass", None) is not None:
        return c1

    class OnePass(base):
        _c1_onepass = c1

        def update(self, g):
            accept, kind, thr = super().update(g)
            rec = self.log[-1]
            if not accept and rec.get("pass") == 1 and math.isfinite(g) and g <= c1 * self.g0:
                kind = "C1_onepass"
                rec["clause"] = kind
                rec["c1_onepass"] = c1
                accept = True
            return accept, kind, thr
    F.E1Rule = OnePass
    if "C1_onepass" not in F.CONVERGED:
        F.CONVERGED = tuple(F.CONVERGED) + ("C1_onepass",)
    return c1


FFTPC = {"kern": None, "lam": {}}


def _lam_grid(shape, dx):
    """Fourier symbol of the frozen-kappa operator's stencil at unit kappa (e6_core ScalarAny.Lk: 4th-order face gradient
    (T_{i-1} - 27 T_i + 27 T_{i+1} - T_{i+2}) / (24 dx), then the face difference / dx), summed over the 3 axes; real,
    <= 0, exact for constant kappa (checked in numpy to 1.5e-15)."""
    import numpy as np
    key = (tuple(shape), tuple(float(d) for d in dx))
    if key not in FFTPC["lam"]:
        out = 0.0
        for a, (n, d) in enumerate(zip(shape, dx)):
            th = 2.0 * np.pi * np.fft.fftfreq(n)
            g = (np.exp(-1j * th) - 27.0 + 27.0 * np.exp(1j * th) - np.exp(2j * th)) / 24.0
            la = (g * (1.0 - np.exp(-1j * th))).real / d ** 2
            sh = [1, 1, 1]
            sh[a] = n
            out = out + la.reshape(sh)
        FFTPC["lam"][key] = Z.jnp.asarray(out)
    return FFTPC["lam"][key]


def _fft_kernel(K):
    """COCG of e6_core.Kernels.cg VERBATIM except the preconditioner: M^-1 r = Wh^-1 A^-1 Wh^-1 r, A = the constant-
    coefficient operator c0 Dbar + c1 dt kbar L_unit (diagonal in Fourier space, symbol sig), Wh = sqrt(diag(S) / diag(A))
    (diagonally scaled FFT preconditioner: exact inverse for constant coefficients; Jacobi-like local scaling otherwise).
    Real right sides use rfftn (real symbol), complex ones fftn."""
    jax, jnp, lax = Z.jax, Z.jnp, Z.jax.lax
    import e6_core as C

    def cg(Pm, c, dt, b, y0, tol, maxit, wh, sig):
        D = Pm[1]
        cplx = jnp.iscomplexobj(b)
        n = b.shape[-1]

        def S(y):
            return C._poly_B(K, Pm, c, dt, D * y)

        def M(r):
            if cplx:
                return jnp.fft.ifftn(jnp.fft.fftn(r / wh) / sig) / wh
            sr = sig[..., : n // 2 + 1]
            return jnp.fft.irfftn(jnp.fft.rfftn(r / wh) / sr, s=r.shape) / wh

        def dot(a, bb):
            return jnp.sum(a * bb)
        bn = jnp.sqrt(jnp.real(jnp.vdot(b, b)))
        r = b - S(y0)
        z = M(r)
        p = z
        rz = dot(r, z)
        rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))

        def cond(st):
            y, r, z, p, rz, rn, k = st
            return (k < maxit) & (rn > tol * bn) & jnp.isfinite(rn)

        def body(st):
            y, r, z, p, rz, rn, k = st
            q = S(p)
            alpha = rz / dot(p, q)
            y = y + alpha * p
            r = r - alpha * q
            z = M(r)
            rz2 = dot(r, z)
            p = z + (rz2 / rz) * p
            rn = jnp.sqrt(jnp.real(jnp.vdot(r, r)))
            return (y, r, z, p, rz2, rn, k + 1)
        y, r, z, p, rz, rn, k = lax.while_loop(cond, body, (y0, r, z, p, rz, rn, jnp.asarray(0)))
        return y, k, rn / bn
    return jax.jit(cg)


def heat_pc_install():
    """Folder config "heat_pc": "fft" = ONE change: the heat block's frozen-kappa factor CG uses the diagonally scaled
    FFT preconditioner (constant-coefficient inverse at the mean face kappa and mean D, scaled by sqrt(diag ratio))
    instead of Jacobi; same tolerance, same COCG, same factors, same 6c Richardson."""
    pc = G1.config().get("heat_pc")
    if pc is None:
        return None
    assert pc == "fft", pc
    orig = O.make_mheat_r2
    jnp = Z.jnp
    import e6_core as C

    def mk(Base, poles):
        cls = orig(Base, poles)

        class MHeatFFT(cls):
            def __init__(self, *a, **k):
                cls.__init__(self, *a, **k)
                er = self.er
                assert er.mode == "picard" and er.kf is not None, er.mode
                if FFTPC["kern"] is None:
                    FFTPC["kern"] = _fft_kernel(er._K)
                self._lam = _lam_grid(er.D.shape, er.ops.sc.dx)
                self._kb = float(sum(jnp.mean(k_) for k_ in er.kf) / 3.0)
                self._Db = float(jnp.mean(er.D))
                self._dx2 = float(sum(1.0 / d ** 2 for d in er.ops.sc.dx))
                self._pcs = {}
                self.fft_its = 0

            def _pc(self, c, dS):
                key = id(dS)
                if key not in self._pcs:
                    c0, c1 = c[0], c[1]
                    assert len(c) == 2, c
                    a0 = c0 * self._Db + c1 * self.dt * (-(27.0 / 12.0) * self._kb * self._dx2)
                    sig = c0 * self._Db + c1 * self.dt * self._kb * self._lam
                    wh = jnp.sqrt(dS / a0)
                    self._pcs[key] = (wh, sig)
                return self._pcs[key]

            def _solve(self, z, c, dS, rec):
                cplx = jnp.iscomplexobj(c)
                rhs = z[4].astype(jnp.complex128) if cplx else z[4]
                wh, sig = self._pc(c, dS)
                y, its, rel = FFTPC["kern"](self.er.params, c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(self.tau),
                                            jnp.asarray(C.INNER_MAXIT), wh, sig)
                its = int(its)
                rec.append([its, Z.S6.f_(rel)])
                self.fft_its += its + 1
                if cplx:
                    self.n_cplx += 1
                    self.cplx_its += its
                    z = z.astype(jnp.complex128)
                else:
                    self.n_real += 1
                    self.real_its += its
                return z.at[4].set(self.er.D * y)
        MHeatFFT.arm = getattr(cls, "arm", None)
        MHeatFFT.rich = getattr(cls, "rich", None)
        return MHeatFFT
    O.make_mheat_r2 = mk
    return pc


def c1_run_new_gate(cx, case, M, arm):
    s = G1.config()["set"]
    heat_pc = heat_pc_install()
    if G1.config().get("refdir"):
        Z.REFDIR = G1.config()["refdir"]
    accept = accept_install()
    stall2g = stall2g_install()
    onepass = onepass_install()
    heat_rich = heat_rich_install()
    info = O.install_set(s)
    G1.heat_form_install()
    eid = "NEW|%s|x%d|%s" % (case, M, arm)
    if starter() == "rk3":                          # the gate's own start (RK3 at h_RK3 over the first interval)
        if case == "HOT_64":
            row = Z.G.march16(cx, "HOT_64", M, "ii", eid)
            row.update({k: v for k, v in Z.common(cx, case).items() if k not in row})
            row["recon"] = cx.recon_info["flag"]
            row = Z.summarize_steps(row, case, M)
        else:
            row = Z.run_new(cx, case, M, arm, eid)
        row["set_info"] = info
        row["mheat_counts"] = O.mh_counts()
        row["dt"] = M * cx.S.h_rk3
        row["M"] = M
        row["c1"] = {"starter": "rk3", "heat_pc": heat_pc, "accept": accept, "stall2g": stall2g, "onepass_c": onepass,
                     "heat_rich": heat_rich, "cfg_override": G1.config().get("cfg"),
                     "c1_gate_sha256": _sha(os.path.abspath(__file__))}
        return row
    if case == "HOT_64":
        assert arm == "ii5g"
        row = march_hot(cx, M, eid)
        row["arm_desc"] = "hot bump: u0 = u_n (E16 arm ii), items 1+3+5, E1 + guard 1e-3; C1 starter " + starter()
    else:
        nint = Z.nint_of(case, M)
        prof = int(G1.config().get("profile") or 0)
        if prof:                                   # wall-overhead diagnostic: first `prof` steps under cProfile
            import cProfile
            import io
            import pstats
            pr = cProfile.Profile()
            pr.enable()
            row = march_heater(cx, case, M, eid, min(nint, prof), set(Z.err_js(case, M)), arm)
            pr.disable()
            out = {}
            for key in ("tottime", "cumulative"):
                b = io.StringIO()
                pstats.Stats(pr, stream=b).sort_stats(key).print_stats(45)
                out[key] = b.getvalue()[-12000:]
            row["profile"] = out
            row["profile_note"] = ("cProfile over the warm-up step + %d scheme steps (starter %s); host-side times: "
                                   "device waits appear in block_until_ready / __float__ / _value / device_get"
                                   % (min(nint, prof), starter()))
        else:
            row = march_heater(cx, case, M, eid, nint, set(Z.err_js(case, M)), arm)
        row["arm_desc"] = Z.ARM_DESC.get(arm, arm) + "; C1 starter " + starter()
    row["arm"] = arm
    row.update({k: v for k, v in Z.common(cx, case).items() if k not in row})
    row["recon"] = cx.recon_info["flag"]
    nplan = row.get("n_steps_planned", row["n_intervals"])
    if row.get("steps") and not G1.config().get("profile"):
        row = Z.summarize_steps(row, case, M)
    t = row.setdefault("totals", {})
    t["steps_planned"] = nplan
    row["n_scheme_steps_planned"] = nplan
    row["completed"] = (row.get("status") == "ok" and len(row.get("steps") or []) == nplan
                        and not any(x.get("failed") for x in row.get("steps") or []))
    row["set_info"] = info
    row["mheat_counts"] = O.mh_counts()
    row["dt"] = M * cx.S.h_rk3
    row["M"] = M
    row["c1"] = {"heat_pc": heat_pc, "accept": accept, "stall2g": stall2g, "stall_counts": dict(STALL), "onepass_c": onepass, "heat_rich": heat_rich, "cfg_override": G1.config().get("cfg"), "starter": starter(), "c1_gate_sha256": _sha(os.path.abspath(__file__)),
                 "one_change": "starter (history at t0 from u0) vs the GATE_T cell of the same M"}
    return row


G1.run_new_gate = c1_run_new_gate

if __name__ == "__main__":
    G1.main()
