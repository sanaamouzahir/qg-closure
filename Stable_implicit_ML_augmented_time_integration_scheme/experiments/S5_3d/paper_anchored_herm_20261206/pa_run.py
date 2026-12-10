"""pa_run.py -- the PAPER-ANCHORED HERM campaign (CASE_SPEC v4 + Sanaa's rulings of 6 Dec): smoke, runs, references,
errors, report.  HERM = the LOCKED scheme (lock6, quintic predictor), EXIT RULE ON, built exactly as the 2-D lane's
d1_run (lk_valid.herm_scheme = rhem3 g10p + RULES_G7 + hfa wiring + hermlocked FLAGS_LOCK6), checked against the
production locked-HERM options record and the live lock settings; records through hermlocked_rec + hl_tables (the SAME
recording path as the HERMES-vs-HERM comparison tables; metric version = sha256 of those two files, written to every
run).  ADDITIVE: new folder; every numerical piece is an existing, unchanged function (pa_ctx header).

Tasks (one process each, packed on the card by MEASURED peak memory):
  herm:<case>:<rung>   locked HERM, constant dt of rung (pa_spec.CFL), t 0 -> 8 (march3, start 'ramp1d'), states saved ONLY
                       at pa_spec.T_SAVE, one ROLLING checkpoint (every 0.1, overwritten in place) for self-requeue
  ref:<case>:<leg>     SSP-RK3 at h (leg 'h') and h/2 (leg 'h2'), h = min(dt_finest / 4, 0.8 sqrt(3) / lambda_max(J(u0))),
                       t 0 -> 8, same saves; lambda_max re-measured every 2000 steps (stop if dt lambda / sqrt(3) > 1)
                       A0 / B0 (anchors, no conduction): their only runs (the explicit reference scheme)
  Family C carries the paper's dye (lk_dye, beside HERM exactly as d1_run; inside the RK3 step as lk_valid.make_step).
Phases:  stage (CPU) -> smoke (GPU: per case measure D -> rescale -> re-measure, IC check, HERM + RK3 steps: peak, s/step,
         stability; a TERM/resume test; disk) -> pool (GPU: the work queue) -> errors (CPU) -> report (CPU)
    <jax py> -B pa_run.py stage|smoke|pool|errors|report --out RUN --part 2d|3d
    <jax py> -B pa_run.py measure|verify|child --out RUN --task T     (children)
Exit: 0 ok; 2 refused; 3 smoke failed; 4 a run failed; 7 live lock wrong; 75 stopped on TERM (requeue)."""
import argparse
import glob
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
LK = os.path.join(S5, "lecoanet_kh2d")
HLD = os.path.join(S5, "hermlocked")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
D1 = os.path.join(S5, "lecoanet_kh2d_drho1_20261206")
for _d in (HLD, BNV, LK, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import pa_spec as P  # noqa: E402

PY = sys.executable
SMOKE_STEPS = 6
CKPT_S = 900.0
LAM_EVERY = 2000
NPROC_MAX = 9
CARD_FRAC = 0.90                 # 10 % headroom (order 6 Dec)
MEM_MARGIN = 2.0                 # job 32017670: 1.1 x peak + 512 MiB OOM-thrashed (BFC: 2.21 GiB allocation refused at the cap)
MEM_PAD_MIB = 1024.0
STOP = {"flag": False}
METRIC_FILES = ("integrators/scheme/hermlocked_rec.py", "experiments/S5_3d/hermlocked/hl_tables.py")
STEP_KEYS = ("t", "h", "npass", "passes_step", "substep_fallback", "fallback_reason", "stop", "status", "kind", "q",
             "rate", "nsub", "depth", "start", "n_f", "n_J", "n_H", "n_L", "n_S", "n_S_real", "n_S_cplx", "cost_C",
             "n_rampsteps", "wall_s", "exit_acted", "attempt_skipped")


def _term(*_a):
    STOP["flag"] = True


def say(m):
    print("[pa_run %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=lambda v: (float(v) if hasattr(v, "__float__") else str(v)))
    os.replace(tmp, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metric_version():
    return {f: sha(os.path.join(SI, f))[:16] for f in METRIC_FILES}


def _test(name, cast, default):
    v = os.environ.get(name)
    if v and os.environ.get("SLURM_JOB_ID") and not os.environ.get("PA_SMOKE_JOB"):
        raise SystemExit("pa_run: %s is a test switch; refused inside the campaign job" % name)
    return cast(v) if v else default


N_SCALE = _test("PA_TEST_NSCALE", float, 1.0)            # laptop tests only: coarser grids
T_END = _test("PA_TEST_TEND", float, P.T_END)
_T_CUT = os.environ.get("PA_T_END")
if _T_CUT:
    # production cut (Sanaa 9 Dec ~23:00): every task of the job ends at PA_T_END instead of pa_spec.T_END (2-D cases other
    # than C0 stop at t = 4, the spec's early error time); must be a saved time <= T_END; recorded in provenance + end.json
    if os.environ.get("PA_TEST_TEND"):
        raise SystemExit("pa_run: PA_T_END and PA_TEST_TEND both set")
    if not (float(_T_CUT) <= P.T_END and all(float(_T_CUT) in P.T_SAVE[f] for f in ("B", "C"))):
        raise SystemExit("pa_run: PA_T_END %s is not a saved time <= %g" % (_T_CUT, P.T_END))
    T_END = float(_T_CUT)


# ------------------------------------------------------------------------------------------------ tasks
def part_cases(part):
    """the part's cases in priority order; env PA_CASES (comma list) keeps only those (Sanaa 7 Dec: family B + V2 in a
    job of their own, family A finished in job 32038447); unset = every case of the part (unchanged)"""
    order = P.ORDER_2D if part == "2d" else P.ORDER_3D
    keep = [c for c in os.environ.get("PA_CASES", "").split(",") if c]
    if not keep:
        return order
    bad = [c for c in keep if c not in order]
    if bad:
        raise SystemExit("pa_run: PA_CASES %s not in part %s %s" % (bad, part, order))
    return tuple(c for c in order if c in keep)


def tasks(part):
    out = []
    for cid in part_cases(part):
        if cid in P.HERM_CASES:
            out += ["herm:%s:%d" % (cid, i) for i in range(4)]
        out += ["ref:%s:h" % cid, "ref:%s:h2" % cid]
    return out


def tparse(t):
    k, cid, x = t.split(":")
    return k, cid, x


def tdir(out, t):
    k, cid, x = tparse(t)
    return os.path.join(out, "runs", cid, ("rung%s" % x) if k == "herm" else ("ref_%s" % x))


def scaled(out, cid):
    """the case's FINAL coefficient (smoke-rescaled) and nu; refused if the smoke did not produce it"""
    s = (rjson(os.path.join(out, "scaled.json"), {}) or {}).get(cid)
    if not s:
        raise SystemExit("pa_run: no rescaled coefficient for %s in RUN/scaled.json (smoke first)" % cid)
    return float(s["coef_final"]), float(s["nu_final"])


# ------------------------------------------------------------------------------------------------ stage (CPU)
def stage(a):
    import lk_valid as LV
    res = dict(ok=True, why=[])
    for cid in part_cases(a.part):
        wjson(os.path.join(a.out, "setup", "case_%s_estimate.json" % cid), P.case_json(cid, n_scale=N_SCALE))
    ho = LV.herm_opts_record(os.environ.get("PA_HERM_OPTS_SRC", LV.HERM_OPTS_SRC))
    if not ho:
        res["ok"] = False
        res["why"].append("no production locked-HERM scheme_options record")
    else:
        wjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), ho)
    res["metric_version"] = metric_version()
    res["tasks"] = tasks(a.part)
    wjson(os.path.join(a.out, "checks", "stage.json"), res)
    say("stage %s %s" % ("OK" if res["ok"] else "REFUSED", res["why"]))
    if res["ok"]:
        wjson(os.path.join(a.out, "done", "phase_stage.json"), dict(ok=True))
    return 0 if res["ok"] else 2


# ------------------------------------------------------------------------------------------------ helpers (jax side)
def prim(jnp, U, g):
    rho = U[0]
    vx, vy, vz = U[1] / rho, U[2] / rho, U[3] / rho
    p = (g - 1.0) * (U[4] - 0.5 * rho * (vx * vx + vy * vy + vz * vz))
    return rho, vx, vy, vz, p


def diag(jnp, U, g):
    rho, vx, vy, vz, p = prim(jnp, U, g)
    out = dict(rho_min=float(jnp.min(rho)), p_min=float(jnp.min(p)),
               mach_max=float(jnp.max(jnp.sqrt(vx * vx + vy * vy + vz * vz) / jnp.sqrt(g * jnp.abs(p) / rho))),
               ke_mean=float(jnp.mean(0.5 * rho * (vx * vx + vy * vy + vz * vz))), finite=bool(jnp.all(jnp.isfinite(U))))
    out["admissible"] = bool(out["finite"] and out["rho_min"] > 0 and out["p_min"] > 0)
    return out


def ic_check(np, cx):
    """the built u(0) against the paper's formulas typed independently (pa_spec.ic_numpy): max abs diff per primitive"""
    u = np.asarray(cx.S.u)
    c = P.case(cx.cid)
    dom = cx.case_json["domain"]
    ax = []
    for i, k in enumerate("xyz"):
        lo, hi = dom[k]["range"]
        n = dom[k]["cells"]
        ax.append(lo + (np.arange(n) + 0.5) * (hi - lo) / n)
    X, Y, Z = np.meshgrid(ax[0], ax[1], ax[2], indexing="ij")
    want = P.ic_numpy(np, cx.cid, X, Y, Z)
    rho, vx, vy, vz, p = prim(np, u, c["gamma"])
    got = dict(rho=rho, u=vx, v=vy, w=vz, p=p)
    return {k: float(np.max(np.abs(got[k] - want[k]))) for k in want}


def peak_bytes():
    try:
        import jax
        return int((jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use") or 0)
    except Exception:  # noqa: BLE001
        return None


def card_mib():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        return float(o.decode().split()[0])
    except Exception:  # noqa: BLE001
        return float(os.environ.get("PA_CARD_MIB", "46068"))


def save_state(np, d, t, U):
    p = os.path.join(d, "state_t%s.npy" % (("%g" % t).replace(".", "p")))
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(U))
    os.replace(tmp, p)


def save_ckpt(np, d, U, t, k, meta):
    """the ONE rolling checkpoint of the run (overwritten in place)"""
    p = os.path.join(d, "ckpt.npy")
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(U))
    os.replace(tmp, p)
    wjson(os.path.join(d, "ckpt.json"), dict(t=float(t), t_repr=repr(float(t)), k=int(k), sha256=sha(p), meta=meta,
                                             utc=time.strftime("%FT%TZ", time.gmtime())))


def on_grid(t, times, dt):
    return [x for x in times if abs(t - x) < 0.5 * dt]


# ------------------------------------------------------------------------------------------------ measure / verify (smoke)
def measure(a):
    """child: build at the spec estimate, s0, the rungs, rho(L_heat) at u(0) -> D at the coarsest rung -> the rescale"""
    import numpy as np
    import pa_ctx as X
    cid = a.task
    c = P.case(cid)
    coef0 = P.coef_estimate(cid)
    w0 = time.time()
    cx = X.make_ctx(cid, coef0 if c["law"] else 0.0, n_scale=N_SCALE)
    s0 = X.smax0(cx)
    dxm = min(float(x) for x in cx.ops.sc.dx)
    rg = P.rungs(c["fam"], s0, dxm)
    rh, hist = X.rho_heat(cx) if c["law"] else (0.0, [])
    D = rg[0][1] * rh
    coef = coef0 if (c["D"] is None or not c["law"]) else coef0 * c["D"] / D
    rec = dict(case=cid, coef_estimate=coef0, s0=s0, dx_min=dxm, rungs=rg, rho_heat=rh, rho_heat_hist=hist[-5:],
               D_measured_at_estimate=D, D_target=c["D"], coef_final=coef, nu_final=P.nu_of(cid, coef),
               lambda_max_J=cx.lambda_max, h_rk3=float(cx.S.h_rk3), ic_check=ic_check(np, cx), flux_d=cx.flux_d,
               build_s=time.time() - w0, info=cx.info)
    wjson(os.path.join(a.out, "smoke", cid, "measure.json"), rec)
    say("measure %s: rho_heat %.4g D %.4g -> coef %.6g (estimate %.6g)" % (cid, rh, D, coef, coef0))
    return 0


def verify(a):
    """child: at the FINAL coefficient: re-measure D, IC check, HERM SMOKE_STEPS steps at the coarsest rung (peak, s/step,
    rates, finite), then RK3 steps at h_ref (peak, s/step)"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx as X
    cid = a.task
    c = P.case(cid)
    m = rjson(os.path.join(a.out, "smoke", cid, "measure.json"))
    coef = float(m["coef_final"])
    cx = X.make_ctx(cid, coef, n_scale=N_SCALE)
    rg = P.rungs(c["fam"], X.smax0(cx), min(float(x) for x in cx.ops.sc.dx))
    rh, _ = X.rho_heat(cx) if c["law"] else (0.0, [])
    rec = dict(case=cid, coef_final=coef, nu_final=P.nu_of(cid, coef), rho_heat=rh, D_measured=rg[0][1] * rh,
               D_target=c["D"], D_per_rung=[r[1] * rh for r in rg], rungs=rg, ic_check=ic_check(np, cx),
               lambda_max_J=cx.lambda_max, h_rk3=float(cx.S.h_rk3))
    rec["ic_ok"] = all(v <= 1e-12 for v in rec["ic_check"].values())
    rec["D_ok"] = c["D"] is None or (not c["law"]) or abs(rec["D_measured"] / c["D"] - 1.0) <= 0.02
    # HERM steps
    if cid in P.HERM_CASES:
        h = herm_smoke(a, cx, rg[0][1])
        rec["herm"] = h
    href = h_ref(cx, rg)
    rec["h_ref"] = href
    rec["rk3"] = rk3_smoke(cx, href)
    rec["peak_bytes"] = peak_bytes()
    rec["ok"] = bool(rec["ic_ok"] and rec["D_ok"] and rec["rk3"]["finite"] and
                     (cid not in P.HERM_CASES or rec["herm"]["ok"]))
    wjson(os.path.join(a.out, "smoke", cid, "verify.json"), rec)
    say("verify %s: D %.4g (target %s) ic %s herm %s rk3 %s peak %s" % (
        cid, rec["D_measured"], c["D"], rec["ic_ok"], (rec.get("herm") or {}).get("ok"), rec["rk3"]["finite"],
        rec["peak_bytes"]))
    return 0 if rec["ok"] else 3


def h_ref(cx, rg):
    return min(rg[-1][1] / 4.0, 0.8 * math.sqrt(3.0) / float(cx.lambda_max))


def rk3_stepper(jax, jnp, cx, dt, dye):
    """one SSP-RK3 step, Shu-Osher form, stage by stage (lk_valid.make_step's form); family C: [u, rho c, rho c1] with
    lk_dye's RHS (nu_dye 2e-5) exactly as lk_valid.make_step"""
    f = cx.ops._f
    if dye:
        import lk_dye as DY
        dx = cx.ops.sc.dx
        fd = jax.jit(lambda u, q: jnp.stack([DY.rhs(jnp, u, q[i], dx, 2e-5) for i in range(q.shape[0])]))

        def F(U):
            return jnp.concatenate([f(U[:5]), fd(U[:5], U[5:])], axis=0)
    else:
        F = f
    s1 = jax.jit(lambda U, Fv: U + dt * Fv)
    s2 = jax.jit(lambda U, U1, Fv: 0.75 * U + 0.25 * (U1 + dt * Fv))
    s3 = jax.jit(lambda U, U2, Fv: U / 3.0 + (2.0 / 3.0) * (U2 + dt * Fv))

    def step(U):
        U1 = s1(U, F(U))
        U2 = s2(U, U1, F(U1))
        return s3(U, U2, F(U2))
    return step


def initial_U(np, jnp, cx):
    u = cx.S.u
    if P.case(cx.cid)["fam"] != "C":
        return u
    import lk_phys as PH
    N = u.shape[1]
    c0 = PH.dye_ic(np, (np.arange(2 * N) + 0.5) / N)[None, :, None] * np.ones(u.shape[1:])
    return jnp.concatenate([u, (u[0] * jnp.asarray(c0))[None], u[0][None]], axis=0)


def rk3_smoke(cx, h):
    import numpy as np
    import jax
    import jax.numpy as jnp
    dye = P.case(cx.cid)["fam"] == "C"
    U = initial_U(np, jnp, cx)
    step = rk3_stepper(jax, jnp, cx, h, dye)
    U = step(U)
    jax.block_until_ready(U)
    t1 = time.time()
    for _ in range(SMOKE_STEPS):
        U = step(U)
    jax.block_until_ready(U)
    return dict(s_per_step=(time.time() - t1) / SMOKE_STEPS, finite=bool(jnp.all(jnp.isfinite(U))), h=h,
                n_steps_8=int(math.ceil(T_END / h)), peak_bytes=peak_bytes())


def scheme_checked(a, cx):
    """locked HERM (lk_valid.herm_scheme) + the production-options check + the live lock settings + the recorder"""
    from integrators.scheme import hermlocked_rec as HR
    from integrators.rhs import jaxfluids_heat as JH
    import bn_lock_run as B
    import lk_valid as LV
    sch, prob = LV.herm_scheme(cx)
    want = (rjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), {}) or {}).get("scheme_options")
    if os.environ.get("PA_TEST_NO_OPTS"):
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("pa_run: PA_TEST_NO_OPTS is a laptop-test switch; refused inside Slurm")
        want = None
    elif not want:
        raise SystemExit("pa_run: no production options record in RUN/inputs (stage phase)")
    diff = LV.opts_diff(dict(sch.o), want) if want else None
    live = B.live_settings(sch)
    tight = float(os.environ.get("PA_TIGHTEN", "0") or 0)
    if tight:
        # FLOOR TEST ONLY (Sanaa 8 Dec): the stop threshold (full-step newton_tol under stop_v3, and the pieces'
        # piece_floor) AND the start tolerance, all divided by PA_TIGHTEN; checked against the production record BEFORE
        # the change (diff above), the change itself recorded in live['tightened']; unset = the lock unchanged
        before = dict(newton_tol=sch.o["newton_tol"], start_tol=sch.o["start_tol"],
                      piece_floor=sch.floor_knobs["piece_floor"], start_tol_knob=sch.floor_knobs["start_tol"])
        sch.o["newton_tol"] = float(sch.o["newton_tol"]) / tight
        sch.o["start_tol"] = float(sch.o["start_tol"]) / tight
        sch.floor_knobs["newton_tol"] = sch.o["newton_tol"]
        sch.floor_knobs["piece_floor"] = float(sch.floor_knobs["piece_floor"]) / tight
        sch.floor_knobs["start_tol"] = float(sch.floor_knobs["start_tol"]) / tight
        live = dict(live, tightened=dict(factor=tight, before=before,
                                         after=dict(newton_tol=sch.o["newton_tol"], start_tol=sch.o["start_tol"],
                                                    piece_floor=sch.floor_knobs["piece_floor"],
                                                    start_tol_knob=sch.floor_knobs["start_tol"])))
    HR.install(sch, maxit=int(JH.SOLVE_MAXIT))
    return sch, prob, diff, live


def herm_smoke(a, cx, dt):
    """SMOKE_STEPS locked-HERM steps after the start at dt: wall per step, passes, rates, outcomes, finiteness"""
    import jax
    import jax.numpy as jnp
    from integrators.scheme import march3
    sch, prob, diff, live = scheme_checked(a, cx)
    recs = []
    w = [time.time()]

    def on_step(S, rec, u_prev):
        recs.append(dict({k: rec.get(k) for k in STEP_KEYS}, wall=time.time() - w[0]))
        w[0] = time.time()
    t0 = time.time()
    status, err = "ok", None
    try:
        res = march3.march(sch, cx.S.u, 0.0, dt, (3 + SMOKE_STEPS) * dt, start="ramp1d", on_step=on_step)
        status = res["status"]
        u = res["u"]
        fin = bool(jnp.all(jnp.isfinite(u)))
    except Exception as ex:  # noqa: BLE001
        status, err, fin = "failed", "%s: %s" % (type(ex).__name__, ex), False
    ws = [r["wall"] for r in recs[1:]]
    out = dict(status=status, err=err, finite=fin, n_steps=len(recs), wall_total_s=time.time() - t0,
               s_per_step=(sorted(ws)[len(ws) // 2] if ws else None), passes=[r.get("npass") for r in recs],
               fallback=[r.get("substep_fallback") for r in recs], rates=[r.get("q") for r in recs],
               live=live, options_diff=diff, peak_bytes=peak_bytes(), dt=dt)
    out["ok"] = bool(status in ("ok", "ok_halved") and fin and not diff and live.get("ok"))
    return out


# ------------------------------------------------------------------------------------------------ smoke (GPU, parent)
def smoke(a):
    if not (rjson(os.path.join(a.out, "done", "phase_stage.json"), {}) or {}).get("ok"):
        raise SystemExit("pa_run: stage not ok")
    cases = [c for c in part_cases(a.part) if not a.only or c in a.only.split(",")]
    res, ok = {}, True
    sc = rjson(os.path.join(a.out, "scaled.json"), {}) or {}
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.90")
    for cid in cases:
        r = {}
        vprev = rjson(os.path.join(a.out, "smoke", cid, "verify.json"), {}) or {}
        for ph in (() if (vprev.get("ok") and cid in sc) else ("measure", "verify")):    # resumable per case
            log = os.path.join(a.out, "log", "smoke_%s_%s.log" % (cid, ph))
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, "a") as fh:
                rc = subprocess.call([PY, "-B", os.path.abspath(__file__), ph, "--task", cid, "--out", a.out],
                                     env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=SI)
            r[ph + "_rc"] = rc
            if rc != 0:
                break
        m = rjson(os.path.join(a.out, "smoke", cid, "measure.json"), {}) or {}
        v = rjson(os.path.join(a.out, "smoke", cid, "verify.json"), {}) or {}
        r.update(ok=bool(r.get("verify_rc", 0) == 0 and v.get("ok")), D_target=v.get("D_target"),
                 D_measured=v.get("D_measured"), coef_final=v.get("coef_final"), nu_final=v.get("nu_final"))
        res[cid] = r
        if r["ok"]:
            sc[cid] = dict(coef_final=v["coef_final"], nu_final=v["nu_final"], D_measured=v["D_measured"],
                           D_target=v["D_target"], coef_estimate=m.get("coef_estimate"),
                           D_at_estimate=m.get("D_measured_at_estimate"), rungs=v["rungs"], h_ref=v["h_ref"],
                           peak_bytes=max([x for x in (v.get("peak_bytes"), (v.get("herm") or {}).get("peak_bytes"),
                                                       v["rk3"].get("peak_bytes")) if x] or [0]),
                           herm_s_per_step=(v.get("herm") or {}).get("s_per_step"),
                           herm_passes=(v.get("herm") or {}).get("passes"),
                           rk3_s_per_step=v["rk3"]["s_per_step"], rk3_steps=v["rk3"]["n_steps_8"])
            wjson(os.path.join(a.out, "scaled.json"), sc)
        ok = ok and r["ok"]
        say("smoke %s: %s" % (cid, r))
    rt = resume_test(a) if (a.part == "3d" or a.resume_test) and not a.only else dict(skipped=True)
    du = disk(a.out)
    wjson(os.path.join(a.out, "smoke", "smoke_%s.json" % a.part), dict(cases=res, resume=rt, disk=du, ok=ok))
    ok = ok and rt.get("ok", True)
    if ok:
        wjson(os.path.join(a.out, "done", "phase_smoke_%s.json" % a.part), dict(ok=True))
    return 0 if ok else 3


def resume_test(a):
    """self-requeue check: the first HERM case of the part, coarsest rung, to t 0.3 with a SIGTERM after the 0.1
    checkpoint -> rc 75 -> rerun resumes from the rolling checkpoint and ends (rc 0); the uninterrupted run beside it"""
    cid = [c for c in part_cases(a.part) if c in P.HERM_CASES][0]
    root = os.path.join(a.out, "smoke", "resume")
    env = dict(os.environ, PA_TEST_TEND="0.3", PA_SMOKE_JOB="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               XLA_PYTHON_CLIENT_MEM_FRACTION="0.45")
    out = {}
    for tag in ("plain", "term"):
        o = os.path.join(root, tag)
        os.makedirs(o, exist_ok=True)
        for f in ("scaled.json",):
            if not os.path.exists(os.path.join(o, f)):
                wjson(os.path.join(o, f), rjson(os.path.join(a.out, f)))
        os.makedirs(os.path.join(o, "inputs"), exist_ok=True)
        wjson(os.path.join(o, "inputs", "herm_scheme_options.json"),
              rjson(os.path.join(a.out, "inputs", "herm_scheme_options.json")))
        cmd = [PY, "-B", os.path.abspath(__file__), "child", "--task", "herm:%s:0" % cid, "--out", o]
        log = open(os.path.join(root, tag + ".log"), "a")
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=SI)
        if tag == "term":
            d = tdir(o, "herm:%s:0" % cid)
            t0 = time.time()
            while time.time() - t0 < 3600 and p.poll() is None:
                ck = rjson(os.path.join(d, "ckpt.json"), {}) or {}
                if float(ck.get("t") or 0) >= 0.1 - 1e-9:
                    p.send_signal(signal.SIGTERM)
                    break
                time.sleep(2)
            rc1 = p.wait()
            p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=SI)
            out["rc_first"] = rc1
        out["rc_" + tag] = p.wait()
        log.close()
    try:
        import numpy as np
        a1 = np.load(os.path.join(tdir(os.path.join(root, "plain"), "herm:%s:0" % cid), "ckpt.npy"))
        a2 = np.load(os.path.join(tdir(os.path.join(root, "term"), "herm:%s:0" % cid), "ckpt.npy"))
        out["rel_l2_resumed_vs_plain"] = float(np.linalg.norm(a1 - a2) / np.linalg.norm(a1))
    except Exception as ex:  # noqa: BLE001
        out["err"] = str(ex)
    out["ok"] = bool(out.get("rc_first") == 75 and out.get("rc_term") == 0 and out.get("rc_plain") == 0)
    say("resume test: %s" % out)
    return out


def disk(out):
    r = {}
    for cmd, k in ((["df", "-h", out], "df"), (["du", "-sh", out], "du_run")):
        try:
            r[k] = subprocess.check_output(cmd, timeout=120).decode()[-400:]
        except Exception as ex:  # noqa: BLE001
            r[k] = str(ex)
    return r


# ------------------------------------------------------------------------------------------------ the run children
def child(a):
    import lk_ctx as LC
    LC.enable_x64()
    signal.signal(signal.SIGTERM, _term)
    k, cid, x = tparse(a.task)
    d = tdir(a.out, a.task)
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    rc = (child_herm if k == "herm" else child_ref)(a, cid, x, d)
    return rc


def _build(a, cid, d, h=None):
    """(cx, U, t, k, resumed): from the rolling checkpoint when present, else from u(0)"""
    import numpy as np
    import jax.numpy as jnp
    import pa_ctx as X
    coef, nu = scaled(a.out, cid)
    meta = rjson(os.path.join(d, "meta.json"))
    ck = rjson(os.path.join(d, "ckpt.json"))
    if ck and meta:
        p = os.path.join(d, "ckpt.npy")
        if sha(p) != ck["sha256"]:
            raise SystemExit("pa_run: checkpoint sha mismatch in %s" % d)
        U0 = np.load(p)
        cx = X.make_ctx(cid, coef, u=jnp.asarray(U0[:5]), t=float(ck["t"]), h=float(meta["h_rk3"]),
                        flux_d=float(meta["flux_d"]), n_scale=N_SCALE)
        pw = os.path.join(d, "norm_w.npy")
        if sha(pw) != meta["norm_w_sha256"]:
            raise SystemExit("pa_run: norm weights sha mismatch")
        cx.norm_weights = jnp.asarray(np.load(pw))
        cx.lambda_max = meta.get("lambda_max")
        return cx, jnp.asarray(U0), float(ck["t"]), int(ck["k"]), meta, True
    cx = X.make_ctx(cid, coef, n_scale=N_SCALE)
    pw = os.path.join(d, "norm_w.npy")
    np.save(pw, np.asarray(cx.norm_weights))
    meta = dict(case=cid, coef=coef, nu=nu, K=cx.info["K"], h_rk3=float(cx.S.h_rk3), flux_d=cx.flux_d,
                lambda_max=cx.lambda_max, norm_w_sha256=sha(pw), ic_check=ic_check(np, cx), info=cx.info,
                metric_version=metric_version(), exit_rule="ON", scheme="HERM locked lock6 (quintic)")
    return cx, initial_U(np, jnp, cx), 0.0, 0, meta, False


def child_herm(a, cid, x, d):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx as X
    from integrators.scheme import march3
    fam = P.case(cid)["fam"]
    cx, U, t0, k0, meta, resumed = _build(a, cid, d)
    if not resumed:
        rg = P.rungs(fam, X.smax0(cx), min(float(v) for v in cx.ops.sc.dx))
        cfl, dt, n_out, n_steps = rg[int(x)]
        meta.update(rung=int(x), cfl=cfl, dt=dt, dt_repr=repr(dt), n_per_out=n_out, n_steps=n_steps, rungs=rg,
                    cfl_why=P.CFL_WHY[fam], t_end=T_END, t_save=list(P.T_SAVE[fam]))
        if not all(v <= 1e-12 for v in meta["ic_check"].values()):
            wjson(os.path.join(d, "fail.json"), dict(why="initial condition differs from the paper", ic=meta["ic_check"]))
            return 2
        wjson(os.path.join(d, "meta.json"), meta)
    sch, prob, diff, live = scheme_checked(a, cx)
    if diff:
        wjson(os.path.join(d, "fail.json"), dict(why="scheme options differ from the production record", diff=diff))
        return 2
    if not live.get("ok"):
        wjson(os.path.join(d, "fail.json"), dict(why="live lock settings wrong (exit rule ON expected)", live=live))
        return 7
    dt, n_out = float(meta["dt"]), int(meta["n_per_out"])
    g = float(cx.gas[0])
    dye = None
    if fam == "C":
        import lk_dye as DY
        sys.path.insert(0, D1)
        from d1_run import Dye
        dye = Dye(jax, jnp, DY, cx.ops.sc.dx, 2e-5)
    segs = sorted(glob.glob(os.path.join(d, "seg_*")))
    seg = os.path.join(d, "seg_%02d" % len(segs))
    os.makedirs(seg, exist_ok=True)
    wjson(os.path.join(seg, "start.json"), dict(t0=t0, k0=k0, resumed=resumed, job=os.environ.get("SLURM_JOB_ID"),
                                                restart=os.environ.get("SLURM_RESTART_COUNT"), live=live))
    steps_f = open(os.path.join(seg, "steps.jsonl"), "a", buffering=1)      # line-buffered: progress visible
    series = os.path.join(d, "series.jsonl")
    box = dict(q=U[5:] if dye else None, u=U[:5], f=None, t=t0, last_ck=t0, n=0, w0=time.time())
    if not resumed:
        save_state(np, d, 0.0, U)
        save_ckpt(np, d, U, 0.0, 0, dict(at="start"))

    def full():
        return jnp.concatenate([box["u"], box["q"]], axis=0) if dye else box["u"]

    def outputs(t):
        kk = int(round(t / dt))
        if kk % n_out:
            return
        Uf = full()
        r = dict(t=t, k=kk, wall=time.time() - box["w0"], seg=os.path.basename(seg), **diag(jnp, Uf, g))
        with open(series, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        if not r["admissible"]:
            raise RuntimeError("inadmissible state at t %.4f: %s" % (t, r))
        if on_grid(t, P.T_SAVE[fam], dt):
            save_state(np, d, on_grid(t, P.T_SAVE[fam], dt)[0], Uf)
        save_ckpt(np, d, Uf, kk * dt, kk, dict(at="grid", seg=os.path.basename(seg)))
        box["last_ck"] = kk * dt

    def advance(u1, f1, t1):
        if dye is not None:
            box["q"] = dye.step(box["q"], box["u"], box["f"], u1, f1, t1 - box["t"])
        box["u"], box["f"], box["t"] = u1, f1, t1
        outputs(t1)

    def on_start(S, srecs):
        if STOP["flag"]:
            raise KeyboardInterrupt("TERM")
        for r_ in srecs:
            steps_f.write(json.dumps({kk: r_.get(kk) for kk in STEP_KEYS}, default=str) + "\n")
        if dye is not None:
            box["f"] = cx.ops._f(box["u"])
        advance(S["uq"], S["fq"], S["t"] - 2.0 * dt)
        advance(S["um"], S["fm"], S["t"] - dt)
        advance(S["u"], S["f"], S["t"])

    def on_step(S, rec, u_prev):
        steps_f.write(json.dumps({kk: rec.get(kk) for kk in STEP_KEYS}, default=str) + "\n")
        box["n"] += 1
        advance(S["u"], S["f"], float(S["t"]))
        if STOP["flag"]:
            raise KeyboardInterrupt("TERM")

    status, res, err = "running", None, None
    w0 = time.time()
    try:
        res = march3.march(sch, U[:5], t0, dt, T_END, start="ramp1d", on_start=on_start, on_step=on_step)
        status = res["status"]
    except KeyboardInterrupt:
        status = "term"
    except RuntimeError as ex:
        status, err = "failed", str(ex)
    steps_f.close()
    rec_ok = write_records(sch, seg, status, cid, meta)
    end = dict(status=status, err=err, t_reached=box["t"], t_last_ckpt=box["last_ck"], n_steps=box["n"],
               wall_s=time.time() - w0, records_written=rec_ok, peak_bytes=peak_bytes(),
               fail_reason=(res or {}).get("fail_reason"), halvings=(res or {}).get("halvings"),
               utc=time.strftime("%FT%TZ", time.gmtime()), exit_rule="ON", metric_version=metric_version(),
               t_end=T_END)
    wjson(os.path.join(seg, "end.json"), end)
    if status == "term":
        return 75
    if status not in ("ok", "ok_halved"):
        wjson(os.path.join(d, "fail.json"), end)
        return 4
    wjson(os.path.join(d, "end.json"), dict(end, rc=0))
    return 0


def write_records(sch, seg, status, cid, meta):
    """the hermlocked_rec tables of this segment (hl_tables formats = the HERMES comparison's), + the raw export"""
    try:
        import hl_tables as T
        hd = os.path.join(seg, "hl_records")
        os.makedirs(hd, exist_ok=True)
        m = dict(run="%s_rung%s_%s" % (cid, meta.get("rung"), os.path.basename(seg)), counted_steps=None,
                 run_fields=dict(case_code="PA_%s" % cid, dimension=("3d" if P.case(cid)["dim"] == 3 else "2d slab"),
                                 grid="x".join(str(v) for v in meta["info"]["grid"]), arm="herm_lock6",
                                 exit_rule="on", status=status, metric_version=metric_version()))
        with open(os.path.join(hd, "hl_rec.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(meta=m, rec=T.export(sch.hl_rec)), fh, default=str)
        T.write(hd, T.build(sch.hl_rec, m, None), extra_json=dict(status=status, priced="no",
                                                                  metric_version=metric_version()))
        return True
    except Exception as ex:  # noqa: BLE001
        with open(os.path.join(seg, "records_error.txt"), "w") as fh:
            fh.write("%s: %s\n" % (type(ex).__name__, ex))
        return False


def child_ref(a, cid, leg, d):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import pa_ctx as X
    fam = P.case(cid)["fam"]
    cx, U, t, k, meta, resumed = _build(a, cid, d)
    if not resumed:
        rg = P.rungs(fam, X.smax0(cx), min(float(v) for v in cx.ops.sc.dx))
        h = min(rg[-1][1] / 4.0, 0.8 * math.sqrt(3.0) / float(cx.lambda_max))
        n_out = int(math.ceil(P.DT_OUT / h)) * (2 if leg == "h2" else 1)
        dt = P.DT_OUT / n_out
        meta.update(leg=leg, dt=dt, dt_repr=repr(dt), n_per_out=n_out, n_steps=int(round(T_END / dt)), rungs=rg,
                    scheme="SSP-RK3 (explicit), %s" % ("h" if leg == "h" else "h/2"), t_end=T_END,
                    t_save=list(P.T_SAVE[fam]), rule="h = min(dt_finest/4, 0.8 sqrt(3)/lambda_max(J(u0))) on the "
                                                    "0.1 grid; h2 = h/2")
        if not all(v <= 1e-12 for v in meta["ic_check"].values()):
            wjson(os.path.join(d, "fail.json"), dict(why="initial condition differs from the paper", ic=meta["ic_check"]))
            return 2
        wjson(os.path.join(d, "meta.json"), meta)
        save_state(np, d, 0.0, U)
    dt, n_out = float(meta["dt"]), int(meta["n_per_out"])
    g = float(cx.gas[0])
    step = rk3_stepper(jax, jnp, cx, dt, fam == "C")
    import lk_ctx as LC
    n_total = int(round(T_END / dt))
    last_ck, w0 = time.time(), time.time()
    while k < n_total:
        U = step(U)
        k += 1
        t = k * dt
        if k % LAM_EVERY == 0:
            lam = LC.lambda_max(cx.ops, U[:5], npower=20)
            with open(os.path.join(d, "lambda.jsonl"), "a") as fh:
                fh.write(json.dumps(dict(k=k, t=t, lam=lam, cfl=dt * lam / math.sqrt(3.0))) + "\n")
            if dt * lam / math.sqrt(3.0) > 1.0:
                wjson(os.path.join(d, "fail.json"), dict(k=k, t=t, why="dt lambda_max/sqrt 3 = %.3f > 1" %
                                                         (dt * lam / math.sqrt(3.0))))
                return 4
        if k % n_out == 0:
            r = dict(k=k, t=t, wall=time.time() - w0, **diag(jnp, U, g))
            with open(os.path.join(d, "series.jsonl"), "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if not r["admissible"]:
                wjson(os.path.join(d, "fail.json"), dict(k=k, t=t, why="inadmissible", rec=r))
                return 4
            if on_grid(t, P.T_SAVE[fam], dt):
                save_state(np, d, on_grid(t, P.T_SAVE[fam], dt)[0], U)
        if STOP["flag"] or (time.time() - last_ck > CKPT_S and k % n_out == 0):
            save_ckpt(np, d, U, t, k, dict(at="term" if STOP["flag"] else "grid"))   # RK3: one level, any k resumes
            last_ck = time.time()
            if STOP["flag"]:
                return 75
    jax.block_until_ready(U)
    save_ckpt(np, d, U, t, k, dict(at="end"))
    wjson(os.path.join(d, "end.json"), dict(rc=0, t=t, k=k, wall_segment_s=time.time() - w0, peak_bytes=peak_bytes(),
                                            t_end=T_END))
    return 0


# ------------------------------------------------------------------------------------------------ the pool (GPU)
def est_s(sc, t):
    k, cid, x = tparse(t)
    s = sc[cid]
    if k == "herm":
        n = s["rungs"][int(x)][3]
        return n * float(s.get("herm_s_per_step") or 1.0)
    return int(math.ceil(T_END / s["h_ref"])) * (2 if x == "h2" else 1) * float(s.get("rk3_s_per_step") or 0.1)


def pool(a):
    """the work queue: every task of the part not yet done; priority = the part's case order (C0 first), within a case
    longest first; each task's memory fraction = MEM_MARGIN x its case's smoke peak / card + MEM_PAD_MIB; launch while the
    fractions sum <= CARD_FRAC and <= NPROC_MAX processes; the first case's tasks are always launched first (never
    starved: nothing else starts while one of them waits for memory).  TERM -> children TERM -> rc 75 (requeue)."""
    if not (rjson(os.path.join(a.out, "done", "phase_smoke_%s.json" % a.part), {}) or {}).get("ok"):
        raise SystemExit("pa_run: smoke of part %s not ok" % a.part)
    sc = rjson(os.path.join(a.out, "scaled.json"), {})
    card = card_mib()
    todo = []
    for i, cid in enumerate(part_cases(a.part)):
        ts = [t for t in tasks(a.part) if tparse(t)[1] == cid]
        todo += sorted(ts, key=lambda t: -est_s(sc, t))
    todo = [t for t in todo if not os.path.isfile(os.path.join(tdir(a.out, t), "end.json"))
            and not os.path.isfile(os.path.join(tdir(a.out, t), "fail.json"))]
    signal.signal(signal.SIGTERM, _term)
    running = {}
    plan = []
    first = part_cases(a.part)[0]
    while todo or running:
        for t, (p, fr, fh) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                fh.close()
                del running[t]
                with open(os.path.join(a.out, "log", "pool_%s.jsonl" % a.part), "a") as f2:
                    f2.write(json.dumps(dict(task=t, rc=rc, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
                if rc == 75 or STOP["flag"]:
                    continue
        if STOP["flag"]:
            for t, (p, fr, fh) in running.items():
                p.send_signal(signal.SIGTERM)
            for t, (p, fr, fh) in running.items():
                p.wait()
            return 75
        used = sum(fr for _, fr, _ in running.values())
        for t in list(todo):
            cid = tparse(t)[1]
            fr = min(CARD_FRAC, MEM_MARGIN * float(sc[cid]["peak_bytes"] or 0) / (card * 2 ** 20) + MEM_PAD_MIB / card)
            if len(running) >= NPROC_MAX:
                break
            if used + fr > CARD_FRAC:
                if cid == first:
                    break                                # C0 / the first case is never overtaken
                continue
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr)
            log = os.path.join(a.out, "log", "task_%s.log" % t.replace(":", "_"))
            os.makedirs(os.path.dirname(log), exist_ok=True)
            fh = open(log, "a")
            p = subprocess.Popen([PY, "-B", os.path.abspath(__file__), "child", "--task", t, "--out", a.out], env=env,
                                 stdout=fh, stderr=subprocess.STDOUT, cwd=SI)
            running[t] = (p, fr, fh)
            used += fr
            todo.remove(t)
            plan.append(dict(task=t, frac=fr, utc=time.strftime("%FT%TZ", time.gmtime())))
            wjson(os.path.join(a.out, "log", "packing_%s.json" % a.part), dict(card_mib=card, launched=plan))
        time.sleep(10)
    bad = [t for t in tasks(a.part) if not os.path.isfile(os.path.join(tdir(a.out, t), "end.json"))]
    wjson(os.path.join(a.out, "done", "phase_pool_%s.json" % a.part), dict(ok=not bad, not_finished=bad))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ errors / report (CPU)
def errors(a):
    """rel L2 of every HERM rung against the case's reference (leg h2) at T_EARLY and t 8, + the reference floor
    (8/7)|u_h - u_h2| (RK3 order 3) at the same times; A0 against Johnsen Table 3; B0 / C0: report values"""
    import numpy as np
    rows = []
    for cid in part_cases(a.part):
        fam = P.case(cid)["fam"]
        for tt in sorted({P.T_EARLY[fam], T_END}):
            nm = "state_t%s.npy" % (("%g" % tt).replace(".", "p"))
            pr = os.path.join(tdir(a.out, "ref:%s:h2" % cid), nm)
            ph = os.path.join(tdir(a.out, "ref:%s:h" % cid), nm)
            if not (os.path.isfile(pr) and os.path.isfile(ph)):
                rows.append(dict(case=cid, t=tt, note="reference state missing"))
                continue
            R = np.load(pr)[:5]
            nr = float(np.linalg.norm(R))
            floor = (8.0 / 7.0) * float(np.linalg.norm(np.load(ph)[:5] - R)) / nr
            rows.append(dict(case=cid, t=tt, rung="ref_floor", rel_l2=floor))
            for i in range(4):
                p = os.path.join(tdir(a.out, "herm:%s:%d" % (cid, i)), nm)
                if os.path.isfile(p):
                    rows.append(dict(case=cid, t=tt, rung=i, rel_l2=float(np.linalg.norm(np.load(p)[:5] - R)) / nr,
                                     floor=floor, exit_rule="ON"))
    wjson(os.path.join(a.out, "report", "errors_%s.json" % a.part), rows)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "smoke", "measure", "verify", "child", "pool", "errors"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="2d")
    ap.add_argument("--task", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--resume-test", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(stage=stage, smoke=smoke, measure=measure, verify=verify, child=child, pool=pool,
                errors=errors)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
