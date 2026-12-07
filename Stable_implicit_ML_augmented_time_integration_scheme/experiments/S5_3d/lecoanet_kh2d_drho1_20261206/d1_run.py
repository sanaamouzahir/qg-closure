"""d1_run.py -- ONE locked-HERM run (exit rule ON) of the Lecoanet 2016 density-contrast KH case (drho 1, Fig. 8) at
512 x 1024 (x 5) from t = 0 to t = 8, with the paper's dye, snapshots at t = 0, 2, 4, 6, 8 and the end state.
HERM only (Sanaa 3 Dec / 6 Dec).  ADDITIVE: every numerical piece is an existing, unchanged function:
  case        d1_case.install() (drho 1 in memory) + lk_ctx.make_ctx(512, 2e-5, flux 'smooth') -- the slab context of
              phase V / the sweep (JAX-Fluids residual, mu = nu rho, K = chi rho, upwind-5, sfc smooth flux, x-y MG)
  HERM        lk_valid.herm_scheme(cx) = rhem3 preset g10p + RULES_G7 + the hfa wiring + hermlocked FLAGS_LOCK6 (exit
              rule ON); its options are checked against the production locked-HERM record (lk_valid.HERM_OPTS_SRC, copied
              by the stage phase) and its live lock settings by bn_lock_run.live_settings (both must pass, else rc 2 / 7);
              hermlocked_rec installed (record only) -> production record tables per segment (hl_tables)
  march       integrators/scheme/march3.march(start 'ramp1d'), constant dt = DT_OUT / ceil(DT_OUT smax(u0) / (dx CFL)),
              smax = ctx16.smax_fn (max(c + |u|)), CFL = the coarsest rung of d1_case.CFL_LADDER passing the smoke
              rate guard (smoke phase; RUN/smoke/chosen.json); t = 2, 4, 6, 8 lie on the dt grid
  dye         HERM's state is the 5 flow fields only (its operators, norm, MG and records are 5-field).  The dye rho c and the
              consistency scalar rho c1 (c1 = 1) of lk_dye (the V_4 discretisation, unchanged) are advanced BESIDE HERM,
              on every accepted HERM interval [t_n, t_n+1] (start levels included) by one SSP-RK3 step (lk_valid.make_step's
              Shu-Osher form) whose stage flows are HERM's u_n (t_n), u_n+1 (t_n+1) and the cubic Hermite midpoint
              (u_n + u_n+1)/2 + dt (f_n - f_n+1)/8 (t_n + dt/2), with f_n, f_n+1 = the f values HERM already holds in its
              state S (S['f'] = f(S['u']) exactly).  The dye never feeds back on the flow (passive, as in the paper).
              Extra f evaluations: one f(u) per (re)start only, NOT counted in HERM's cost (recorded separately).
  outputs     every 0.1: a diagnostics row (lk_valid.diag on [u, rho c, rho c1] + acoustic CFL + HERM counters) and a
              checkpoint (lk_valid.save_ckpt); t in d1_case.T_SNAP: lk_valid.save_snap (the V_4 snapshot format, 7 x N x 2N);
              t in d1_case.T_STATE: the full augmented state (7 x N x 2N x 5) state_t<t>.npy
  norm        the scheme norm = Norm(u(0)) (e6_scheme field scales at t = 0) for the whole run, pinned across segments
              (norm_w.npy, sha in meta.json)
  segments    SIGTERM (Slurm USR1 600 s before the limit, or preemption): the march stops, the records of the segment are
              written, exit 75; the job requeues.  A new segment restarts from the LAST CHECKPOINT (a 0.1 grid point) with
              the march's own restart rule (march3 start 'ramp1d' from that state, the rule march3 uses after a halving);
              the steps of the old segment after that checkpoint are discarded from every count (report phase)
Phases (RUN/done/phase_<p>.json, resumable):  stage (CPU) -> smoke (GPU; per CFL rung, coarsest first, SMOKE_STEPS steps
  after the start: s/step, peak, finite, every check, the rate guard; the first passing rung is chosen) -> run (GPU, segments) -> report (CPU).
    <jax py> -B d1_run.py stage|smoke|run|report --out RUN
Exit: 0 ok; 2 refused (options / case / inputs); 3 smoke failed; 4 run failed (non-finite / inadmissible / HERM failed);
7 live lock settings wrong; 75 stopped on TERM (requeue)."""
import argparse
import glob
import hashlib
import json
import math
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
LK = os.path.join(S5, "lecoanet_kh2d")
HLD = os.path.join(S5, "hermlocked")
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
for _d in (HLD, BNV, LK, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import d1_case as C  # noqa: E402
import lk_phys as PH  # noqa: E402
import lk_valid as LV  # noqa: E402

SMOKE_STEPS = 8
STEP_KEYS = ("t", "h", "npass", "passes_step", "substep_fallback", "fallback_reason", "stop", "status", "kind", "q",
             "rate", "nsub", "depth", "start", "n_f", "n_J", "n_H", "n_L", "n_S", "n_S_real", "n_S_cplx", "cost_C",
             "n_rampsteps", "wall_s", "exit_acted", "attempt_skipped")
STOP = {"flag": False}


def _term(*_a):
    STOP["flag"] = True


def say(m):
    print("[d1_run %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


wjson, rjson, sha = LV.wjson, LV.rjson, LV.sha


def done(out, name, rec):
    wjson(os.path.join(out, "done", "phase_%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                                 job=os.environ.get("SLURM_JOB_ID"),
                                                                 tree=os.environ.get("D1_TREE")))


def phase_ok(out, name):
    return bool((rjson(os.path.join(out, "done", "phase_%s.json" % name), {}) or {}).get("ok"))


def hdir(out):
    return os.path.join(out, "herm")


def _jdump(o):
    return json.dumps(o, default=lambda v: (float(v) if hasattr(v, "__float__") else str(v)))


# ------------------------------------------------------------------------------------------------ stage (CPU)
def stage(a):
    res = dict(ok=True, why=[])
    os.makedirs(os.path.join(a.out, "setup"), exist_ok=True)
    case = C.case_json()
    wjson(os.path.join(a.out, "setup", "case.json"), case)
    committed = rjson(C.CASE_FILE)
    same = committed is not None and json.dumps(committed, sort_keys=True) == json.dumps(
        json.loads(json.dumps(case, default=str)), sort_keys=True)
    res["case_equals_committed_file"] = same
    if not same:
        res["ok"] = False
        res["why"].append("case.json differs from the committed %s" % os.path.basename(C.CASE_FILE))
    ho = LV.herm_opts_record(os.environ.get("D1_HERM_OPTS_SRC", LV.HERM_OPTS_SRC))
    if not ho:
        res["ok"] = False
        res["why"].append("no production locked-HERM scheme_options record")
    else:
        wjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), ho)
        res["herm_opts"] = dict(file=ho["file"], sha256=ho["sha256"])
    wjson(os.path.join(a.out, "setup", "setup_table.json"),
          [dict(item=i, paper=p, ours=o, match=m) for i, p, o, m in C.table()])
    wjson(os.path.join(a.out, "checks", "stage.json"), res)
    say("stage %s %s" % ("OK" if res["ok"] else "REFUSED", res["why"]))
    if res["ok"]:
        done(a.out, "stage", dict(ok=True))
    return 0 if res["ok"] else 2


# ------------------------------------------------------------------------------------------------ the dye beside HERM
class Dye(object):
    """[rho c, rho c1] advanced on HERM's accepted intervals (module header); q has shape (2, nx, ny, nz)"""

    def __init__(self, jax, jnp, D, dx, nu_dye):
        self.fd = jax.jit(lambda u, q: jnp.stack([D.rhs(jnp, u, q[i], dx, nu_dye) for i in range(q.shape[0])]))
        self.mid = jax.jit(lambda u0, u1, f0, f1, h: 0.5 * (u0 + u1) + (h / 8.0) * (f0 - f1))
        self.s1 = jax.jit(lambda q, F, h: q + h * F)
        self.s2 = jax.jit(lambda q, q1, F, h: 0.75 * q + 0.25 * (q1 + h * F))
        self.s3 = jax.jit(lambda q, q2, F, h: q / 3.0 + (2.0 / 3.0) * (q2 + h * F))

    def step(self, q, u0, f0, u1, f1, h):
        um = self.mid(u0, u1, f0, f1, h)
        q1 = self.s1(q, self.fd(u0, q), h)
        q2 = self.s2(q, q1, self.fd(u1, q1), h)
        return self.s3(q, q2, self.fd(um, q2), h)


# ------------------------------------------------------------------------------------------------ the HERM child
def scheme_checked(a, cx):
    """locked HERM (lk_valid.herm_scheme) + the production-options check + the live lock settings + the recorder"""
    from integrators.scheme import hermlocked_rec as HR
    from integrators.rhs import jaxfluids_heat as JH
    import bn_lock_run as B
    sch, prob = LV.herm_scheme(cx)
    want = (rjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), {}) or {}).get("scheme_options")
    if os.environ.get("D1_TEST_NO_OPTS"):                     # laptop tests only (no production record there)
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("d1_run: D1_TEST_NO_OPTS is a laptop-test switch; refused inside Slurm")
        want = None
    elif not want:
        raise SystemExit("d1_run: no production options record in RUN/inputs (stage phase)")
    diff = LV.opts_diff(dict(sch.o), want) if want else None
    live = B.live_settings(sch)
    HR.install(sch, maxit=int(JH.SOLVE_MAXIT))
    return sch, prob, diff, live


def build(a, d, smoke, cfl):
    """(cx, U, t, k, meta, resumed): from the checkpoint when one exists (not smoke), else from u(0)"""
    import numpy as np
    import jax.numpy as jnp
    import lk_ctx as LC
    C.install()
    meta = rjson(os.path.join(d, "meta.json"))
    ck = rjson(os.path.join(d, "ckpt.json"))
    if ck and meta and not smoke:
        p = os.path.join(d, "ckpt.npy")
        if sha(p) != ck["sha256"]:
            raise SystemExit("d1_run: checkpoint sha mismatch in %s" % d)
        U0 = np.load(p)
        cx = LC.make_ctx(C.N, C.CHI, u=jnp.asarray(U0[:5]), t=float(ck["t"]), h=float(meta["h"]), flux="smooth",
                         flux_d=float(meta["flux_d"]))
        pw = os.path.join(d, "norm_w.npy")                # the run's norm = Norm(u(0)) for the WHOLE run (the
        if sha(pw) != meta["norm_w_sha256"]:              # production rule: weights fixed at the run's start), never
            raise SystemExit("d1_run: norm weights sha mismatch")   # the resume state's own scales
        cx.norm_weights = jnp.asarray(np.load(pw))
        return cx, jnp.asarray(U0), float(ck["t"]), int(ck["k"]), meta, True
    cx = LC.make_ctx(C.N, C.CHI, flux="smooth")
    os.makedirs(d, exist_ok=True)
    pw = os.path.join(d, "norm_w.npy")
    np.save(pw, np.asarray(cx.norm_weights))
    import ctx16
    smax0 = float(ctx16.smax_fn(cx)(cx.S.u))
    dxm = min(float(x) for x in cx.ops.sc.dx)
    n_out = int(math.ceil(C.DT_OUT * smax0 / (dxm * cfl)))
    dt = C.DT_OUT / n_out
    u = cx.S.u
    N = C.N
    c0 = PH.dye_ic(np, (np.arange(2 * N) + 0.5) / N)[None, :, None] * np.ones(u.shape[1:])
    U = jnp.concatenate([u, (u[0] * jnp.asarray(c0))[None], u[0][None]], axis=0)
    xs = (np.arange(N) + 0.5) / N
    ys = (np.arange(2 * N) + 0.5) / N
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ind = C.ic_independent(np, X, Y)
    Un = np.asarray(U)
    rho = Un[0]
    got = dict(rho=rho, vx=Un[1] / rho, vy=Un[2] / rho, p=(PH.PAPER["gamma"] - 1.0) * (
        Un[4] - 0.5 * (Un[1] ** 2 + Un[2] ** 2 + Un[3] ** 2) / rho), c=Un[5] / rho)
    ic_ind = {k: float(np.max(np.abs(got[k] - ind[k][:, :, None]))) for k in ind}
    meta = dict(case=C.LABEL, N=N, chi=C.CHI, nu=PH.NU, nu_dye=PH.NU_DYE, drho=PH.PAPER["drho"], h=float(cx.S.h_rk3),
                h_repr=repr(float(cx.S.h_rk3)), lambda_max=cx.lambda_max, flux_d=float(cx.flux_d),
                flux_d_repr=repr(float(cx.flux_d)), smax0=smax0, dx_min=dxm, cfl_target=cfl, n_per_out=n_out,
                dt=dt, dt_repr=repr(dt), norm_w_sha256=sha(pw),
                norm_w=[float(x) for x in np.asarray(cx.norm_weights).ravel()], acoustic_cfl0=smax0 * dt / dxm, dt_over_h_rk3=dt / float(cx.S.h_rk3),
                n_steps=int(round(C.T_END / dt)), t_end=C.T_END, t_snap=list(C.T_SNAP), t_state=list(C.T_STATE),
                ic_check_lk=LC.ic_check(cx, np), ic_check_independent=ic_ind, info=cx.info,
                dt_rule="dt = DT_OUT / ceil(DT_OUT smax(u0) / (min dx CFL)), DT_OUT %g, CFL %g" % (C.DT_OUT, cfl))
    return cx, U, 0.0, 0, meta, False


def child(a, smoke=False, cfl=None):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import lk_ctx as LC
    LC.enable_x64()
    import lk_dye as D
    from integrators.scheme import march3
    signal.signal(signal.SIGTERM, _term)
    d = hdir(a.out) if not smoke else os.path.join(a.out, "smoke", "cfl_%g" % cfl)
    if cfl is None:
        cfl = float((rjson(os.path.join(a.out, "smoke", "chosen.json"), {}) or {}).get("cfl") or 0) or None
        if cfl is None:
            raise SystemExit("d1_run: no chosen CFL (RUN/smoke/chosen.json): run the smoke phase first")
    os.makedirs(d, exist_ok=True)
    if not smoke and os.path.isfile(os.path.join(d, "end.json")):
        return 0
    w_build = time.time()
    cx, U, t0, k0, meta, resumed = build(a, d, smoke, cfl)
    cx.info["name"] = "Lecoanet 2016 KH (Re 1e5, drho 1), chi %r" % float(C.CHI)
    if not resumed:
        bad = {k: v for k, v in meta["ic_check_independent"].items() if not v <= 1e-12}
        if bad:
            wjson(os.path.join(d, "fail.json"), dict(why="initial condition differs from the paper's formulas",
                                                     bad=bad))
            return 2
        if not smoke:
            wjson(os.path.join(d, "meta.json"), meta)
    sch, prob, diff, live = scheme_checked(a, cx)
    if diff:
        wjson(os.path.join(d, "fail.json"), dict(why="scheme options differ from the production locked-HERM record",
                                                 diff=diff))
        say("REFUSED: options differ %s" % diff)
        return 2
    if not live.get("ok"):
        wjson(os.path.join(d, "fail.json"), dict(why="live lock settings wrong (exit rule ON expected)", live=live))
        return 7
    dt, n_out = float(meta["dt"]), int(meta["n_per_out"])
    dx = cx.ops.sc.dx
    dxm = min(float(x) for x in dx)
    import ctx16
    smax = ctx16.smax_fn(cx)
    dye = Dye(jax, jnp, D, dx, PH.NU_DYE)
    segs = sorted(glob.glob(os.path.join(d, "seg_*")))
    seg = os.path.join(d, "seg_%02d" % len(segs)) if not smoke else os.path.join(d, "seg_smoke")
    os.makedirs(seg, exist_ok=True)
    wjson(os.path.join(seg, "start.json"), dict(t0=t0, k0=k0, resumed=resumed, job=os.environ.get("SLURM_JOB_ID"),
                                                restart=os.environ.get("SLURM_RESTART_COUNT"), live=live,
                                                options_diff=diff, build_wall_s=time.time() - w_build,
                                                utc=time.strftime("%FT%TZ", time.gmtime())))
    steps_f = open(os.path.join(seg, "steps.jsonl"), "a")
    series = os.path.join(d, "series.jsonl")
    box = dict(q=U[5:], u=U[:5], f=None, t=t0, extra_f=0, last_ck=t0, n_steps=0, w0=time.time(), cnt=dict(n_f=0,
               n_J=0, n_L=0, n_S=0, cost_C=0.0, passes=0))
    if not smoke and not resumed:
        LV.save_snap(np, d, 0.0, U)
        with open(series, "a") as fh:
            fh.write(_jdump(dict(t=0.0, k=0, wall=0.0, acfl=float(smax(U[:5])) * dt / dxm,
                                 **LV.diag(np, jnp, U, dx, 7))) + "\n")
        LV.save_ckpt(np, d, U, 0.0, 0, dict(at="start"))

    def outputs(t, Ufn):
        kk = int(round(t / dt))
        if smoke or kk % n_out:
            return
        Uf = Ufn()
        r = dict(t=t, k=kk, wall=time.time() - box["w0"], acfl=float(smax(Uf[:5])) * dt / dxm, seg=os.path.basename(seg),
                 **dict(box["cnt"]), **LV.diag(np, jnp, Uf, dx, 7))
        with open(series, "a") as fh:
            fh.write(_jdump(r) + "\n")
        if not r["admissible"]:
            raise RuntimeError("inadmissible state at t %.4f: %s" % (t, r))
        for ts in C.T_SNAP:
            if abs(t - ts) < 0.5 * dt:
                LV.save_snap(np, d, ts, Uf)
        for ts in C.T_STATE:
            if abs(t - ts) < 0.5 * dt:
                p = os.path.join(d, LV.snap_name(ts).replace("snap_", "state_").replace(".npz", ".npy"))
                tmp = p + ".tmp.%d.npy" % os.getpid()
                np.save(tmp, np.asarray(Uf))
                os.replace(tmp, p)
        LV.save_ckpt(np, d, Uf, kk * dt, kk, dict(at="grid", seg=os.path.basename(seg)))
        box["last_ck"] = kk * dt

    def advance(u1, f1, t1):
        h = t1 - box["t"]
        box["q"] = dye.step(box["q"], box["u"], box["f"], u1, f1, h)
        box["u"], box["f"], box["t"] = u1, f1, t1
        outputs(t1, lambda: jnp.concatenate([box["u"], box["q"]], axis=0))

    def log_rec(r):
        steps_f.write(_jdump({k: r.get(k) for k in STEP_KEYS}) + "\n")
        for k in ("n_f", "n_J", "n_L", "n_S", "cost_C"):
            box["cnt"][k] += float(r.get(k) or 0)
        box["cnt"]["passes"] += int(r.get("npass") or 0)

    def on_start(S, srecs):
        if STOP["flag"]:
            raise KeyboardInterrupt("TERM")
        for r_ in srecs:
            log_rec(r_)
        if abs(box["t"] - (S["t"] - 3.0 * dt)) > 1e-9 * max(1.0, abs(S["t"])):
            raise RuntimeError("dye clock %.12g != start t %.12g" % (box["t"], S["t"] - 3.0 * dt))
        box["f"] = cx.ops._f(box["u"])                     # f(u) at the (re)start state: the one extra f (uncounted)
        box["extra_f"] += 1
        advance(S["uq"], S["fq"], S["t"] - 2.0 * dt)
        advance(S["um"], S["fm"], S["t"] - dt)
        advance(S["u"], S["f"], S["t"])

    def on_step(S, rec, u_prev):
        log_rec(rec)
        box["n_steps"] += 1
        advance(S["u"], S["f"], float(S["t"]))
        if STOP["flag"]:
            raise KeyboardInterrupt("TERM")

    t_end = C.T_END if not smoke else t0 + (3 + SMOKE_STEPS) * dt
    status, res, err = "running", None, None
    w0 = time.time()
    try:
        res = march3.march(sch, U[:5], t0, dt, t_end, start="ramp1d", on_start=on_start, on_step=on_step)
        status = res["status"]
    except KeyboardInterrupt:
        status = "term"
    except RuntimeError as ex:
        status, err = "failed", str(ex)
    jax.block_until_ready(box["q"])
    wall = time.time() - w0
    steps_f.close()
    rec_ok = write_records(sch, seg, status)
    end = dict(status=status, err=err, t_reached=box["t"], t_last_ckpt=box["last_ck"], n_steps=box["n_steps"],
               extra_f=box["extra_f"], wall_s=wall, counters=box["cnt"], records_written=rec_ok,
               fail_reason=(res or {}).get("fail_reason"), halvings=(res or {}).get("halvings"),
               utc=time.strftime("%FT%TZ", time.gmtime()))
    wjson(os.path.join(seg, "end.json"), end)
    if smoke:
        pk = LV.peak_bytes()
        ws = [float(json.loads(x).get("wall_s") or 0) for x in open(os.path.join(seg, "steps.jsonl"))]
        card = LV.card_mib()
        rec = dict(status=status, err=err, n_steps=box["n_steps"], wall_s=wall, step_walls=ws,
                   s_per_step=(sorted(ws[-SMOKE_STEPS + 1:])[len(ws[-SMOKE_STEPS + 1:]) // 2] if len(ws) >= 3 else None),
                   passes=[json.loads(x).get("npass") for x in open(os.path.join(seg, "steps.jsonl"))],
                   peak_bytes=pk, card_mib=card, fits=bool(pk is None or 2.0 * pk + 2 ** 30 <= 0.9 * card * 2 ** 20),
                   finite=bool(jnp.all(jnp.isfinite(box["q"]))) and bool(jnp.all(jnp.isfinite(box["u"]))),
                   meta={k: meta[k] for k in ("h", "dt", "n_per_out", "n_steps", "acoustic_cfl0", "dt_over_h_rk3",
                                              "smax0", "flux_d", "lambda_max", "ic_check_independent", "ic_check_lk")},
                   live=live, options_diff=diff, records_written=rec_ok, extra_f=box["extra_f"])
        rec["est_wall_h_alone"] = (rec["s_per_step"] or 0) * meta["n_steps"] / 3600.0
        rec["cfl"] = cfl
        rec["guard"] = guard(seg)
        rec["ok"] = bool(status == "ok" and rec["finite"] and rec["fits"] and rec_ok and not diff and live.get("ok"))
        wjson(os.path.join(d, "smoke.json"), rec)
        return 0 if rec["ok"] else 3
    if status == "term":
        say("TERM -> segment %s stopped at t %.4f (last checkpoint %.4f); requeue" % (seg, box["t"], box["last_ck"]))
        return 75
    if status != "ok":
        wjson(os.path.join(d, "fail.json"), end)
        return 4
    final = jnp.concatenate([box["u"], box["q"]], axis=0)
    LV.save_ckpt(np, d, final, box["t"], int(round(box["t"] / dt)), dict(at="end"))
    wjson(os.path.join(d, "end.json"), dict(end, rc=0))
    return 0


def guard(seg):
    """the 2-D lane's smoke rate guard on this rung (d1_case header): from the segment's hermlocked_rec steps.csv
    (full-step attempts after the start: outcome, q_stop = the rate at the deciding pass)"""
    import csv
    import statistics
    p = os.path.join(seg, "hl_records", "steps.csv")
    if not os.path.isfile(p):
        return dict(ok=False, why="no steps.csv")
    rows = list(csv.DictReader(open(p)))
    q = [float(r["q_stop"]) for r in rows if r.get("q_stop") not in (None, "", "nan")]
    acc = sum(1 for r in rows if r.get("outcome") != "fallback")
    med = statistics.median(q) if q else None
    fired = []
    if med is None or med > C.GUARD_RATE:
        fired.append("median rate %s > %g" % (med, C.GUARD_RATE))
    if not rows or acc / float(len(rows)) < C.GUARD_ACC:
        fired.append("full accepted %d / %d < %g" % (acc, len(rows), C.GUARD_ACC))
    return dict(ok=not fired, fired=fired, n_attempts=len(rows), n_full_accepted=acc, median_rate=med, rates=q,
                outcomes=[r.get("outcome") for r in rows], passes=[r.get("passes") for r in rows])


def smoke_ladder(a):
    """each CFL rung of d1_case.CFL_LADDER, coarsest first, until one passes every check AND the rate guard"""
    res = []
    for cfl in C.CFL_LADDER:
        import subprocess                                 # each rung in its own process (fresh context / jit caches)
        rc = subprocess.call([sys.executable, "-B", os.path.abspath(__file__), "smoke1", "--cfl", repr(cfl), "--out",
                              a.out])
        r = rjson(os.path.join(a.out, "smoke", "cfl_%g" % cfl, "smoke.json"), {}) or {}
        res.append(dict(cfl=cfl, rc=rc, ok=r.get("ok"), guard=r.get("guard"), s_per_step=r.get("s_per_step"),
                        est_wall_h_alone=r.get("est_wall_h_alone"), dt=(r.get("meta") or {}).get("dt")))
        say("smoke CFL %g: rc %s ok %s guard %s" % (cfl, rc, r.get("ok"), (r.get("guard") or {}).get("fired")))
        if rc != 0 or not r.get("ok"):
            wjson(os.path.join(a.out, "smoke", "ladder.json"), dict(rungs=res, chosen=None, why="a check failed"))
            return 3
        if (r.get("guard") or {}).get("ok"):
            wjson(os.path.join(a.out, "smoke", "chosen.json"), dict(cfl=cfl, dt=r["meta"]["dt"], smoke=r,
                                                                     rule="coarsest rung of %s passing the rate guard "
                                                                          "(median q <= %g and full accepted >= %g)"
                                                                          % (C.CFL_LADDER, C.GUARD_RATE, C.GUARD_ACC)))
            wjson(os.path.join(a.out, "smoke", "ladder.json"), dict(rungs=res, chosen=cfl))
            return 0
    wjson(os.path.join(a.out, "smoke", "ladder.json"), dict(rungs=res, chosen=None, why="no rung passed the guard"))
    return 3


def write_records(sch, seg, status):
    """the hermlocked_rec tables of this segment (unpriced; hl_tables / section9 formats), + the raw export"""
    try:
        import hl_tables as T
        hd = os.path.join(seg, "hl_records")
        os.makedirs(hd, exist_ok=True)
        meta = dict(run="%s_%s" % (C.LABEL, os.path.basename(seg)), counted_steps=None,
                    run_fields=dict(case_code=C.LABEL, dimension="2d slab", grid="512x1024x5", arm="herm_lock6",
                                    exit_rule="on", status=status))
        with open(os.path.join(hd, "hl_rec.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(meta=meta, rec=T.export(sch.hl_rec)), fh, default=str)
        T.write(hd, T.build(sch.hl_rec, meta, None), extra_json=dict(status=status, priced="no"))
        return True
    except Exception as ex:  # noqa: BLE001  (the records are kept as raw steps.jsonl; recorded, never fatal)
        with open(os.path.join(seg, "records_error.txt"), "w") as fh:
            fh.write("%s: %s\n" % (type(ex).__name__, ex))
        return False


# ------------------------------------------------------------------------------------------------ report (CPU)
def report(a):
    """counts over the kept steps: in each segment the steps up to its last checkpoint (the next segment redoes the
    rest); the final segment entirely"""
    d = hdir(a.out)
    segs = sorted(glob.glob(os.path.join(d, "seg_*")))
    rows, segrec = [], []
    for i, s in enumerate(segs):
        e = rjson(os.path.join(s, "end.json"), {}) or {}
        st = rjson(os.path.join(s, "start.json"), {}) or {}
        last = i == len(segs) - 1
        cut = None if last else float(e.get("t_last_ckpt", st.get("t0", 0.0)))
        kept = []
        for x in open(os.path.join(s, "steps.jsonl")):
            r = json.loads(x)
            if cut is None or float(r.get("t") or 0.0) <= cut + 1e-12:
                kept.append(r)
        rows += kept
        segrec.append(dict(seg=os.path.basename(s), t0=st.get("t0"), status=e.get("status"), t_reached=e.get("t_reached"),
                           t_cut=cut, wall_s=e.get("wall_s"), build_wall_s=st.get("build_wall_s"), n_rows=len(kept),
                           job=st.get("job"), restart=st.get("restart"), extra_f=e.get("extra_f")))
    full = [r for r in rows if r.get("kind") not in ("start_ramp1d",) and r.get("start") is None]
    tot = {k: sum(float(r.get(k) or 0) for r in rows) for k in ("n_f", "n_J", "n_L", "n_S", "cost_C", "npass")}
    out = dict(case=C.LABEL, exit_rule="ON", n_records=len(rows), n_steps=len(full),
               n_fallback=sum(1 for r in full if r.get("substep_fallback")),
               n_full_accepted=sum(1 for r in full if not r.get("substep_fallback")),
               passes_per_step=(tot["npass"] / len(full)) if full else None, totals=tot, segments=segrec,
               wall_total_s=sum(float(s.get("wall_s") or 0) + float(s.get("build_wall_s") or 0) for s in segrec),
               end=rjson(os.path.join(d, "end.json")), snaps=sorted(os.path.basename(p) for p in
                                                                   glob.glob(os.path.join(d, "snap_t*.npz"))),
               states=sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "state_t*.npy"))),
               note="full accepted / fallback and pieces accepted / rejected per segment: seg_*/hl_records/*.csv "
                    "(steps after each segment's last checkpoint are redone by the next segment)")
    wjson(os.path.join(a.out, "report", "report.json"), out)
    done(a.out, "report", dict(ok=bool(out["end"])))
    say("report: %s" % {k: out[k] for k in ("n_steps", "n_full_accepted", "n_fallback", "passes_per_step")})
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "smoke", "smoke1", "run", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfl", type=float, default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.phase == "stage":
        return stage(a)
    if a.phase == "smoke":
        rc = smoke_ladder(a)
        if rc == 0:
            done(a.out, "smoke", dict(ok=True))
        return rc
    if a.phase == "smoke1":
        return child(a, smoke=True, cfl=a.cfl)
    if a.phase == "run":
        rc = child(a)
        if rc == 0:
            done(a.out, "run", dict(ok=True))
        return rc
    return report(a)


if __name__ == "__main__":
    sys.exit(main())
