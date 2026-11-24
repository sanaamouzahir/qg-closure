"""lk_valid.py -- PHASE V, the hard gate (Sanaa's binding order + rulings 1-4, 23 Nov): the code is validated by
reproducing the paper's own values at the paper's exact parameters BEFORE any sweep.  ONE ORCD GPU job (lk_v.slurm,
mit_normal_gpu, one L40S, requeue + resume); the reference data are fetched / reduced first by lk_dl.slurm (CPU).
The case: Lecoanet et al. 2016, Re 1e5, drho 0, nu = chi = nu_dye = 2e-5, mu = nu rho, K = chi rho (lk_phys, lk_patch),
on the slab N x 2N x 5 with the x-y multigrid; the f is the sweep's own (sfc smooth Rusanov flux, d = 0.1 x mean sound
speed at u(0); upwind-5; the KH numerical setup) -- the code the sweep will run is the code validated here.
Tasks (each a child process; packed on the card by the measured smoke peaks, <= 0.9 of the card, <= 9 processes):
  rk3_s_<N>   N = 256, 512 (t 0 -> 8; rulings 23 Nov evening: validation at 512, no 1024): SSP-RK3
              (integrators/baseline/rk3, stage by stage) on [u, rho c, rho c1] (the dye and a consistency scalar c1 = 1,
              lk_dye), dt = Dt_out / ceil(Dt_out / h), h = 0.9 sqrt(3) / |lambda_max| at u(0) (Dt_out = 0.1, so 2, 4, 6,
              8 are hit exactly); every 2000 steps |lambda_max| is re-measured and dt lambda / sqrt(3) recorded (> 1: the
              task STOPS, recorded; dt is never changed silently); checkpoints every 15 min + at each output + on TERM
  rk3_h_<N>   N = 256, 512: the same with the STOCK HLLC flux (diagnostic only: attributes a P1 miss to the smooth flux)
  (no HERM in V: Sanaa 23 Nov late.  The HERM child is kept for later use, never scheduled by V: herma_<N> / hermb_<N>
              (LK_HERM_TASKS=1 only) = locked HERM at the RK3 step / at h_RK3 / 4.  Locked HERM =
              hermlocked FLAGS_LOCK6 on rhem3 preset g10p with the production options (RULES_G7 + the hfa wiring
              warm_start off / fallback halves / substep_net off), sch.o checked against a production locked-HERM run
              record (HERM_OPTS_SRC), march3 start 'ramp1d'.  An interrupted HERM task reruns from t = 0 (recorded)
Phases (RUN/done/phase_<p>.json):  stage (CPU) -> smoke (GPU, each task kind alone, 5 steps: peak, s/step, finite) ->
  runs (GPU pool) -> compare (CPU: P1-P4 + H, the verdict RUN/V_VERDICT.json, the deliverable) ; dry (laptop: plan, counts)
    python -B lk_valid.py stage|smoke|runs|compare|dry --out RUN       <jax py> -B lk_valid.py child --task T --out RUN
Exit: 0 ok (compare: V PASSED); 2 refused; 3 smoke failed; 5 V FAILED (the sweep must not run)."""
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
sys.path.insert(0, HERE)
import lk_phys as PH  # noqa: E402

PY = sys.executable
DT_OUT = 0.1
LAM_EVERY = 2000
CKPT_S = 900.0
NPROC_MAX = 9
CARD_FRAC = 0.9
MEM_MARGIN = 1.3                     # (kept: the smoke's own 'fits' record of a task alone)
HEADROOM = 2.0                       # job 30371171 (V_3): at 1.3 x peak + 512 MiB every run died in jit_norm (BFC growth
EXTRA_MIB = 1024.0                   # requests of 1.2-4.7 GiB on top of a 2.0 / 7.6 GB peak); now 2 x peak + 1 GiB


def frac_of(peak_bytes, card_mib):
    """the per-process XLA memory fraction from the smoke's measured peak: (HEADROOM x peak + EXTRA_MIB) / card, at most
    CARD_FRAC; the pool then packs sum(frac) <= CARD_FRAC (a task that does not fit waits for the card to free)"""
    need_mib = HEADROOM * float(peak_bytes or 0) / 2 ** 20 + EXTRA_MIB
    return min(CARD_FRAC, need_mib / float(card_mib))


def fits_alone(peak_bytes, card_mib):
    return peak_bytes is None or HEADROOM * float(peak_bytes) / 2 ** 20 + EXTRA_MIB <= CARD_FRAC * float(card_mib)
SMOKE_STEPS = 5
HERM_OPTS_SRC = "/orcd/scratch/orcd/010/sanaamz/inloop1/khk6_1/runs/herm_lock6/KHk0p048_64/N0160/plain"
SWEEP10_MANIFEST = "/orcd/scratch/orcd/010/sanaamz/hermlocked3d/sweep10/CODE_SHA256_hl.txt"
LOCK_FILES = ("integrators/scheme/hermlocked.py", "integrators/scheme/rhem3.py", "integrators/scheme/rhem2.py",
              "integrators/scheme/march3.py", "integrators/rhs/jaxfluids_heat.py", "integrators/tools/ledger3d.py")
CODE_FILES = ("lk_phys.py", "lk_mg.py", "lk_patch.py", "lk_ctx.py", "lk_dye.py", "lk_ref.py", "lk_valid.py")


def _scale():
    """laptop tests only (env LK_TEST_SCALE = k): every grid N -> N / k; refused inside a Slurm job"""
    k = int(os.environ.get("LK_TEST_SCALE", "1") or 1)
    if k != 1 and os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("lk_valid: LK_TEST_SCALE is a laptop-test switch; refused inside Slurm")
    return k


def _test_times():
    """laptop tests only: LK_TEST_TOUT = 'a,b' replaces the output / criteria times, the task ends are capped at the
    last one; refused inside a Slurm job"""
    v = os.environ.get("LK_TEST_TOUT")
    if v and os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("lk_valid: LK_TEST_TOUT is a laptop-test switch; refused inside Slurm")
    return tuple(float(x) for x in v.split(",")) if v else None


def t_out():
    return _test_times() or PH.T_OUT


def crit_times(times):
    tt = _test_times()
    return tt if tt else times


def tasks():
    k = _scale()
    tt = _test_times()
    out = []
    for t in _tasks():
        if k != 1:
            t = dict(t, N=t["N"] // k, id=t["id"].rsplit("_", 1)[0] + "_%d" % (t["N"] // k))
        if tt:
            t = dict(t, t_end=min(t["t_end"], max(tt)))
        out.append(t)
    return out


def _tasks():
    T = []
    for N in PH.GRIDS_V:
        T.append(dict(id="rk3_s_%d" % N, kind="rk3", flux="smooth", N=N, t_end=PH.T_END_V[N], dye=True))
    for N in PH.GRIDS_V:
        T.append(dict(id="rk3_h_%d" % N, kind="rk3", flux="hllc", N=N, t_end=8.0, dye=True, diagnostic=True))
    return T                                 # Sanaa 23 Nov (late): no HERM task in V (herm_tasks: later use only)


def herm_tasks():
    """NOT scheduled by V (ruling): locked HERM at the RK3 step (sub 1) and at h_RK3 / 4 (sub 4), kept for later use;
    child --task accepts them only with LK_HERM_TASKS=1"""
    T = []
    for N in PH.GRIDS_V:
        T.append(dict(id="herma_%d" % N, kind="herm", flux="smooth", N=N, t_end=PH.T_END_HERM_V, dye=False, sub=1))
        T.append(dict(id="hermb_%d" % N, kind="herm", flux="smooth", N=N, t_end=PH.T_END_HERM_V, dye=False, sub=4))
    return T


def task_of(tid):
    extra = herm_tasks() if os.environ.get("LK_HERM_TASKS") == "1" else []
    t = [x for x in tasks() + extra if x["id"] == tid]
    if not t:
        raise SystemExit("lk_valid: unknown task %s" % tid)
    return t[0]


def say(m):
    print("[lk_valid %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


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


def done(out, name, rec):
    wjson(os.path.join(out, "done", "phase_%s.json" % name), dict(rec, utc=time.strftime("%FT%TZ", time.gmtime()),
                                                                 job=os.environ.get("SLURM_JOB_ID"),
                                                                 tree=os.environ.get("LK_TREE")))


def phase_ok(out, name):
    return bool((rjson(os.path.join(out, "done", "phase_%s.json" % name), {}) or {}).get("ok"))


def tdir(out, tid):
    return os.path.join(out, "runs", tid)


# ------------------------------------------------------------------------------------------------ stage (CPU)
def herm_opts_record(src=HERM_OPTS_SRC):
    """the scheme_options of one production locked-HERM run (row.json / summary.json of a khk6_1 run)"""
    for f in ("row.json", "summary.json"):
        r = rjson(os.path.join(src, f), {}) or {}
        o = r.get("scheme_options") or (r.get("row") or {}).get("scheme_options")
        if o:
            return dict(file=os.path.join(src, f), sha256=sha(os.path.join(src, f)), scheme_options=o)
    return None


def reference(out):
    """the paper's reference for this RUN: RUN/ref/D2048_dye_N256_N512.npz.  Absent -> reduced HERE (compute node,
    offline) from main's local copies of the Zenodo files (env LK_ZENODO_DIR), each md5-checked against
    lk_refdata.REF_MD5, with the independent direct-grid check (lk_refreduce); the npz sha256, the entropy values and
    the checks are logged ONCE in RUN/checks/refdata.json and every later segment re-checks the npz against that pin"""
    import lk_refdata as RD
    log = os.path.join(out, "checks", "refdata.json")
    pin = (rjson(log, {}) or {}).get("sha256")
    if os.environ.get("LK_TEST_REFDATA"):
        return RD.check()
    c = RD.check(pin)
    if c["ok"]:
        return dict(c, reduced_now=False)
    if pin:                                         # a logged pin and a changed / missing file: refuse, never redo
        return dict(c, ok=False, why="the reference npz changed or vanished after its sha was logged (%s)" % log)
    zdir = os.environ.get("LK_ZENODO_DIR")
    if not zdir or not os.path.isdir(zdir):
        return dict(ok=False, why="LK_ZENODO_DIR not set / not a folder (%r): main's local copies of the Zenodo "
                                  "files are needed once" % zdir)
    import lk_refreduce as RR
    rec = RR.reduce_local(zdir, os.environ["LK_REFDATA_DIR"], RD.REF_MD5)
    c = RD.check()
    out_rec = dict(c, reduced_now=True, zenodo_dir=zdir, md5=rec.get("md5"),
                   direct_checks={t: v["grids"] for t, v in rec.get("times", {}).items()}, direct_tol=RR.DIRECT_TOL,
                   S=rec.get("S"), source="Zenodo 5803759 5_2048_1_<t>.h5 (Lecoanet et al. 2016), local copies")
    if c["ok"]:
        wjson(log, dict(out_rec, utc=time.strftime("%FT%TZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID")))
    return out_rec


def stage(a):
    out = a.out
    res = dict(ok=True, why=[])
    res["reference"] = reference(out)          # GIVEN to the job (main's local Zenodo copies), never downloaded
    if not res["reference"]["ok"]:
        res["why"].append("reference not available: %s" % {k: v for k, v in res["reference"].items() if k != "S"})
    man = os.environ.get("LK_SWEEP10_MANIFEST", SWEEP10_MANIFEST)
    rows = {}
    if os.path.isfile(man):
        for ln in open(man):
            if ln.strip():
                h, f = ln.split(None, 1)
                rows[f.strip().lstrip("*")] = h
    lk = {f: (sha(os.path.join(SI, f)), rows.get(f)) for f in LOCK_FILES}
    res["lock_code"] = {f: dict(here=h, sweep10=w, ok=(h == w)) for f, (h, w) in lk.items()}
    if not rows or not all(h == w for h, w in lk.values()):
        res["why"].append("locked code differs from sweep10's manifest (%s)" % man)
    import lk_mg
    x3 = sha(os.path.join(lk_mg.X3D, "x3_heatpc.py"))
    res["x3_heatpc"] = dict(sha256=x3, ok=(x3 == lk_mg.X3_SHA))
    if x3 != lk_mg.X3_SHA:
        res["why"].append("x3_heatpc.py sha changed")
    ho = herm_opts_record(os.environ.get("LK_HERM_OPTS_SRC", HERM_OPTS_SRC))
    if ho is None:
        res["why"].append("no production locked-HERM scheme_options record under %s" % HERM_OPTS_SRC)
    else:
        wjson(os.path.join(out, "inputs", "herm_scheme_options.json"), ho)
        res["herm_opts"] = dict(file=ho["file"], sha256=ho["sha256"])
    res["code"] = {f: sha(os.path.join(HERE, f)) for f in CODE_FILES}
    res["ok"] = not res["why"]
    res["tasks"] = tasks()
    res["pass_criteria"] = PH.PASS
    res["fig3"] = PH.FIG3
    wjson(os.path.join(out, "checks", "stage.json"), res)
    say("stage %s %s" % ("OK" if res["ok"] else "REFUSED", res["why"]))
    if res["ok"]:
        done(out, "stage", dict(ok=True))
    return 0 if res["ok"] else 2


# ------------------------------------------------------------------------------------------------ child (GPU)
STOP = {"flag": False}


def _term(*_a):
    STOP["flag"] = True


def peak_bytes():
    try:
        import jax
        return int((jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use") or 0)
    except Exception:  # noqa: BLE001
        return None


def diag(np, jnp, U, dx, nfields):
    """scalars of the augmented state (device-side reductions): S, dye mass, consistency, z uniformity, positivity"""
    rho = U[0]
    vx, vy, vz = U[1] / rho, U[2] / rho, U[3] / rho
    p = (PH.PAPER["gamma"] - 1.0) * (U[4] - 0.5 * rho * (vx * vx + vy * vy + vz * vz))
    dA = dx[0] * dx[1]
    out = dict(rho_min=float(jnp.min(rho)), p_min=float(jnp.min(p)),
               mach_max=float(jnp.max(jnp.sqrt(vx * vx + vy * vy + vz * vz) / jnp.sqrt(PH.PAPER["gamma"] * p / rho))),
               ke=float(jnp.sum(0.5 * rho[:, :, 0] * (vx[:, :, 0] ** 2 + vy[:, :, 0] ** 2)) * dA),
               z_uniform=float(jnp.max(jnp.abs(U[:5] - U[:5, :, :, :1]))), vz_max=float(jnp.max(jnp.abs(vz))),
               mass=float(jnp.sum(rho[:, :, 0]) * dA))
    if nfields > 5:
        c = U[5] / rho
        cc = jnp.where(c > 0.0, c, 1.0)
        out.update(S=float(jnp.sum((rho * jnp.where(c > 0.0, -cc * jnp.log(cc), 0.0))[:, :, 0]) * dA),
                   dye_mass=float(jnp.sum(U[5][:, :, 0]) * dA), c_min=float(jnp.min(c)), c_max=float(jnp.max(c)),
                   consistency=float(jnp.max(jnp.abs(U[6] / rho - 1.0))))
    out["finite"] = bool(jnp.all(jnp.isfinite(U)))
    out["admissible"] = bool(out["finite"] and out["rho_min"] > 0 and out["p_min"] > 0)
    return out


def snap_name(t):
    return "snap_t%s.npz" % (("%d" % int(round(t))) if abs(t - round(t)) < 1e-9 else ("%.3f" % t).replace(".", "p"))


def save_snap(np, d, t, U):
    a = np.asarray(U[:, :, :, 0])
    p = os.path.join(d, snap_name(t))
    tmp = p + ".tmp.%d.npz" % os.getpid()
    np.savez(tmp, U=a, t=float(t), z_uniform=float(np.max(np.abs(np.asarray(U[:5]) - np.asarray(U[:5, :, :, :1])))))
    os.replace(tmp, p)
    return p


def save_ckpt(np, d, U, t, k, meta):
    p = os.path.join(d, "ckpt.npy")
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, np.asarray(U))
    os.replace(tmp, p)
    wjson(os.path.join(d, "ckpt.json"), dict(t=float(t), t_repr=repr(float(t)), k=int(k), sha256=sha(p),
                                             utc=time.strftime("%FT%TZ", time.gmtime()), meta=meta))


def child(a):
    import lk_ctx
    lk_ctx.enable_x64()                          # float64 before anything else (job 30355373)
    T = task_of(a.task)
    signal.signal(signal.SIGTERM, _term)
    d = tdir(a.out, T["id"]) if not a.smoke else os.path.join(a.out, "smoke", T["id"])
    os.makedirs(d, exist_ok=True)
    if T["kind"] == "herm":
        return child_herm(a, T, d)
    return child_rk3(a, T, d)


def make_step(jax, jnp, f_flow, D, dx, dt):
    """one SSP-RK3 step (integrators/baseline/rk3.ssp_rk3_step's Shu-Osher form, stage by stage) of [u (5), rho c,
    rho c1]: the flow f (cx.ops._f, already jitted) and the dye RHS (both scalars, one jit) are SEPARATE programs and
    the stage combinations are small jits, so the device peak is the flow f's own (the whole-step jit of the 64^3 cases
    would hold every stage's intermediates at once: too large at 1024 x 2048 x 5)"""
    fd = jax.jit(lambda u, q: jnp.stack([D.rhs(jnp, u, q[i], dx, PH.NU_DYE) for i in range(q.shape[0])]))
    s1 = jax.jit(lambda U, F: U + dt * F)
    s2 = jax.jit(lambda U, U1, F: 0.75 * U + 0.25 * (U1 + dt * F))
    s3 = jax.jit(lambda U, U2, F: U / 3.0 + (2.0 / 3.0) * (U2 + dt * F))

    def F(U):
        return jnp.concatenate([f_flow(U[:5]), fd(U[:5], U[5:])], axis=0)

    def step(U):
        U1 = s1(U, F(U))
        U2 = s2(U, U1, F(U1))
        return s3(U, U2, F(U2))
    return step


def child_rk3(a, T, d):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import lk_ctx as LC
    import lk_dye as D
    N, chi = T["N"], PH.CHI_PAPER
    meta = rjson(os.path.join(d, "meta.json"))
    ck = rjson(os.path.join(d, "ckpt.json"))
    if ck and meta and not a.smoke:
        U0 = np.load(os.path.join(d, "ckpt.npy"))
        if sha(os.path.join(d, "ckpt.npy")) != ck["sha256"]:
            raise SystemExit("lk_valid: checkpoint sha mismatch in %s" % d)
        cx = LC.make_ctx(N, chi, u=jnp.asarray(U0[:5]), t=float(ck["t"]), h=meta["h"], flux=T["flux"],
                         flux_d=meta.get("flux_d"))
        U, t, k = jnp.asarray(U0), float(ck["t"]), int(ck["k"])
        say("%s: resumed at t %.6f (step %d)" % (T["id"], t, k))
    else:
        cx = LC.make_ctx(N, chi, flux=T["flux"])
        h = float(cx.S.h_rk3)
        n_out = int(math.ceil(DT_OUT / h))
        meta = dict(task=T, h=h, h_repr=repr(h), lambda_max=cx.lambda_max, dt=DT_OUT / n_out, n_per_out=n_out,
                    flux_d=cx.flux_d, info=cx.info, ic_check=LC.ic_check(cx, np), chi=chi, nu=PH.NU, nu_dye=PH.NU_DYE)
        if not a.smoke:
            wjson(os.path.join(d, "meta.json"), meta)
        u = cx.S.u
        c0 = PH.dye_ic(np, (np.arange(2 * N) + 0.5) / N)[None, :, None] * np.ones(u.shape[1:])
        U = jnp.concatenate([u, (u[0] * jnp.asarray(c0))[None], u[0][None]], axis=0)
        t, k = 0.0, 0
    dt, n_out = float(meta["dt"]), int(meta["n_per_out"])
    dx = cx.ops.sc.dx
    step = make_step(jax, jnp, cx.ops._f, D, dx, dt)
    series = os.path.join(d, "series.jsonl")
    t_end = T["t_end"] if not a.smoke else dt * SMOKE_STEPS
    n_total = int(round(t_end / dt))
    if not a.smoke and k == 0:
        with open(series, "a") as fh:
            fh.write(json.dumps(dict(k=0, t=0.0, **diag(np, jnp, U, dx, U.shape[0]))) + "\n")
        save_snap(np, d, 0.0, U)
    last_ck, w0 = time.time(), time.time()
    lam_rec = []
    while k < n_total:
        U = step(U)
        k += 1
        t = k * dt
        if a.smoke:
            continue
        if k % 100 == 0 and not bool(jnp.all(jnp.isfinite(U))):
            wjson(os.path.join(d, "fail.json"), dict(k=k, t=t, why="non-finite state"))
            say("%s: NON-FINITE at t %.4f -- stopped" % (T["id"], t))
            return 4
        if k % LAM_EVERY == 0:
            lam = LC.lambda_max(cx.ops, U[:5], npower=20)
            lam_rec.append(dict(k=k, t=t, lam=lam, cfl=dt * lam / math.sqrt(3.0)))
            with open(os.path.join(d, "lambda.jsonl"), "a") as fh:
                fh.write(json.dumps(lam_rec[-1]) + "\n")
            if dt * lam / math.sqrt(3.0) > 1.0:
                save_ckpt(np, d, U, t, k, dict(stop="unstable"))
                wjson(os.path.join(d, "fail.json"), dict(k=k, t=t, why="dt lambda_max / sqrt(3) = %.3f > 1" % (
                    dt * lam / math.sqrt(3.0))))
                return 4
        if k % n_out == 0:
            rec = dict(k=k, t=t, wall=time.time() - w0, **diag(np, jnp, U, dx, U.shape[0]))
            with open(series, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if not rec["admissible"]:
                wjson(os.path.join(d, "fail.json"), dict(k=k, t=t, why="inadmissible state", rec=rec))
                return 4
            if any(abs(t - x) < 0.5 * dt for x in t_out()):
                save_snap(np, d, t, U)
                save_ckpt(np, d, U, t, k, dict(at="output"))
                last_ck = time.time()
        if STOP["flag"] or time.time() - last_ck > CKPT_S:
            save_ckpt(np, d, U, t, k, dict(at="term" if STOP["flag"] else "timer"))
            last_ck = time.time()
            if STOP["flag"]:
                say("%s: TERM -> checkpoint at t %.4f, exit for requeue" % (T["id"], t))
                return 75
    jax.block_until_ready(U)
    wall = time.time() - w0
    if a.smoke:
        rec = dict(task=T["id"], steps=SMOKE_STEPS, wall_s=wall, s_per_step=None, peak_bytes=peak_bytes(),
                   finite=bool(jnp.all(jnp.isfinite(U))), dt=dt, h=meta["h"], n_steps_planned=int(round(T["t_end"] / dt)))
        t1 = time.time()
        for _ in range(SMOKE_STEPS):
            U = step(U)
        jax.block_until_ready(U)
        rec["s_per_step"] = (time.time() - t1) / SMOKE_STEPS
        rec["peak_bytes"] = peak_bytes()
        card = card_mib() * 2 ** 20
        rec["fits"] = bool(fits_alone(rec["peak_bytes"], card / 2 ** 20))
        rec["ok"] = bool(rec["finite"] and rec["fits"])
        wjson(os.path.join(d, "smoke.json"), rec)
        return 0 if rec["ok"] else 3
    save_ckpt(np, d, U, t, k, dict(at="end"))
    wjson(os.path.join(d, "end.json"), dict(rc=0, t=t, k=k, wall_segment_s=wall, lam=lam_rec[-3:]))
    return 0


STEP_KEYS = ("t", "h", "npass", "passes_step", "substep_fallback", "fallback_reason", "stop", "status", "kind",
             "q", "rate", "nsub", "depth", "start")


def herm_scheme(cx):
    """locked HERM exactly as the production wiring builds it (nnj.scheme + hfa.wire_scheme + hermlocked FLAGS_LOCK6):
    RULES_G7, warm_start 'on' (nnj) then the hfa overrides (warm_start off, fallback_schedule halves, substep_net off),
    the arm option preset g10p; fields = ml3d Fields of the context (lk_patch: kappa = chi / c_v)"""
    from integrators.scheme import rhem3 as R3
    from integrators.scheme import hermlocked as HL
    from integrators.rhs import jaxfluids_heat as JH
    from ml3d.fields3d import Fields
    prob = JH.make_problem(cx, cx.norm_weights)
    o = dict(R3.RULES_G7)
    o["warm_start"] = "on"
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(preset="g10p")
    sch = R3.RHEM3(prob, fields=Fields.from_context(cx, prob.w), **o)
    HL.install(sch, HL.FLAGS_LOCK6)
    return sch, prob


def opts_diff(have, want):
    keys = sorted(set(have) | set(want))
    norm = lambda v: v if not callable(v) else "callable"                 # noqa: E731
    return {k: (norm(have.get(k)), want.get(k)) for k in keys if json.dumps(norm(have.get(k)), default=str) !=
            json.dumps(want.get(k), default=str)}


def child_herm(a, T, d):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import lk_ctx as LC
    from integrators.scheme import march3
    N, chi = T["N"], PH.CHI_PAPER
    rk = rjson(os.path.join(tdir(a.out, "rk3_s_%d" % N), "meta.json")) or {}
    if not rk and not a.smoke:
        raise SystemExit("lk_valid: HERM %s needs the RK3 task's meta.json (its h and flux d, pinned)" % T["id"])
    if rk:                                   # the RK3 task's h and d, bit for bit: the same dt and the same f
        cx = LC.make_ctx(N, chi, h=float(rk["h"]), flux="smooth", flux_d=rk.get("flux_d"))
    else:
        cx = LC.make_ctx(N, chi, flux="smooth")
    h = float(cx.S.h_rk3)
    n_out = int(math.ceil(DT_OUT / h)) * int(T.get("sub", 1))      # (b): the RK3 task's step / 4
    dt = DT_OUT / n_out
    sch, prob = herm_scheme(cx)
    want = (rjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), {}) or {}).get("scheme_options")
    if os.environ.get("LK_TEST_NO_OPTS"):                 # laptop tests only (no production record there)
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("lk_valid: LK_TEST_NO_OPTS is a laptop-test switch; refused inside Slurm")
        want = None
    diff = opts_diff(dict(sch.o), want) if want else None
    meta = dict(task=T, h=h, dt=dt, n_per_out=n_out, scheme_options={k: (v if not callable(v) else "callable")
                                                                     for k, v in sorted(sch.o.items())},
                hl_tags=getattr(sch, "hl_tags", None), opts_vs_production=diff, info=cx.info)
    if want is not None and diff:
        wjson(os.path.join(d, "fail.json"), dict(why="scheme options differ from the production locked-HERM record",
                                                 diff=diff))
        say("%s: REFUSED, options differ: %s" % (T["id"], diff))
        return 2
    t_end = T["t_end"] if not a.smoke else 3 * dt + 2 * dt
    if not a.smoke:
        if os.path.isfile(os.path.join(d, "end.json")):
            return 0
        if os.path.isfile(os.path.join(d, "meta.json")):          # an interrupted HERM task: rerun from t = 0 (kept)
            os.rename(d, "%s.partial_%s" % (d, time.strftime("%Y%m%dT%H%M%S")))
            os.makedirs(d, exist_ok=True)
        wjson(os.path.join(d, "meta.json"), meta)
    snaps, series, w0 = [], os.path.join(d, "series.jsonl"), time.time()

    def on_step(S, rec, u_prev):
        tt = float(S["t"])
        if STOP["flag"]:
            raise KeyboardInterrupt("TERM")
        kk = int(round(tt / dt))
        if not a.smoke and kk % n_out == 0:
            r = dict(t=tt, wall=time.time() - w0, **diag(np, jnp, S["u"], cx.ops.sc.dx, 5))
            with open(series, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if any(abs(tt - x) < 0.5 * dt for x in t_out()):
                snaps.append(save_snap(np, d, tt, S["u"]))
    try:
        res = march3.march(sch, cx.S.u, 0.0, dt, t_end, start="ramp1d", on_step=on_step)
    except KeyboardInterrupt:
        say("%s: TERM -> stopped (HERM reruns from t = 0 after the requeue)" % T["id"])
        return 75
    wall = time.time() - w0
    if a.smoke:
        pk = peak_bytes()
        fits = bool(fits_alone(pk, card_mib()))
        rec = dict(task=T["id"], status=res["status"], steps=len(res["records"]), wall_s=wall,
                   s_per_step=wall / max(1, len(res["records"])), peak_bytes=pk, fits=fits,
                   ok=res["status"] in ("ok",) and fits, n_steps_planned=int(round(T["t_end"] / dt)), options_diff=diff,
                   passes=[r_.get("npass") for r_ in res["records"]][:10],
                   last_record_keys=sorted(res["records"][-1].keys()) if res["records"] else None,
                   records=[{k: r_.get(k) for k in STEP_KEYS} for r_ in res["records"]])
        wjson(os.path.join(d, "smoke.json"), rec)
        return 0 if rec["ok"] else 3
    passes = [r_.get("npass") or 0 for r_ in res["records"]]
    with open(os.path.join(d, "steps.jsonl"), "w") as fh:
        for r_ in res["records"]:
            fh.write(json.dumps({k: r_.get(k) for k in STEP_KEYS}, default=str) + chr(10))
    wjson(os.path.join(d, "end.json"), dict(rc=0 if res["status"] == "ok" else 4, status=res["status"],
                                            t=float(res["t"]), n_records=len(res["records"]), wall_s=wall,
                                            passes_total=sum(int(p or 0) for p in passes), snaps=snaps,
                                            n_substep_fallback=sum(1 for r_ in res["records"]
                                                                   if r_.get("substep_fallback")),
                                            fail_reason=res.get("fail_reason")))
    return 0 if res["status"] == "ok" else 4


# ------------------------------------------------------------------------------------------------ smoke / runs (GPU)
def card_mib():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        return float(o.decode().split()[0])
    except Exception:  # noqa: BLE001
        return float(os.environ.get("LK_CARD_MIB", "46068"))


def launch(a, tid, frac, smoke=False, log=None):
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
    cmd = [PY, "-B", os.path.abspath(__file__), "child", "--task", tid, "--out", a.out] + (["--smoke"] if smoke else [])
    fh = open(log, "a") if log else None
    return subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=SI), fh


def smoke(a):
    if not phase_ok(a.out, "stage"):
        raise SystemExit("lk_valid: REFUSED: stage not ok")
    res, ok = {}, True
    for T in tasks():
        log = os.path.join(a.out, "log", "smoke_%s.log" % T["id"])
        os.makedirs(os.path.dirname(log), exist_ok=True)
        p, fh = launch(a, T["id"], 0.85, smoke=True, log=log)
        rc = p.wait()
        fh.close()
        r = rjson(os.path.join(a.out, "smoke", T["id"], "smoke.json"), {}) or {}
        r["rc"] = rc
        r["ok"] = bool(rc == 0 and r.get("ok"))
        res[T["id"]] = r
        ok = ok and r["ok"]
        say("smoke %s: rc %s peak %s s/step %s" % (T["id"], rc, r.get("peak_bytes"), r.get("s_per_step")))
    card = card_mib()
    plan = {}
    for tid, r in res.items():
        frac = frac_of(r.get("peak_bytes"), card)
        T = task_of(tid)
        plan[tid] = dict(frac=frac, est_wall_h_alone=(r.get("s_per_step") or 0) * (r.get("n_steps_planned") or 0) / 3600.0)
    wjson(os.path.join(a.out, "done", "smoke.json"), dict(runs=res, card_mib=card, plan=plan, ok=ok,
                                                          rule="frac = (2 x smoke peak + 1 GiB) / card (job 30371171); "
                                                               "the pool keeps sum(frac) <= 0.9 and <= 9 processes"))
    if ok:
        done(a.out, "smoke", dict(ok=True, plan=plan))
    return 0 if ok else 3


def task_done(out, tid):
    return (rjson(os.path.join(tdir(out, tid), "end.json"), {}) or {}).get("rc") == 0


def task_failed(out, tid):
    return os.path.isfile(os.path.join(tdir(out, tid), "fail.json"))


def runs(a):
    if not phase_ok(a.out, "smoke"):
        raise SystemExit("lk_valid: REFUSED: smoke not ok")
    plan = (rjson(os.path.join(a.out, "done", "smoke.json"), {}) or {})["plan"]
    order = sorted([T for T in tasks() if not task_done(a.out, T["id"]) and not task_failed(a.out, T["id"])],
                   key=lambda T: (T["kind"] == "herm" and T["N"] == 256, -plan[T["id"]]["est_wall_h_alone"]))
    # HERM 512 needs the RK3 512 meta (same h): RK3 tasks write meta.json at their start; HERM waits for it
    running = {}
    signal.signal(signal.SIGTERM, lambda *_: [p.send_signal(signal.SIGTERM) for p, _f, _t in running.values()])
    pending = list(order)
    while pending or running:
        used = sum(plan[t]["frac"] for t in running)
        for T in list(pending):
            if T["kind"] == "herm" and task_failed(a.out, "rk3_s_%d" % T["N"]):
                pending.remove(T)                      # its RK3 twin failed: no pinned h; recorded by compare
                say("skip %s: rk3_s_%d failed" % (T["id"], T["N"]))
                continue
            need_meta = T["kind"] == "herm" and not os.path.isfile(os.path.join(tdir(a.out, "rk3_s_%d" % T["N"]),
                                                                                  "meta.json"))
            if need_meta or len(running) >= NPROC_MAX or used + plan[T["id"]]["frac"] > CARD_FRAC:
                continue
            log = os.path.join(a.out, "log", "%s.log" % T["id"])
            p, fh = launch(a, T["id"], plan[T["id"]]["frac"], log=log)
            running[T["id"]] = (p, fh, time.time())
            used += plan[T["id"]]["frac"]
            pending.remove(T)
            say("start %s (frac %.3f, card use %.3f)" % (T["id"], plan[T["id"]]["frac"], used))
        if pending and not running:                    # nothing runs and nothing could start: never wait forever
            for T in list(pending):
                wjson(os.path.join(tdir(a.out, T["id"]), "fail.json"),
                      dict(why="could not start: fraction %.3f > the free card %.3f" % (plan[T["id"]]["frac"],
                                                                                      CARD_FRAC), rc=None))
                pending.remove(T)
            continue
        time.sleep(POLL_S)
        for tid, (p, fh, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[tid]
            say("end %s rc %s after %.1f h" % (tid, rc, (time.time() - t0) / 3600.0))
            if rc == 75:
                return 75
            if not task_done(a.out, tid) and not task_failed(a.out, tid):     # died without its own record
                log = os.path.join(a.out, "log", "%s.log" % tid)
                tail = open(log, errors="replace").read()[-2000:] if os.path.isfile(log) else ""
                wjson(os.path.join(tdir(a.out, tid), "fail.json"),
                      dict(why="child exited rc %s without end.json (crash)" % rc, rc=rc, log_tail=tail,
                           oom="RESOURCE_EXHAUSTED" in tail))
    return finish_runs(a.out)


POLL_S = 20


def finish_runs(out):
    """phase 'runs': ok only when EVERY task has its end.json (rc 0); a task without it is failed:true; exit 4 when
    any task failed (job 30371171 reported ok-looking 'runs rc 0' with every task dead)"""
    st = {T["id"]: dict(done=task_done(out, T["id"]), failed=(not task_done(out, T["id"])),
                        fail=rjson(os.path.join(tdir(out, T["id"]), "fail.json"))) for T in tasks()}
    allok = all(v["done"] for v in st.values())
    done(out, "runs", dict(ok=allok, tasks=st))
    say("runs %s: %s" % ("OK" if allok else "FAILED", {k: ("done" if v["done"] else "FAILED") for k, v in st.items()}))
    return 0 if allok else 4


# ------------------------------------------------------------------------------------------------ compare (CPU)
def load_ref(N, t):
    """the paper's D2048 dye at our cell centres, from the hardcoded tree file (lk_refdata; no network)"""
    import lk_refdata as RD
    return RD.load(N, t)


def ours(out, tid, t):
    import numpy as np
    p = os.path.join(tdir(out, tid), snap_name(t))
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    U = z["U"]
    rho = U[0]
    o = dict(rho=rho, u=U[1] / rho, w=U[2] / rho, z_uniform=float(z["z_uniform"]))
    if U.shape[0] > 5:
        o["c"] = U[5] / rho
    return o


def symmetry(np, q):
    """reflect-and-shift: q(x, y) vs q(x + 1/2, 2 - y) (index i + N/2, 2N - 1 - j)"""
    N = q["rho"].shape[0]
    out = {}
    for k, sgn in (("rho", 1.0), ("u", 1.0), ("c", 1.0), ("w", -1.0)):
        if k not in q:
            continue
        a = q[k]
        b = sgn * np.roll(a, -N // 2, axis=0)[:, ::-1]
        ref = a - (np.mean(a) if k in ("rho", "c") else 0.0)
        out[k] = float(np.linalg.norm(a - b) / max(np.linalg.norm(ref), 1e-300))
    return out


def compare(a):
    import numpy as np
    import lk_dye as D
    out = a.out
    rows, ok_all, verdict = [], True, {}
    for T in tasks():
        N = T["N"]
        dA = (1.0 / N) * (2.0 / (2 * N))
        for t in t_out():
            if t > T["t_end"] + 1e-9:
                continue
            q = ours(out, T["id"], t)
            r = dict(task=T["id"], kind=T["kind"], flux=T["flux"], N=N, t=t, have=q is not None)
            if q is not None:
                R = load_ref(N, t)
                for k in ("u", "w", "rho"):
                    if k in R:
                        r["e_%s" % k] = D.l2(np, q[k], R[k], dA)
                if "c" in q:
                    r["e_c"] = D.l2(np, q["c"], R["c"], dA)
                    r["S"], r["c_min"], r["c_max"] = D.entropy(np, q["rho"], q["c"], dA)
                r["sym"] = symmetry(np, q)
                r["z_uniform"] = q["z_uniform"]
                if T["kind"] == "herm":
                    q3 = ours(out, "rk3_s_%d" % N, t)
                    if q3 is not None:
                        for k in ("u", "w", "rho"):
                            r["e_%s_vs_rk3" % k] = D.l2(np, q[k], q3[k], dA)
            rows.append(r)
    import lk_refdata as RD
    Sref = {float(t): RD.S_ref(t) for t in t_out() if RD.S_ref(t) is not None}

    def row(tid, t):
        x = [r for r in rows if r["task"] == tid and abs(r["t"] - t) < 1e-9]
        return x[0] if x and x[0]["have"] else None
    P = PH.PASS
    k_ = _scale()
    G = sorted(T["N"] for T in tasks() if T["kind"] == "rk3" and T["flux"] == "smooth")
    p1 = []
    for t in crit_times(P["P1"]["times"]):
        r = row("rk3_s_%d" % G[-1], t)
        it = int(round(t)) if abs(t - round(t)) < 1e-9 else None
        lim = PH.P1_BAR.get(it) if it is not None else None
        lim = lim if lim is not None else float(os.environ.get("LK_TEST_P1_LIM", "nan"))
        p1.append(dict(t=t, e=r and r.get("e_c"), bar=lim, derivation=PH.P1_DERIVATION.get(it),
                       context=dict(A1024=PH.FIG3["A1024"].get(it), A2048=PH.FIG3["A2048"].get(it),
                                    D512=PH.FIG3["D512"].get(it), D1024=PH.FIG3["D1024"].get(it)),
                       ok=bool(r and r.get("e_c") is not None and r["e_c"] <= lim)))
    p2 = []
    for t in crit_times(P["P2"]["times"]):
        e = [(row("rk3_s_%d" % n, t) or {}).get("e_c") for n in G]
        rat = [e[i] / e[i + 1] if (e[i] and e[i + 1]) else None for i in range(len(e) - 1)]
        p2.append(dict(t=t, e=e, ratios=rat, ok=all(x is not None and x >= 4.0 for x in rat)))
    p3 = []
    for t in crit_times(P["P3"]["times"]):
        r = row("rk3_s_%d" % G[-1], t)
        s = r and r.get("S")
        p3.append(dict(t=t, S=s, S_D2048=Sref.get(t), rel=(abs(s - Sref[t]) / Sref[t]) if (s and Sref.get(t)) else None,
                       ok=bool(s and Sref.get(t) and abs(s - Sref[t]) <= 0.01 * Sref[t])))
    p4 = [dict(task=r["task"], t=r["t"], sym=r.get("sym")) for r in rows if r["have"]]
    verdict = dict(P1=dict(rows=p1, ok=all(x["ok"] for x in p1)), P2=dict(rows=p2, ok=all(x["ok"] for x in p2)),
                   P3=dict(rows=p3, ok=all(x["ok"] for x in p3)), P4=dict(rows=p4, ok=None, note="report only"),
                   criteria=P, fig3=PH.FIG3)
    verdict["V_PASS"] = bool(verdict["P1"]["ok"] and verdict["P2"]["ok"] and verdict["P3"]["ok"])
    wjson(os.path.join(out, "V_VERDICT.json"), verdict)
    deliver(a, rows, verdict)
    done(out, "compare", dict(ok=True, V_PASS=verdict["V_PASS"]))
    say("V %s: P1 %s P2 %s P3 %s" % ("PASSED" if verdict["V_PASS"] else "FAILED", verdict["P1"]["ok"],
                                      verdict["P2"]["ok"], verdict["P3"]["ok"]))
    return 0 if verdict["V_PASS"] else 5


def readme_lines(verdict):
    """the README: verdict, the criteria as fixed before the runs (lk_phys.PASS), the P1 bar derivation, the 512 error
    next to the paper's Dedalus 512 / Athena 1024 / Athena 2048, the HERM runs"""
    P = PH.PASS
    L = ["# Lecoanet 2-D Kelvin-Helmholtz: phase V (validation gate)", "",
         "Verdict: **%s**." % ("PASSED" if verdict.get("V_PASS") else "FAILED"), "",
         "The case: Lecoanet et al. 2016 (MNRAS 455:4274), Re 1e5, uniform initial density, nu = chi = nu_dye = 2e-5, "
         "mu = nu rho, K = chi rho, our grids 256 x 512 and 512 x 1024 (5 uniform cells in z). The reference: the "
         "paper's Dedalus 2048 fields (Zenodo 5803759), sampled exactly at our cell centres.", "",
         "## Pass criteria (fixed before any run)", ""]
    for k in ("P1", "P2", "P3", "P4"):
        L.append("- **%s** %s: %s. Why: %s." % (k, P[k]["what"], P[k]["rule"], P[k]["why"]))
    L += ["", "P1 bar = Athena 1024's error x (Athena 1024 / Athena 2048) at the same t (one doubling coarser at "
              "Athena's own rate), from the digitised Fig. 3:", ""]
    for t, d in sorted(PH.P1_DERIVATION.items()):
        L.append("- t = %d: %s" % (t, d))
    L += ["", "## Results", "", "| t | ours 512 | bar | Dedalus 512 | Athena 1024 | Athena 2048 | P1 |",
          "|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else "%.2e" % x                             # noqa: E731
    for r in (verdict.get("P1") or {}).get("rows", []):
        c = r.get("context") or {}
        L.append("| %g | %s | %s | %s | %s | %s | %s |" % (r["t"], f(r.get("e")), f(r.get("bar")), f(c.get("D512")),
                                                          f(c.get("A1024")), f(c.get("A2048")), r["ok"]))
    for k, w in (("P2", "error ratio 256 / 512 >= 4"), ("P3", "entropy within 1 %")):
        L += ["", "%s (%s): %s" % (k, w, (verdict.get(k) or {}).get("ok"))]
    L += ["", "No HERM in phase V (Sanaa, 23 Nov): V tests only that the code is correct; HERM runs only in the "
              "conduction-dominated sweep cases.", "",
          "Files: validation_rows.csv (every task x time: errors against the paper's reference in the paper's norm, "
          "entropy, symmetry), V_VERDICT.json (every number), provenance.json, dye_N*_t*.png."]
    return L


def deliver(a, rows, verdict):
    import csv
    import numpy as np
    dd = os.path.join(a.out, "deliver", "lecoanet_validation_%s" % time.strftime("%Y%m%d"))
    os.makedirs(dd, exist_ok=True)
    cols = sorted(set(k for r in rows for k in r if k != "sym"))
    with open(os.path.join(dd, "validation_rows.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ["sym"])
        w.writeheader()
        for r in rows:
            w.writerow(dict({k: r.get(k) for k in cols}, sym=json.dumps(r.get("sym"))))
    wjson(os.path.join(dd, "V_VERDICT.json"), verdict)
    meta = {T["id"]: rjson(os.path.join(tdir(a.out, T["id"]), "meta.json"), {}) for T in tasks()}
    wjson(os.path.join(dd, "provenance.json"), dict(tree=os.environ.get("LK_TREE"), job=os.environ.get("SLURM_JOB_ID"),
                                                    stage=rjson(os.path.join(a.out, "checks", "stage.json")),
                                                    meta=meta, smoke=rjson(os.path.join(a.out, "done", "smoke.json"))))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for N in sorted(T["N"] for T in tasks() if T["kind"] == "rk3" and T["flux"] == "smooth"):
            for t in crit_times((2.0, 4.0, 6.0)):
                q = ours(a.out, "rk3_s_%d" % N, t)
                if q is None or "c" not in q:
                    continue
                R = load_ref(N, t)
                fig, ax = plt.subplots(1, 3, figsize=(12, 4.6))
                for k, (arr, ttl) in enumerate(((q["c"][:, :N], "ours"), (R["c"][:, :N], "D2048 (paper)"),
                                                (q["c"][:, :N] - R["c"][:, :N], "difference"))):
                    lim = (0.0, 1.0) if k < 2 else (-float(np.max(np.abs(arr))), float(np.max(np.abs(arr))))
                    im = ax[k].imshow(arr.T, origin="lower", extent=(0, 1, 0, 1), cmap="seismic", vmin=lim[0],
                                      vmax=lim[1], interpolation="gaussian", aspect="equal")
                    ax[k].set_title(ttl)
                    fig.colorbar(im, ax=ax[k], fraction=0.046)
                fig.suptitle("Step V: dye $c$, $N=%d$, $t=%g$ (lower half)" % (N, t))
                fig.savefig(os.path.join(dd, "dye_N%d_t%d.png" % (N, int(t))), dpi=130)
                plt.close(fig)
    except Exception as ex:  # noqa: BLE001
        wjson(os.path.join(dd, "plots_error.json"), dict(error=str(ex)))
    lines = readme_lines(verdict)
    open(os.path.join(dd, "README.md"), "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------ dry
def dry(a):
    """counts and the wall model at the laptop-measured h rule: h(N) = 0.9 sqrt(3) / lambda, lambda ~ 350 N / 32
    (measured at N 32: 349.98); per-step GPU wall ~ C x cells (C from the cmp20 RK3 64^3 shared-card wall, alone ~ /4)"""
    rows = []
    for T in tasks():
        h = 0.9 * math.sqrt(3.0) / (349.97894641073145 * T["N"] / 32.0)
        dt = DT_OUT / math.ceil(DT_OUT / h)
        n = int(round(T["t_end"] / dt))
        cells = T["N"] * 2 * T["N"] * PH.NZ
        s_step = (0.11 / 4.0) * cells / 64 ** 3 * (7.0 / 5.0 if T["dye"] else 1.0)
        if T["kind"] == "herm":
            s_step *= 6.0                                      # ~ passes x (f + solves) per step vs RK3's 3 f, a guess
        rows.append(dict(task=T["id"], dt=dt, steps=n, cells=cells, est_s_per_step=s_step,
                         est_wall_h_alone=n * s_step / 3600.0, est_mem_gb=cells * (3.46e3 if T["kind"] == "rk3" else
                                                                                   16.4e3) * (1.4 if T["dye"] else 1.0)
                         / 1e9))
    for r in rows:
        say("%(task)-11s dt %(dt).3e steps %(steps)7d cells %(cells)9d ~%(est_s_per_step).3f s/step ~%(est_wall_h_alone)"
            ".1f h alone ~%(est_mem_gb).1f GB" % r)
    wjson(os.path.join(a.out, "dry_plan.json"), dict(rows=rows, tasks=tasks(), pass_criteria=PH.PASS))
    return 0


PHASES = dict(stage=stage, smoke=smoke, runs=runs, compare=compare, dry=dry)


NET = {"blocked": 0}


def install_no_network():
    """runtime guard (Sanaa 24 Nov: phase V makes no network call): every connect to a non-local address and every
    name lookup of a non-local host in this process raises (counted in NET).  Local traffic stays allowed (AF_UNIX,
    127.0.0.1 / ::1 / localhost / this host's own name), so the GPU runtime is not affected.  Installed for every
    phase and every child before anything else runs."""
    import socket
    if NET.get("installed"):
        return NET
    local = {None, "", "localhost", "127.0.0.1", "::1", socket.gethostname()}
    o_connect, o_connect_ex = socket.socket.connect, socket.socket.connect_ex
    o_gai, o_cc = socket.getaddrinfo, socket.create_connection

    def is_local(addr):
        if isinstance(addr, (str, bytes)):                      # AF_UNIX path
            return True
        host = addr[0] if isinstance(addr, tuple) and addr else None
        return host in local or (isinstance(host, str) and host.startswith("127."))

    def refuse(what):
        NET["blocked"] = NET.get("blocked", 0) + 1
        raise RuntimeError("lk_valid: network access refused (%s); phase V is offline, the reference is hardcoded"
                           % (what,))

    def connect(self, addr):
        if self.family == getattr(socket, "AF_UNIX", -1) or is_local(addr):
            return o_connect(self, addr)
        refuse(addr)

    def connect_ex(self, addr):
        if self.family == getattr(socket, "AF_UNIX", -1) or is_local(addr):
            return o_connect_ex(self, addr)
        refuse(addr)

    def getaddrinfo(host, *a, **k):
        if host in local or (isinstance(host, str) and host.startswith("127.")):
            return o_gai(host, *a, **k)
        refuse(host)

    def create_connection(address, *a, **k):
        if is_local(address):
            return o_cc(address, *a, **k)
        refuse(address)
    socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
    socket.getaddrinfo, socket.create_connection = getaddrinfo, create_connection
    NET.update(installed=True, blocked=0)
    return NET


def main(argv=None):
    install_no_network()
    if not os.environ.get("LK_TEST_REFDATA"):
        _ap = [x for x in (argv if argv is not None else sys.argv[1:])]
        if "--out" in _ap:
            os.environ["LK_REFDATA_DIR"] = os.path.join(os.path.abspath(_ap[_ap.index("--out") + 1]), "ref")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=tuple(PHASES) + ("child",))
    ap.add_argument("--out", required=True)
    ap.add_argument("--task")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "done"), exist_ok=True)
    if a.cmd == "child":
        while SI in sys.path:
            sys.path.remove(SI)
        sys.path.insert(0, SI)
        return child(a)
    return PHASES[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
