"""sp_pc_run.py -- HERM step probe, former Part C (sp_pc_spec): locked HERM (lock6, exit rule ON) on the paper-anchored
campaign cases at three steps above the campaign's largest, from a stored developed state.  ADDITIVE: every run is
pa_run.child_herm UNCHANGED, entered through pa_run's own RESUME path (_build: meta.json + ckpt.json + ckpt.npy +
norm_w.npy in the run folder).  The stage writes that resume set from the campaign's stored state and the SOURCE run's
meta (coef, nu, K, h_rk3, flux_d, lambda_max, norm_w sha) with the probe's dt / n_per_out; the child only sets
pa_run.T_END = t0 + span and pa_spec.T_SAVE[fam] = (t0 + span,) in its own process (the end state is saved by pa_run's
outputs(): n_per_out divides the end's step index, sp_pc_spec.n_out).  Records: pa_run's (steps.jsonl + hl_records).

Phases:   stage (CPU)   sha-check the pinned start states, scaled.json, the campaign options record; seed every run
          measure (GPU) per case at its start state: rho(L_heat) by pa_ctx.rho_heat (power iteration on the solver's
                        own exact heat Jacobian ops._jG) and the acoustic s0 = max(c + |u|) by pa_ctx.smax0 (pa's CFL)
          pool (GPU)    the work queue (pa_run.pool's packing rule) with the case stop rule (sp_pc_spec docstring)
          rows (CPU)    probe_rows.csv + search.json per case + probe_meta.json per run (sp_pc_stats + errors)
    <jax py> -B sp_pc_run.py stage|measure|pool|rows --out RUN       (child: --task pc:<case>:<N>; mchild: --task <case>)
Exit: 0 ok; 2 refused; 3 measure failed; 4 a run failed; 75 stopped on TERM (requeue)."""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
PAD = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (PAD, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import pa_run as R      # noqa: E402  (pa_run puts hermlocked / benign_v1 / lecoanet_kh2d on the path)
import pa_spec as P     # noqa: E402
import sp_pc_spec as C  # noqa: E402
import sp_pc_stats as ST  # noqa: E402
import sp_search as SR  # noqa: E402

PY = sys.executable
STOP = {"flag": False}
OOM_RX = re.compile(r"RESOURCE_EXHAUSTED|Out of memory|out of memory|CUDA_ERROR_OUT_OF_MEMORY")
OOM_RETRY = 2
S_PER_STEP_GUESS = {2: 4.0, 3: 2.0}          # priority only (measured packed s/step near t 4 / t 2, PROBE_NOTES)


def _term(*_a):
    STOP["flag"] = True


def say(m):
    print("[sp_pc %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def _apply_test_overrides():
    """laptop tests only: PC_TEST_OVERRIDES = JSON {START, FAM, SCALED_SHA, REF2} replaces the pins (refused in Slurm)"""
    v = os.environ.get("PC_TEST_OVERRIDES")
    if not v:
        return None
    if os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("sp_pc_run: PC_TEST_OVERRIDES is a laptop-test switch; refused inside Slurm")
    o = json.loads(v)
    if "START" in o:
        C.START = {k: tuple(x) for k, x in o["START"].items()}
    if "FAM" in o:
        C.FAM = {int(k): dict(x, N=tuple(x["N"])) for k, x in o["FAM"].items()}
    if "SCALED_SHA" in o:
        C.SCALED_SHA = o["SCALED_SHA"]
    if "REF2" in o:
        C.REF2 = tuple(o["REF2"])
    if "ORDER" in o:
        C.ORDER = tuple(o["ORDER"])
    if "SRC_ROOT" in o:
        C.SRC_ROOT = {int(k): x for k, x in o["SRC_ROOT"].items()}
    return o


TEST_OVR = _apply_test_overrides()


# ------------------------------------------------------------------------------------------------ stage (CPU)
def _src_check(cid):
    """the pinned start state + its source run: sha, meta, norm weights; C1's rung source: HERM lock6, exit rule ON"""
    import numpy as np
    d = C.src_dir(cid)
    _, leg, fn, pin, why = C.START[cid]
    p = os.path.join(d, fn)
    out = dict(case=cid, path=p, source_run=leg, why=why, sha256_pin=pin, ok=False, why_not=[])
    if not os.path.isfile(p):
        out["why_not"].append("start state missing")
        return out, {}
    out["sha256"] = R.sha(p)
    if out["sha256"] != pin:
        out["why_not"].append("start state sha differs from the pin")
    m = R.rjson(os.path.join(d, "meta.json"), {}) or {}
    pw = os.path.join(d, "norm_w.npy")
    if not m or not os.path.isfile(pw) or R.sha(pw) != m.get("norm_w_sha256"):
        out["why_not"].append("source meta / norm_w missing or sha mismatch")
    a = np.load(p, mmap_mode="r")
    out.update(shape=list(a.shape), dtype=str(a.dtype), t0=C.fam(cid)["t0"])
    if a.dtype != np.float64:
        out["why_not"].append("start state not float64")
    if not np.all(np.isfinite(np.asarray(a))):
        out["why_not"].append("start state not finite")
    if leg.startswith("rung"):
        segs = sorted(glob.glob(os.path.join(d, "seg_*", "start.json")))
        lives = [(R.rjson(s, {}) or {}).get("live") or {} for s in segs]
        herm_ok = bool(segs) and m.get("exit_rule") == "ON" and "HERM locked lock6" in str(m.get("scheme")) and all(
            lv.get("ok") and lv.get("flags_are_lock6") and lv.get("budget") == 19 and
            (lv.get("flags") or {}).get("exit_rule") is True for lv in lives)
        out["herm_exit_on"] = dict(ok=herm_ok, segments=len(segs), scheme=m.get("scheme"), exit_rule=m.get("exit_rule"))
        if not herm_ok:
            out["why_not"].append("rung source is not HERM lock6 with exit rule ON in every segment")
    out["meta"] = {k: m.get(k) for k in ("case", "coef", "nu", "K", "h_rk3", "flux_d", "lambda_max", "norm_w_sha256",
                                         "scheme", "leg", "dt", "rung", "cfl")}
    out["ok"] = not out["why_not"]
    return out, m


def seed(out, cid, N, src, m):
    """the pa_run resume set of one probe run (meta.json, norm_w.npy, ckpt.npy = the start state bytes, ckpt.json)"""
    d = C.tdir(out, C.task(cid, N))
    if os.path.isfile(os.path.join(d, "meta.json")):
        return d                                             # seeded once; never rewritten (resume reads it)
    os.makedirs(d, exist_ok=True)
    f = C.fam(cid)
    dt = f["span"] / N
    t_end = f["t0"] + f["span"]
    shutil.copyfile(os.path.join(C.src_dir(cid), "norm_w.npy"), os.path.join(d, "norm_w.npy"))
    shutil.copyfile(src["path"], os.path.join(d, "ckpt.npy"))
    if R.sha(os.path.join(d, "ckpt.npy")) != src["sha256"]:
        raise SystemExit("sp_pc_run: seeded state sha differs (%s)" % d)
    c = P.case(cid)
    meta = {k: m[k] for k in ("case", "coef", "nu", "K", "h_rk3", "flux_d", "lambda_max", "norm_w_sha256", "ic_check",
                              "info", "metric_version") if k in m}
    meta.update(exit_rule="ON", budget=19, scheme="HERM locked lock6 (quintic)", rung="N%d" % N, leg=C.leg_of(cid, N),
                N=N, dt=dt, dt_repr=repr(dt), n_per_out=C.n_out(N, cid), n_steps=N, t0=f["t0"], span=f["span"],
                t_end=t_end, t_save=[t_end], dim=c["dim"], law=c["law"], family=c["fam"],
                grid=meta.get("info", {}).get("grid"), tree=os.environ.get("PC_TREE"),
                start=dict(path=src["path"], sha256=src["sha256"], source_run=src["source_run"], why=src["why"]),
                probe="HERM step probe, former Part C (measurement only)",
                resume_path="pa_run._build resume (meta + ckpt + norm_w), pa_run.child_herm unchanged")
    R.wjson(os.path.join(d, "meta.json"), meta)
    k0 = int(round(f["t0"] / dt))
    R.wjson(os.path.join(d, "ckpt.json"), dict(t=float(f["t0"]), t_repr=repr(float(f["t0"])), k=k0,
                                              sha256=src["sha256"], meta=dict(at="probe_seed", src=src["path"]),
                                              utc=time.strftime("%FT%TZ", time.gmtime())))
    return d


def stage(a):
    res = dict(ok=True, why=[], cases={})
    sc_src = os.path.join(C.SRC_ROOT[3 if any(C.dim(c) == 3 for c in C.cases()) else 2], "scaled.json")
    for dd in sorted(set(C.dim(c) for c in C.cases())):
        p = os.path.join(C.SRC_ROOT[dd], "scaled.json")
        if not os.path.isfile(p) or R.sha(p) != C.SCALED_SHA:
            res["ok"] = False
            res["why"].append("scaled.json of the %d-D campaign missing or sha differs" % dd)
    opts = [R.rjson(os.path.join(C.SRC_ROOT[dd], "inputs", "herm_scheme_options.json"))
            for dd in sorted(set(C.dim(c) for c in C.cases()))]
    if not opts[0] or any(o != opts[0] for o in opts):
        res["ok"] = False
        res["why"].append("campaign options record missing or different between the 2-D and 3-D RUNs")
    if not res["ok"]:
        R.wjson(os.path.join(a.out, "checks", "stage.json"), res)
        say("stage REFUSED %s" % res["why"])
        return 2
    if not os.path.isfile(os.path.join(a.out, "scaled.json")):
        shutil.copyfile(sc_src, os.path.join(a.out, "scaled.json"))
    R.wjson(os.path.join(a.out, "inputs", "herm_scheme_options.json"), opts[0])
    scl = R.rjson(os.path.join(a.out, "scaled.json"), {})
    for cid in C.cases():
        src, m = _src_check(cid)
        if src["ok"] and abs(float(m["coef"]) - float(scl[cid]["coef_final"])) > 0.0:
            src["ok"] = False
            src["why_not"].append("source meta coef != scaled.json coef_final")
        res["cases"][cid] = src
        if not src["ok"]:
            res["ok"] = False
            res["why"].append("%s: %s" % (cid, src["why_not"]))
            continue
        R.wjson(os.path.join(a.out, "inputs", "start_%s.json" % cid), src)
        for N, _leg in C.runs(cid):
            seed(a.out, cid, N, src, m)
    res["tasks"] = [C.task(c, n) for c in C.cases() for n, _ in C.runs(c)]
    R.wjson(os.path.join(a.out, "checks", "stage.json"), res)
    say("stage %s %s" % ("OK" if res["ok"] else "REFUSED", res["why"]))
    if res["ok"]:
        R.wjson(os.path.join(a.out, "done", "phase_stage.json"), dict(ok=True))
    return 0 if res["ok"] else 2


# ------------------------------------------------------------------------------------------------ measure (GPU)
def mchild(a):
    """child: rho(L_heat) and s0 at the case's start state with the source run's context (pa_ctx, unchanged)"""
    import numpy as np
    import jax.numpy as jnp
    import pa_ctx as X
    cid = a.task
    d = C.tdir(a.out, C.task(cid, C.probe_N(cid)[0]))
    m = R.rjson(os.path.join(d, "meta.json"))
    ck = R.rjson(os.path.join(d, "ckpt.json"))
    U0 = np.load(os.path.join(d, "ckpt.npy"))
    w0 = time.time()
    cx = X.make_ctx(cid, float(m["coef"]), u=jnp.asarray(U0[:5]), t=float(ck["t"]), h=float(m["h_rk3"]),
                    flux_d=float(m["flux_d"]), n_scale=R.N_SCALE)
    rh, hist = X.rho_heat(cx) if P.case(cid)["law"] else (0.0, [])
    s0 = X.smax0(cx)
    dxm = min(float(x) for x in cx.ops.sc.dx)
    rec = dict(case=cid, t0=float(ck["t"]), state_sha256=ck["sha256"], rho_heat=rh, rho_heat_hist=hist[-5:],
               rho_heat_method="pa_ctx.rho_heat: power iteration (60, seed 7002) on ops._jG = jvp of the patched "
                               "JAX-Fluids heat residual (the solver's own exact heat Jacobian) at the start state",
               s0=s0, dx_min=dxm, cfl_def="acoustic CFL = dt max(c + |u|)(start state) / dx_min (pa_ctx.smax0, "
                                          "the campaign rungs' definition, evaluated at the start state)",
               D={str(n): (C.fam(cid)["span"] / n) * rh for n, _ in C.runs(cid)},
               CFL={str(n): (C.fam(cid)["span"] / n) * s0 / dxm for n, _ in C.runs(cid)},
               peak_bytes=R.peak_bytes(), wall_s=time.time() - w0)
    R.wjson(os.path.join(a.out, "measure", "%s.json" % cid), rec)
    say("measure %s: rho_heat %.6g s0 %.6g D(N) %s" % (cid, rh, s0, rec["D"]))
    return 0


def measure(a):
    if not (R.rjson(os.path.join(a.out, "done", "phase_stage.json"), {}) or {}).get("ok"):
        raise SystemExit("sp_pc_run: stage not ok")
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.45")
    ok = True
    for cid in C.cases():
        if os.path.isfile(os.path.join(a.out, "measure", "%s.json" % cid)):
            continue
        log = os.path.join(a.out, "log", "measure_%s.log" % cid)
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "a") as fh:
            rc = subprocess.call([PY, "-B", os.path.abspath(__file__), "mchild", "--task", cid, "--out", a.out],
                                 env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=SI)
        ok = ok and rc == 0
        say("measure %s rc %d" % (cid, rc))
    if ok:
        R.wjson(os.path.join(a.out, "done", "phase_measure.json"), dict(ok=True))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ run child (GPU)
def child(a):
    """one probe run = pa_run.child_herm unchanged, entered resumed (the seeded resume set), clock end = t0 + span"""
    import lk_ctx as LC
    LC.enable_x64()
    signal.signal(signal.SIGTERM, R._term)
    cid, N = C.tparse(a.task)
    d = C.tdir(a.out, a.task)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    m = R.rjson(os.path.join(d, "meta.json"))
    if not (m and os.path.isfile(os.path.join(d, "ckpt.json"))):
        raise SystemExit("sp_pc_run: %s is not seeded (stage first)" % d)
    R.T_END = float(m["t_end"])
    P.T_SAVE[P.case(cid)["fam"]] = (float(m["t_end"]),)
    return R.child_herm(a, cid, "N%d" % N, d)


# ------------------------------------------------------------------------------------------------ pool (GPU)
def first_share(out, cid):
    """the stop rule's number: share of steps falling back at the first (smallest) dt, statistics after the 10-step skip
    (all steps when the skip leaves none); None while the run is not finished"""
    d = C.tdir(out, C.task(cid, C.probe_N(cid)[0]))
    if os.path.isfile(os.path.join(d, "fail.json")):
        return "failed"
    if not os.path.isfile(os.path.join(d, "end.json")):
        return None
    s = ST.stats_hl(d)
    v = s.get("share_fallback")
    return s.get("all_share_fallback") if v is None else v


def decide(out, cid):
    p = os.path.join(out, "decide", "%s.json" % cid)
    dj = R.rjson(p)
    if dj:
        return dj["decision"]
    v = first_share(out, cid)
    if v is None:
        return "wait"
    dec = "stop" if (v == "failed" or v is None or v > C.FALLBACK_STOP) else "go"
    R.wjson(p, dict(case=cid, first_N=C.probe_N(cid)[0], share_fallback=v, rule="more than half of the steps fall "
                    "back at the first (smallest) dt -> the case stops there", decision=dec,
                    utc=time.strftime("%FT%TZ", time.gmtime())))
    return dec


def all_tasks():
    return [C.task(c, n) for c in C.cases() for n, _ in C.runs(c)]


def finished(out, t):
    d = C.tdir(out, t)
    return os.path.isfile(os.path.join(d, "end.json")) or os.path.isfile(os.path.join(d, "fail.json"))


def ready(out, t):
    cid, N = C.tparse(t)
    if C.leg_of(cid, N) != "probe" or N == C.probe_N(cid)[0]:
        return True
    return decide(out, cid) == "go"


def skipped(out, t):
    cid, N = C.tparse(t)
    return C.leg_of(cid, N) == "probe" and N != C.probe_N(cid)[0] and decide(out, cid) == "stop"


def frac_of(out, t, card):
    cid, _ = C.tparse(t)
    sc = R.rjson(os.path.join(out, "scaled.json"), {})
    pk = float(sc[cid]["peak_bytes"] or 0)
    for e in glob.glob(os.path.join(out, "runs", cid, "N*", "seg_*", "end.json")):
        pk = max(pk, float((R.rjson(e, {}) or {}).get("peak_bytes") or 0))
    return min(R.CARD_FRAC, R.MEM_MARGIN * pk / (card * 2 ** 20) + R.MEM_PAD_MIB / card)


def pool(a):
    """work queue: ready tasks longest-first (est = N x a per-dimension s/step guess); fraction = pa_run's rule
    (MEM_MARGIN x measured peak / card + MEM_PAD_MIB; the case's campaign smoke peak, raised by any measured probe peak);
    launch while the fractions sum <= CARD_FRAC and <= NPROC_MAX processes.  An allocator failure (log) -> the task is
    retried ALONE (nothing else running), same fraction, at most OOM_RETRY times.  TERM -> children TERM -> rc 75."""
    for ph in ("stage", "measure"):
        if not (R.rjson(os.path.join(a.out, "done", "phase_%s.json" % ph), {}) or {}).get("ok"):
            raise SystemExit("sp_pc_run: phase %s not ok" % ph)
    card = R.card_mib()
    signal.signal(signal.SIGTERM, _term)
    running, plan = {}, []
    oom = R.rjson(os.path.join(a.out, "log", "oom_retry.json"), {}) or {}
    while True:
        for t, (p, fr, fh) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[t]
            log = os.path.join(a.out, "log", "task_%s.log" % t.replace(":", "_"))
            is_oom = rc not in (0, 75) and bool(OOM_RX.search(open(log, errors="ignore").read()[-200000:]))
            if is_oom and oom.get(t, 0) < OOM_RETRY and not os.path.isfile(os.path.join(C.tdir(a.out, t), "end.json")):
                oom[t] = oom.get(t, 0) + 1
                fp = os.path.join(C.tdir(a.out, t), "fail.json")
                if os.path.isfile(fp):                       # the failed attempt's marker moves aside (kept)
                    os.replace(fp, fp + ".oom%d" % oom[t])
                R.wjson(os.path.join(a.out, "log", "oom_retry.json"), oom)
            elif rc not in (0, 75) and not finished(a.out, t):
                # the child died without its own marker (exception before pa_run wrote fail.json): mark it failed so
                # the queue never relaunches it blindly
                R.wjson(os.path.join(C.tdir(a.out, t), "fail.json"),
                        dict(why="child rc %d without a marker (see log)" % rc, oom=is_oom, log=log,
                             tail=open(log, errors="ignore").read()[-3000:]))
            with open(os.path.join(a.out, "log", "pool.jsonl"), "a") as f2:
                f2.write(json.dumps(dict(task=t, rc=rc, oom=is_oom, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
        if STOP["flag"]:
            for t, (p, fr, fh) in running.items():
                p.send_signal(signal.SIGTERM)
            for t, (p, fr, fh) in running.items():
                p.wait()
            return 75
        todo = [t for t in all_tasks() if t not in running and not finished(a.out, t) and not skipped(a.out, t)]
        if not todo and not running:
            break
        rdy = sorted([t for t in todo if ready(a.out, t)],
                     key=lambda t: (oom.get(t, 0) == 0, -C.tparse(t)[1] * S_PER_STEP_GUESS[C.dim(C.tparse(t)[0])]))
        used = sum(fr for _, fr, _ in running.values())
        for t in rdy:
            alone = oom.get(t, 0) > 0
            fr = frac_of(a.out, t, card)
            if len(running) >= R.NPROC_MAX or (alone and running) or used + fr > R.CARD_FRAC:
                if alone:
                    break                                    # an OOM retry waits for an empty card, never overtaken
                continue
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr)
            log = os.path.join(a.out, "log", "task_%s.log" % t.replace(":", "_"))
            fh = open(log, "a")
            p = subprocess.Popen([PY, "-B", os.path.abspath(__file__), "child", "--task", t, "--out", a.out], env=env,
                                 stdout=fh, stderr=subprocess.STDOUT, cwd=SI)
            running[t] = (p, fr, fh)
            used += fr
            plan.append(dict(task=t, frac=fr, alone=alone, utc=time.strftime("%FT%TZ", time.gmtime())))
            R.wjson(os.path.join(a.out, "log", "packing.json"), dict(card_mib=card, launched=plan))
            if alone:
                break
        time.sleep(float(os.environ.get("PC_POOL_SLEEP", "10")))
    bad = [t for t in all_tasks() if not skipped(a.out, t)
           and not os.path.isfile(os.path.join(C.tdir(a.out, t), "end.json"))]
    R.wjson(os.path.join(a.out, "done", "phase_pool.json"), dict(ok=not bad, not_finished=bad,
                                                                 skipped=[t for t in all_tasks() if skipped(a.out, t)]))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ rows (CPU)
def _floor(d):
    """newton_tol (the absolute stop floor) of the run, read from its recorder export (hl_rec.json)"""
    for hp in sorted(glob.glob(os.path.join(d, "seg_*", "hl_records", "hl_rec.json")), reverse=True):
        with open(hp, "rb") as fh:
            fh.seek(max(0, os.path.getsize(hp) - (4 << 20)))
            mt = re.findall(rb'"newton_tol":\s*([0-9.eE+-]+)', fh.read())
        if mt:
            return float(mt[-1])
    return None


def end_state(out, cid, N):
    d = C.tdir(out, C.task(cid, N))
    m = R.rjson(os.path.join(d, "meta.json"), {}) or {}
    p = os.path.join(d, "state_t%s.npy" % (("%g" % float(m.get("t_end", 0))).replace(".", "p")))
    return p if os.path.isfile(p) and os.path.isfile(os.path.join(d, "end.json")) else None


def err_cols(out, cid, N, Nref, tag):
    """rel L2 over the 5 conserved fields (the HERM state; dye excluded: a passive tracer stepped beside HERM by an
    explicit stepper, not in HERM's solve or stop norm), rel L2 over all stored fields (dye included, family C), and the
    absolute error in the scheme's stop norm |x w|_2 (w = the run's norm_w.npy, pa's Norm of u(0)) / tau, tau = floor nu,
    nu = 1 + |u w|_2 at the run's end state"""
    import numpy as np
    pu, pr = end_state(out, cid, N), end_state(out, cid, Nref)
    if not (pu and pr):
        return {tag + "_note": "end state missing (run or reference)"}
    U, Rf = np.load(pu), np.load(pr)
    w = np.load(os.path.join(C.tdir(out, C.task(cid, N)), "norm_w.npy"))
    e5 = float(np.linalg.norm(U[:5] - Rf[:5]) / np.linalg.norm(Rf[:5]))
    eall = float(np.linalg.norm(U - Rf) / np.linalg.norm(Rf))
    esch = float(np.sqrt(np.sum(((U[:5] - Rf[:5]) * w) ** 2)))
    nu = 1.0 + float(np.sqrt(np.sum((U[:5] * w) ** 2)))
    fl = _floor(C.tdir(out, C.task(cid, N)))
    tau = fl * nu if fl else None
    return {tag + "_N": Nref, tag + "_rel_l2_5fields": e5, tag + "_rel_l2_all_fields": eall,
            tag + "_abs_scheme_norm": esch, tag + "_tau": tau, tag + "_floor": fl, tag + "_nu": nu,
            tag + "_err_over_tau": (esch / tau) if tau else None}


def rows(a):
    allrows = []
    for cid in C.cases():
        f = C.fam(cid)
        c = P.case(cid)
        mj = R.rjson(os.path.join(a.out, "measure", "%s.json" % cid), {}) or {}
        st = R.rjson(os.path.join(a.out, "inputs", "start_%s.json" % cid), {}) or {}
        rl = C.runs(cid)
        Nref = [n for n, lg in rl if lg == "ref"][0]
        Nref2 = ([n for n, lg in rl if lg == "ref2"] or [None])[0]
        prev = None
        res = {}
        for N, leg in rl:
            d = C.tdir(a.out, C.task(cid, N))
            m = R.rjson(os.path.join(d, "meta.json"), {}) or {}
            dt = f["span"] / N
            row = dict(case=cid, dim=c["dim"], family=c["fam"], law=c["law"], coefficient=m.get("coef"),
                       grid="x".join(str(v) for v in (m.get("grid") or [])), N=N, dt=dt, dt_repr=repr(dt), span=f["span"],
                       t0=f["t0"], leg=leg, exit_rule="ON (B = 19)",
                       dt_spec=(f["dt_spec"][list(C.probe_N(cid)).index(N)] if leg == "probe" else None),
                       dt_ratio_to_previous=(dt / (f["span"] / prev)) if (leg == "probe" and prev) else None,
                       CFL=(mj.get("CFL") or {}).get(str(N)), CFL_definition=mj.get("cfl_def"),
                       D=(mj.get("D") or {}).get(str(N)), D_method=mj.get("rho_heat_method"),
                       rho_heat=mj.get("rho_heat"), start_state=st.get("path"), start_sha256=st.get("sha256"),
                       start_source=st.get("source_run"), tree=m.get("tree"))
            if leg == "probe":
                prev = N
            if skipped(a.out, C.task(cid, N)):
                row["status"] = "not run: the case stopped at the first dt (more than half of the steps fell back)"
                allrows.append(row)
                continue
            if os.path.isdir(os.path.join(d, "seg_00")):
                s = ST.stats_hl(d)
                row.update(s)
            if os.path.isfile(os.path.join(d, "fail.json")):
                row["status"] = "failed: %s" % ((R.rjson(os.path.join(d, "fail.json"), {}) or {}).get("err") or
                                                (R.rjson(os.path.join(d, "fail.json"), {}) or {}).get("why"))
            elif not os.path.isfile(os.path.join(d, "end.json")):
                row["status"] = "not finished"
            pe = end_state(a.out, cid, N)
            row["end_state"] = pe
            row["end_state_sha256"] = R.sha(pe) if pe else None
            if leg == "probe":
                row.update(err_cols(a.out, cid, N, Nref, "err"))
            elif leg == "ref" and Nref2:
                row.update(err_cols(a.out, cid, N, Nref2, "refcheck"))
            if leg == "probe" and Nref2:
                row.update(err_cols(a.out, cid, N, Nref2, "err_vs_ref2"))
            R.wjson(os.path.join(d, "probe_meta.json"), {k: v for k, v in row.items() if not k.startswith("all_")})
            allrows.append(row)
            if leg == "probe":
                res[N] = dict(row, status=("ok" if row.get("status") == "ok" else row.get("status")))
        dec = R.rjson(os.path.join(a.out, "decide", "%s.json" % cid), {}) or {}
        w = SR.window(res)
        R.wjson(os.path.join(a.out, "report", "search_%s.json" % cid),
                dict(case=cid, span=f["span"], probe_N=list(C.probe_N(cid)), decision=dec, window_N=w,
                     window_dt=[f["span"] / n for n in w], ladder7=SR.ladder7(w, f["span"]),
                     flags=(["case stopped at the first dt (fallback > 1/2)"] if dec.get("decision") == "stop" else []) +
                           (["no window (mean >= 5 and fallback <= 1/2) among the probed dt"] if not w else []),
                     note="measurement only (spec Part C): the window and ladder are information, not a campaign ladder"))
    keys = []
    for r in allrows:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(os.path.join(a.out, "report"), exist_ok=True)
    with open(os.path.join(a.out, "report", "probe_rows.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in allrows:
            wr.writerow(r)
    say("rows: %d rows -> report/probe_rows.csv" % len(allrows))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "measure", "mchild", "pool", "child", "rows"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(stage=stage, measure=measure, mchild=mchild, pool=pool, child=child, rows=rows)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
