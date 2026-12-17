"""is_pool.py -- the in-solver screen's CPU phases and work queue (ht_pool's rules; pure python + numpy, no jax).
RUN layout: RUN/arm_HERM, RUN/arm_LPWs2, RUN/arm_Ws0, RUN/arm_Ws2, RUN/ref  (each a pa-shaped RUN: scaled.json,
inputs/herm_scheme_options.json, runs/<case>/rung<i> | ref_<leg>); RUN/smoke/... (the GPU smoke, same layout).
Phases
  stage   --run RUN [--smoke] [--opts-json F]   scaled.json per sub-RUN (coef = kappa0, nu = 1e-6, the case's rungs),
          the production locked-HERM options record (lk_valid.herm_opts_record, as pa_run.stage / ht_pool.stage), the
          task list -> RUN/is_stage[_smoke].json
  pool    --run RUN --ckpt-dir D [--smoke]   pa_run.pool's packing rule: per task memory fraction = MEM_MARGIN x peak /
          card + MEM_PAD_MIB / card (peak by dimension, raised to the largest peak a finished task of that dimension
          recorded), launch while the fractions sum <= CARD_FRAC and fewer than IS_WORKERS (<= 6) processes run; queue =
          the reference legs first, then every run, longest first; resumable (end.json / fail.json = done; a task whose
          child crashed 3 times without a marker is skipped and recorded); TERM -> children TERM -> rc 75 (requeue).
          Smoke (--smoke): per dimension the stored lab step's rung (T2: to that step + 1), 4 arms, HERMES --check, and a
          short reference leg; IS_TEST_TEND per task.
  errors  --run RUN   the FULL per-(case, grid, dt) x arm table: error at mid-window and window end (long runs: t 2, 4, 6,
          8) vs the reference leg h2 at the SAME tau: rel L2 of the whole state, rel L2 per field, scheme norm |w e| (w =
          the run's norm_w.npy, e6 Norm); the reference floor (8/7)|u_h - u_h2| / |u_h2| and whether it is >= 10x below
          the finest rung's error; per step: passes, fallbacks, pieces, fires, n_f n_J n_H n_L n_S cost_C (start steps
          excluded), cost with the net priced at the measured fire time, plain wall (packed: flagged); failures and
          blow-ups as results -> RUN/report/table_full.csv / table_full.md (+ aggregates as a footnote)
Exit 0 ok; 2 refused; 4 a task failed; 75 stopped on TERM."""
import argparse
import csv
import glob
import json
import math
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
PA = os.path.join(S5, "paper_anchored_herm_20261206")
HT = os.path.join(S5, "hermes_test_eqs_20261207")
for _d in (HERE, HT, PA):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import is_spec as GS  # noqa: E402

PY = sys.executable
IS_RUN = os.path.join(HERE, "is_run.py")
NPROC_MAX = 6                   # >= 2.5 cores per worker on 16 CPUs (spec)
CARD_FRAC = 0.90                # pa_run.CARD_FRAC
MEM_MARGIN = 2.0                # pa_run.MEM_MARGIN
MEM_PAD_MIB = 1024.0            # pa_run.MEM_PAD_MIB
MAX_CRASH = 3
PEAK = {2: 0.31e9, 3: 1.57e9}   # measured: 2-D slab 64^2 (rc / tg2 sweeps 0.27-0.31 GB), 3-D 64^3 (ht smoke 1.57 GB)
S_STEP = {2: 0.3, 3: 0.8}       # ordering only (ht_pool S_STEP R / K)
S_RK3 = {2: 0.01, 3: 0.021}     # ordering only (ht_pool S_RK3 R / K)
STOP = {"flag": False}
SMOKE_STEP = {   # the stored lab step of T2 per dimension: (case, rung index, tau of the stored step, steps after the start)
    2: ("TG2k0p4_64", 0, 1.2870275516198666, 9),
    3: ("TGVk0p4_64", 0, None, 5),
}
SMOKE_REF_STEPS = 20


def say(m):
    print("[is_pool %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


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


def sub_run(run, arm):
    return os.path.join(run, "ref" if arm == "REF" else "arm_%s" % arm)


def tdir(run, arm, task):
    k, cid, x = task.split(":")
    return os.path.join(sub_run(run, arm), "runs", cid, ("rung%s" % x) if k == "herm" else ("ref_%s" % x))


def dim_of(task):
    return GS.g(task.split(":")[1])["dim"]


# ------------------------------------------------------------------------------------------------ task lists
SMOKE_MIN_STEPS = int(os.environ.get("IS_SMOKE_MIN_STEPS", "20"))


def smoke_tasks():
    """[(arm, task, IS_TEST_TEND, IS_TEST_SAVES)]: per dimension the lab step's rung to that step + 1 dt, 4 arms; + one
    short h reference leg (SMOKE_REF_STEPS of the leg's h)"""
    out = []
    dims = (3, 2)
    if os.environ.get("IS_SMOKE_DIMS"):                  # laptop tests only: e.g. '2'
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("is_pool: IS_SMOKE_DIMS is a laptop-test switch; refused inside Slurm")
        dims = tuple(int(v) for v in os.environ["IS_SMOKE_DIMS"].split(","))
    for dim in dims:
        cid, i, tS, n = SMOKE_STEP[dim]
        c = GS.g(cid)
        dt = GS.g_rungs(cid)[i][1]
        tau = (tS - c["t0"]) if tS is not None else (n + 3) * dt
        tau = int(round(tau / dt)) * dt
        for arm in GS.ARMS:
            # to >= SMOKE_MIN_STEPS main steps after the 3 start steps (T5: 20 steps per family), saving the stored step
            out.append((arm, "herm:%s:%d" % (cid, i), max(tau + dt, (SMOKE_MIN_STEPS + 3.5) * dt), repr(tau)))
        out.append(("REF", "ref:%s:h" % cid, None, None))
    return out


def all_tasks(smoke):
    if smoke:
        return smoke_tasks()
    return [(arm, t, None, None) for arm, t in GS.job_tasks()]


def est_s(task):
    k, cid, x = task.split(":")
    dim = GS.g(cid)["dim"]
    if k == "herm":
        return GS.g_rungs(cid)[int(x)][3] * S_STEP[dim]
    c = GS.g(cid)
    h = min(min(r[1] for r in GS.g_rungs(cid)) / 4.0, 0.6134 * c["h_rk3"])      # 0.8 sqrt 3 / (0.9 x 2.51 / h_RK3)
    return GS.ref_tau_end(cid) / h * (2 if x == "h2" else 1) * S_RK3[dim]


# ------------------------------------------------------------------------------------------------ stage
def stage(a):
    tag = "smoke" if a.smoke else "full"
    res = dict(ok=True, why=[], smoke=bool(a.smoke))
    if a.opts_json:
        ho, src = rjson(a.opts_json), a.opts_json
    else:
        sys.path.insert(0, os.path.join(S5, "lecoanet_kh2d"))
        import lk_valid as LV
        src = os.environ.get("IS_HERM_OPTS_SRC", LV.HERM_OPTS_SRC)
        ho = LV.herm_opts_record(src)
    if not (ho and ho.get("scheme_options")):
        res["ok"] = False
        res["why"].append("no production locked-HERM scheme_options record (%s)" % src)
    tasks = all_tasks(a.smoke)
    run = os.path.join(a.run, "smoke") if a.smoke else a.run
    for arm in sorted({t[0] for t in tasks}):
        d = sub_run(run, arm)
        sc = rjson(os.path.join(d, "scaled.json"), {}) or {}
        for cid in GS.ORDER:
            sc.setdefault(cid, dict(coef_final=GS.coef_of(cid), nu_final=1e-6, rungs=GS.g_rungs(cid), family="G",
                                    t0_abs=GS.g(cid)["t0"], clock="tau = t - t0", start=GS.g(cid)["start_path"],
                                    start_sha256=GS.g(cid)["start_sha256"], dt_rule=GS.g(cid)["dt_rule"],
                                    peak_bytes=PEAK[GS.g(cid)["dim"]]))
        wjson(os.path.join(d, "scaled.json"), sc)
        if ho:
            p = os.path.join(d, "inputs", "herm_scheme_options.json")
            if not os.path.isfile(p):
                wjson(p, ho)
    import pa_run as R
    res.update(n_tasks=len(tasks), tasks=[list(t) for t in tasks], metric_version=R.metric_version(), opts_src=src,
               runs_per_arm={arm: sum(1 for t in tasks if t[0] == arm) for arm in GS.ARMS},
               held=GS.HELD, nets=GS.NETS)
    wjson(os.path.join(a.run, "is_stage_%s.json" % tag), res)
    if res["ok"]:
        wjson(os.path.join(a.run, "done", "phase_stage_%s.json" % tag), dict(ok=True))
    say("stage %s: %s, %d tasks %s" % (tag, "OK" if res["ok"] else "REFUSED", len(tasks), res["why"]))
    return 0 if res["ok"] else 2


# ------------------------------------------------------------------------------------------------ pool
def card_mib():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        return float(o.decode().split()[0])
    except Exception:  # noqa: BLE001
        return float(os.environ.get("PA_CARD_MIB", "46068"))


def observed_peak(run, dim):
    best = 0
    for p in glob.glob(os.path.join(run, "*", "runs", "*", "*", "end.json")) + glob.glob(
            os.path.join(run, "*", "runs", "*", "*", "seg_*", "end.json")):
        parts = p.split(os.sep)
        cid = parts[-3] if parts[-2].startswith(("rung", "ref_")) else parts[-4]
        if cid in GS.G_CASES and GS.g(cid)["dim"] == dim:
            best = max(best, int((rjson(p, {}) or {}).get("peak_bytes") or 0))
    return best


def child_cmd(run, arm, task, ckpt, check):
    if arm == "REF":
        return [PY, "-B", IS_RUN, "ref", "--out", sub_run(run, arm), "--task", task]
    cmd = [PY, "-B", IS_RUN, "child", "--arm", arm, "--ckpt-dir", ckpt]
    if check and arm != "HERM":
        cmd.append("--check")
    return cmd + ["--out", sub_run(run, arm), "--task", task]


def _term(*_a):
    STOP["flag"] = True


def pool(a):
    tag = "smoke" if a.smoke else "full"
    if not (rjson(os.path.join(a.run, "done", "phase_stage_%s.json" % tag), {}) or {}).get("ok"):
        raise SystemExit("is_pool: stage %s not ok" % tag)
    run = os.path.join(a.run, "smoke") if a.smoke else a.run
    card = card_mib()
    nproc = min(NPROC_MAX, int(os.environ.get("IS_WORKERS", NPROC_MAX)))
    check = os.environ.get("IS_CHECK", "1") != "0"
    log_p = os.path.join(a.run, "log", "pool_%s.jsonl" % tag)
    os.makedirs(os.path.dirname(log_p), exist_ok=True)
    crashes = {}
    for line in (open(log_p) if os.path.isfile(log_p) else []):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("rc") not in (0, 75, None) and not r.get("stopped"):
            crashes[(r["arm"], r["task"])] = crashes.get((r["arm"], r["task"]), 0) + 1
    allt = all_tasks(a.smoke)
    order = sorted(allt, key=lambda x: (0 if x[0] == "REF" else 1, -est_s(x[1])))

    def done(arm, t):
        d = tdir(run, arm, t)
        return os.path.isfile(os.path.join(d, "end.json")) or os.path.isfile(os.path.join(d, "fail.json"))
    todo, skipped = [], []
    for arm, t, tend, saves in order:
        if done(arm, t):
            continue
        if crashes.get((arm, t), 0) >= MAX_CRASH:
            skipped.append(dict(arm=arm, task=t, crashes=crashes[(arm, t)]))
            continue
        todo.append((arm, t, tend, saves))
    if skipped:
        wjson(os.path.join(a.run, "done", "skipped_%s.json" % tag), skipped)
    peaks = {dm: max(PEAK[dm], observed_peak(run, dm)) for dm in PEAK}
    signal.signal(signal.SIGTERM, _term)
    running = {}
    plan = []
    say("pool %s: %d tasks to run (%d skipped), card %.0f MiB, %d workers, peaks %s" % (tag, len(todo), len(skipped),
                                                                                       card, nproc, peaks))
    while todo or running:
        for key, (p, fr, fh) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                fh.close()
                del running[key]
                with open(log_p, "a") as f2:
                    f2.write(json.dumps(dict(arm=key[0], task=key[1], rc=rc, stopped=STOP["flag"],
                                             utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
                dm = dim_of(key[1])
                peaks[dm] = max(peaks[dm], observed_peak(run, dm))
        if STOP["flag"]:
            for key, (p, fr, fh) in running.items():
                p.send_signal(signal.SIGTERM)
            for key, (p, fr, fh) in running.items():
                p.wait()
            return 75
        used = sum(fr for _, fr, _ in running.values())
        for item in list(todo):
            arm, t, tend, saves = item
            if len(running) >= nproc:
                break
            fr = min(CARD_FRAC, MEM_MARGIN * peaks[dim_of(t)] / (card * 2 ** 20) + MEM_PAD_MIB / card)
            if used + fr > CARD_FRAC:
                continue
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr)
            if a.smoke:
                env.update(IS_SMOKE_JOB="1", PA_SMOKE_JOB="1")
                if tend is not None:
                    env["IS_TEST_TEND"] = repr(tend)
                    env["IS_TEST_SAVES"] = saves
                else:
                    c = GS.g(t.split(":")[1])
                    env["IS_TEST_TEND"] = repr(SMOKE_REF_STEPS * 0.6134 * c["h_rk3"])
            log = os.path.join(a.run, "log", "task_%s_%s_%s.log" % (tag, arm, t.replace(":", "_")))
            fh = open(log, "a")
            p = subprocess.Popen(child_cmd(run, arm, t, a.ckpt_dir, check), env=env, stdout=fh,
                                 stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(S5)))
            running[(arm, t)] = (p, fr, fh)
            used += fr
            todo.remove(item)
            plan.append(dict(arm=arm, task=t, frac=fr, utc=time.strftime("%FT%TZ", time.gmtime())))
            wjson(os.path.join(a.run, "log", "packing_%s.json" % tag), dict(card_mib=card, workers=nproc, launched=plan))
        time.sleep(float(os.environ.get("IS_POOL_POLL_S", "10")))
    bad = [dict(arm=arm, task=t) for arm, t, _, _ in allt if not os.path.isfile(os.path.join(tdir(run, arm, t), "end.json"))]
    wjson(os.path.join(a.run, "done", "phase_pool_%s.json" % tag), dict(ok=not bad, not_finished=bad, skipped=skipped))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ errors / table
def _ref_state(np, run, cid, leg, tau):
    import is_run as IR
    p = IR.ref_file(os.path.join(sub_run(run, "REF"), "runs", cid, "ref_%s" % leg), tau)
    return np.load(p) if os.path.isfile(p) else None


def _metrics(np, u, r, w):
    e = u[:5] - r[:5]
    out = dict(rel_l2=float(np.linalg.norm(e) / np.linalg.norm(r[:5])),
               scheme_norm=(float(np.linalg.norm((w * e).ravel())) if w is not None else None))
    for i, f in enumerate(("rho", "rho_u", "rho_v", "rho_w", "E")):
        nr = float(np.linalg.norm(r[i]))
        out["rel_l2_%s" % f] = float(np.linalg.norm(e[i])) / nr if nr > 1e-300 else None
        out["abs_l2_%s" % f] = float(np.linalg.norm(e[i]))
    out["finite"] = bool(np.all(np.isfinite(u)))
    return out


def _steps(d):
    recs = []
    for s in sorted(glob.glob(os.path.join(d, "seg_*"))):
        p = os.path.join(s, "steps.jsonl")
        for line in (open(p) if os.path.isfile(p) else []):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    return recs


def _arm_info(d):
    fires, checked, maxrel, failed, pieces = 0, 0, 0.0, 0, 0
    for p in sorted(glob.glob(os.path.join(d, "seg_*", "ht_arm.json"))):
        j = rjson(p, {}) or {}
        fv = j.get("fires")                       # ht_arm.json: {"fires": n, "gate_open": .., "no_dprev": ..} per segment
        fires += int((fv.get("fires") if isinstance(fv, dict) else fv) or 0)
        ch = j.get("check") or {}
        checked += int(ch.get("checked") or 0)
        maxrel = max(maxrel, float(ch.get("max_rel") or 0.0))
        failed += int(ch.get("failed") or 0)
        pieces += int(((j.get("fires_by_kind") or {}).get("piece")) or 0)
    return dict(fires=fires, fires_in_pieces=pieces, check_fires=checked, check_max_rel=maxrel, check_failed=failed)


def _cost(recs):
    st = [r for r in recs if not r.get("start")]
    n = len(st)

    def s(k):
        return sum(float(r.get(k) or 0.0) for r in st)
    out = dict(n_steps_rec=n, n_start_rec=len(recs) - n)
    for k in ("n_f", "n_J", "n_H", "n_L", "n_S", "cost_C", "wall_s"):
        out[k + "_per_step"] = s(k) / n if n else None
    out["passes_per_step"] = s("npass") / n if n else None
    out["passes_max"] = max([int(r.get("npass") or 0) for r in st] or [0])
    out["fallback_steps"] = sum(1 for r in st if r.get("substep_fallback"))
    out["pieces_total"] = sum(int(r.get("nsub") or 0) for r in st if r.get("substep_fallback"))
    out["exit_acted_steps"] = sum(1 for r in st if r.get("exit_acted"))
    return out


def errors(a):
    import numpy as np
    run = a.run
    price = {cid: rjson(os.path.join(run, "timing", "is_price_%s.json" % cid), {}) or {} for cid in GS.ORDER}
    rows, floors, walls = [], {}, {}
    for cid in GS.ORDER:
        for i, rg in enumerate(GS.g_rungs(cid)):
            for kind, tau in zip(GS.save_kinds(cid, i)[1:], GS.save_taus(cid, i)[1:]):
                rh, rh2 = _ref_state(np, run, cid, "h", tau), _ref_state(np, run, cid, "h2", tau)
                fl = (8.0 / 7.0) * float(np.linalg.norm(rh[:5] - rh2[:5]) / np.linalg.norm(rh2[:5])) if (
                    rh is not None and rh2 is not None) else None
                floors[(cid, repr(tau))] = fl
                for arm in GS.ARMS:
                    d = tdir(run, arm, "herm:%s:%d" % (cid, i))
                    end = rjson(os.path.join(d, "end.json"), None)
                    fail = rjson(os.path.join(d, "fail.json"), None)
                    meta = rjson(os.path.join(d, "meta.json"), {}) or {}
                    row = dict(case=cid, dim=GS.g(cid)["dim"], grid="64^3" if GS.g(cid)["dim"] == 3 else "64^2 (slab x5)",
                               role=GS.g(cid)["role"], rung=i, N=rg[0], dt=rg[1], long=GS.is_long(cid, i), at=kind,
                               tau=tau, t_abs=GS.g(cid)["t0"] + tau, arm=GS.ARM_NAMES[arm], exit_rule="ON",
                               status=(end or {}).get("status") or ((fail or {}).get("status") or ("failed" if fail else
                                                                                                  "not run")),
                               fail_reason=(fail or {}).get("err") or (fail or {}).get("why"), ref_floor=fl)
                    f = os.path.join(d, "state_t%s.npy" % GS.tag(tau))
                    wp = os.path.join(d, "norm_w.npy")
                    if os.path.isfile(f) and rh2 is not None:
                        u = np.load(f)
                        row.update(_metrics(np, u, rh2, np.load(wp) if os.path.isfile(wp) else None))
                        row["blowup"] = not row["finite"]
                    elif fail:
                        row["blowup"] = "inadmissible" in str(fail) or "nan" in str(fail).lower()
                    recs = _steps(d)
                    row.update(_cost(recs))
                    ai = _arm_info(d)
                    row.update(ai)
                    ns = row.get("n_steps_rec") or 0
                    row["fires_per_step"] = ai["fires"] / ns if ns else None
                    pr = (((price.get(cid) or {}).get("arms") or {}).get(arm) or {}).get("price_f_per_fire")
                    row["price_f_per_fire"] = pr
                    row["cost_per_step_with_net"] = (row["cost_C_per_step"] + (row["fires_per_step"] or 0.0) * pr) if (
                        row.get("cost_C_per_step") is not None and pr is not None) else None   # no price: not recorded
                    if arm == "HERM" and row.get("cost_C_per_step") is not None:
                        row["cost_per_step_with_net"] = row["cost_C_per_step"]
                    import is_wall as IW                 # cumulative wall over all segments (16 Dec requirement)
                    wl = IW.run_wall(d, run)
                    row.update(wall_total_s=wl["wall_total_s"], wall_steps_total=wl["n_steps_total"],
                               wall_s_per_step_cum=wl["s_per_step"], wall_segments=wl["n_segments"],
                               wall_gpus=";".join(wl["gpus"]), wall_check_ratio_ok=wl["check_ratio_ok"],
                               wall_check_slurm_ok=wl["check_slurm_ok"])
                    walls.setdefault(d, wl)
                    row["wall_packed"] = True
                    row["h_rk3"] = meta.get("h_rk3")
                    rows.append(row)
    # the floor check: >= 10x below the finest window rung's error (each arm, window end) / long: the long rung's own
    for r in rows:
        fl = r.get("ref_floor")
        same = [x for x in rows if x["case"] == r["case"] and x["arm"] == r["arm"] and x["at"] == r["at"]
                and x.get("rel_l2") is not None and x["long"] == r["long"]]
        if r["long"]:
            target = r.get("rel_l2")
        else:
            fin = max([x["N"] for x in same] or [None]) if same else None
            target = next((x["rel_l2"] for x in same if x["N"] == fin), None)
        r["floor_10x_below_finest"] = (fl is not None and target is not None and fl * 10.0 <= target)
    os.makedirs(os.path.join(run, "report"), exist_ok=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(os.path.join(run, "report", "table_full.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.6g" % v if isinstance(v, float) else v) for k, v in r.items()})
    wjson(os.path.join(run, "report", "wall_segments.json"), walls)
    write_md(run, rows)
    say("errors: %d rows -> %s" % (len(rows), os.path.join(run, "report", "table_full.csv")))
    return 0


def _g(v, f="%.3g"):
    return "-" if v is None else (f % v if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))


def write_md(run, rows):
    L = ["# In-solver screen: full table (every case, grid, dt, save time, arm)", "",
         "Error = rel L2 of the whole state vs the SSP-RK3 reference (leg h/2) at the same time; scheme = |w e| (e6 Norm, "
         "w of the run); floor = (8/7)|u_h - u_h2|/|u_h2|; floor ok = floor >= 10x below the finest rung's error. Cost per "
         "step = cost_C (n_f + n_J + 0.5 n_L + 5 n_S, start steps excluded) + fires per step x the measured price of one "
         "fire in f. Wall per step = the summed segment walls / the summed segment steps (is_wall.run_wall: every requeue segment, redone steps included; runs packed on one card). Exit rule ON for all arms.", "",
         "| case | d | role | N | dt | at | t | arm | status | rel L2 | scheme | floor | floor ok | passes/step | max passes "
         "| fallback steps | fires/step | cost/step | wall s/step | blow-up |",
         "|" + "---|" * 20]
    for r in rows:
        L.append("| %s | %d | %s | %s | %.6g | %s | %.4f | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["case"], r["dim"], r["role"], r["N"], r["dt"], r["at"], r["t_abs"], r["arm"], r["status"],
            _g(r.get("rel_l2")), _g(r.get("scheme_norm")), _g(r.get("ref_floor")), _g(r.get("floor_10x_below_finest")),
            _g(r.get("passes_per_step"), "%.2f"), _g(r.get("passes_max")), _g(r.get("fallback_steps")),
            _g(r.get("fires_per_step"), "%.2f"), _g(r.get("cost_per_step_with_net"), "%.1f"),
            _g(r.get("wall_s_per_step_cum"), "%.2f"), _g(r.get("blowup"))))
    L += ["", "Footnote (aggregates only after the full table): window-end median rel L2 per arm over all rows with a "
          "result: " + ", ".join("%s %s" % (arm, _g(_median([r["rel_l2"] for r in rows if r["arm"] == arm and
                                                               r["at"] == "end" and r.get("rel_l2") is not None])))
                                 for arm in GS.ARM_NAMES.values()), "",
          "Held / not in this job: " + "; ".join(GS.HELD.values())]
    with open(os.path.join(run, "report", "table_full.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def _median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "pool", "errors"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--opts-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    a = ap.parse_args(argv)
    return dict(stage=stage, pool=pool, errors=errors)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
