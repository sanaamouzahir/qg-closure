"""ht_pool.py -- the HERMES-vs-HERM test jobs' CPU phases and work queue (FINAL PLAN, 7 Dec 2026).  Pure python + numpy
(no jax): the children are ht_run.py processes (pa_run machinery, families bound in memory).
RUN layout (one pa-shaped RUN per arm + one for the references):
    RUN/arm_HERM, RUN/arm_N2C, RUN/arm_N2W, RUN/ref   each: scaled.json, inputs/herm_scheme_options.json, runs/<case>/...
    RUN/plain  (smoke only: HERM through pa_run with the families bound and NOTHING else = the identity reference)
Phases
  stage   --run RUN --job 1|2 [--smoke] [--k-flux stock|smooth] [--opts-json F]   scaled.json per RUN (the case's coef /
          nu / rungs / family / k_flux), the production locked-HERM options record (lk_valid.herm_opts_record, as
          pa_run.stage; --opts-json: a local copy for laptop tests), the task list -> RUN/ht_stage_job<J>.json
  pool    --run RUN --job J --ckpt-dir D [--smoke]   pa_run.pool's rule: per task memory fraction = MEM_MARGIN x peak / card
          + MEM_PAD_MIB / card (peak = the family's measured smoke peak, raised to the largest peak a finished task of
          the family recorded), launch while the fractions sum <= CARD_FRAC and <= NPROC_MAX processes; queue = group 0
          (job 1: C0 HERMES x 5 rungs x 2 arms + C0 HERM CFL 0.65 + U x 3 arms + U's references) FIRST and NEVER
          overtaken (nothing else starts while one of them waits for memory), then group 1 (R / K), longest first
          within a group (HT_ORDER 'c0:r:u': family blocks in that order, the first block never overtaken); resumable (a task with end.json or fail.json is done; a task whose child crashed 3 times
          without a marker is skipped and recorded); every task's log appended (RUN/log/task_<arm>_<task>.log); TERM
          -> children TERM -> rc 75 (the job requeues itself).  Smoke: the short tasks of smoke_tasks(), each with its
          PA_TEST_TEND (PA_SMOKE_JOB=1).
  errors  --run RUN --job J [--c0-run DIR]   rel L2 of every arm's state against the case's reference leg h2 at
          t 2, 4, 6, 8, + the reference floor (8/7)|u_h - u_h2| / |u_h2| (pa_run.errors' formulas; scheme norm not
          computed, as pa's); C0: the reference AND HERM rungs 0..3 are read from the reused campaign RUN (--c0-run,
          read-only) -> RUN/report/errors_job<J>.json / .csv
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
SI = os.path.dirname(os.path.dirname(S5))
PA = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (HERE, PA):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import ht_spec as HS  # noqa: E402

PY = sys.executable
HT_RUN = os.path.join(HERE, "ht_run.py")
PA_RUN = os.path.join(PA, "pa_run.py")
NPROC_MAX = 9                    # pa_run.NPROC_MAX
CARD_FRAC = 0.90                 # pa_run.CARD_FRAC
MEM_MARGIN = 2.0                 # pa_run.MEM_MARGIN
MEM_PAD_MIB = 1024.0             # pa_run.MEM_PAD_MIB
MAX_CRASH = 3
# measured peaks (bytes): C0 / U 256 x 512 x 5: ht smoke 32110605 C0 2.81 GB; K 64^3: ht smoke A1 1.57 GB; R 64 x 128 x 5:
# the rc sweep 0.31 GB (PLAN FINAL table); raised at run time to the largest peak a finished task of the family recorded
PEAK = {"C": 2.81e9, "U": 2.81e9, "K": 1.57e9, "R": 0.31e9}
S_STEP = {"C": 3.5, "U": 3.5, "K": 0.8, "R": 0.3}            # ordering only (smoke s/step, shared card)
S_RK3 = {"C": 0.058, "U": 0.058, "K": 0.021, "R": 0.01}
STOP = {"flag": False}
C0_CAMPAIGN = "/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm/campaign_2d_2"


def say(m):
    print("[ht_pool %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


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


def arm_run(run, arm):
    return os.path.join(run, {"REF": "ref", "PLAIN": "plain", "HREF": "href"}.get(arm, "arm_%s" % arm))   # + arm_Z0


def tdir(run, arm, task):
    k, cid, x = task.split(":")
    if k == "href":                         # K / U self-reference legs = pa HERM tasks herm:<case>:<n_ladder> / +1
        return os.path.join(arm_run(run, "HREF"), "runs", cid, "rung%d" % HS.href_idx(cid, x))
    return os.path.join(arm_run(run, arm), "runs", cid, ("rung%s" % x) if k == "herm" else ("ref_%s" % x))


# ------------------------------------------------------------------------------------------------ smoke task list
SMOKE = {1: [("C0", 4, 0.05), ("U0", 0, 0.1), ("R0p01", 0, 0.05)],
         2: [("K0p048", 14, 0.1), ("K0p006", 9, 0.3)]}       # first rung of each job: one WITH fallbacks
SMOKE_REF_TEND = 0.02
SMOKE_HREF = {1: ("U0", 20 * 2.0 / 14480), 2: ("K0p048", 20 * 2.0 / 18884)}   # one short href pair: 20 steps of h_ref = 40
#                                                                   of h_ref / 2 (same end t)


def smoke_tasks(job):
    """[(group, arm, task, tend)]: three arms per short rung + the identity reference (PLAIN = pa_run's child with the
    families bound only, no recorder / scheme binding) + one short reference leg per new family"""
    out = []
    lst = SMOKE[job]
    ov = os.environ.get("HT_SMOKE_LIST")         # laptop tests only: 'cid:rung:tend,...' (coarse grids need finer rungs)
    if ov:
        if os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("ht_pool: HT_SMOKE_LIST is a laptop-test switch; refused inside Slurm")
        lst = [(c, int(r), float(t)) for c, r, t in (x.split(":") for x in ov.split(","))]
    for j, (cid, r, tend) in enumerate(lst):
        # the FIRST smoke rung of a job is a rung WITH fallbacks: + the zero-corrector arm Z0 (c = 0, gate evaluated)
        for arm in HS.ARMS + ("PLAIN",) + (("Z0",) if j == 0 else ()):
            out.append((0, arm, "herm:%s:%d" % (cid, r), tend))
        if HS.is_new(cid) and HS.fam_of(cid) not in HS.HREF_FAMS and not any(t[2] == "ref:%s:h" % cid for t in out):
            out.append((0, "REF", "ref:%s:h" % cid, SMOKE_REF_TEND))
    if job in SMOKE_HREF and (not ov or os.environ.get("HT_SMOKE_HREF")):
        cid, tend = SMOKE_HREF[job]              # + the finest test rung (N1810 = 4 h_ref) to the same t: the 3rd point
        nl = HS.n_ladder(HS.fam_of(cid))
        if HS.fam_of(cid) == "K" and os.environ.get("HT_K_START", "window") == "window":
            tend = 20 * HS.k_rungs(cid)[nl][1]     # the windowed K clock: 20 h_ref = 40 h_ref / 2 = 5 dt_N1810
        fin = "herm:%s:%d" % (cid, nl - 1)
        if any(t[1] == "HERM" and t[2] == fin and t[3] != tend for t in out):
            raise SystemExit("ht_pool: smoke list already runs %s to another end time" % fin)
        out = [(0, "HREF", "href:%s:%s" % (cid, leg), tend) for leg in ("h", "h2")] +             ([] if any(t[1] == "HERM" and t[2] == fin for t in out) else [(0, "HERM", fin, tend)]) + out
    return out


def all_tasks(job, smoke):
    if smoke:
        return smoke_tasks(job)
    return [(g, arm, t, None) for g, arm, t in HS.job_tasks(job)]


def job_case_ids(job, smoke):
    return sorted({t[2].split(":")[1] for t in all_tasks(job, smoke)})


# ------------------------------------------------------------------------------------------------ stage
def scaled_entry(cid, k_flux, k_start="window"):
    fam = HS.fam_of(cid)
    if cid == "C0":
        coef = HS._P.coef_estimate("C0")
        e = dict(coef_final=coef, nu_final=HS._P.nu_of("C0", coef), rungs=HS.rungs("C"), family="C",
                 note="pa C0 (coef = pa_spec.coef_estimate('C0') = 2e-5, nu 2e-5, = the campaign's scaled.json C0); "
                      "rungs nominal at s0 = 1 + sqrt(gamma P0): the child re-measures s0 (pa_run.child_herm)")
    else:
        coef = HS.coef_of(cid)
        e = dict(coef_final=coef, nu_final=HS.nu_of(cid, coef), rungs=HS.rungs(fam), family=fam,
                 note=HS.NEW_FAM[fam]["paper"])
        if fam == "K":
            e["k_start"] = k_start
            e["nu_note"] = "K: nu_final = the case's constant dynamic viscosity mu 1e-6 (case file)"
            if k_start == "window":                  # Sanaa 7 Dec: from the windowed runs' developed start
                e.update(rungs=HS.k_rungs(cid), k_flux="smooth (record d) + spos 0.5", start=HS.K_START[cid],
                         t0_abs=HS.k_t0(cid), clock="tau = t - t0", t_save_tau=list(HS.k_tsave(cid)))
            else:
                e["k_flux"] = k_flux
    e.update(peak_bytes=PEAK[fam], herm_s_per_step=S_STEP[fam], rk3_s_per_step=S_RK3[fam], ck_every=[
        HS.ck_every(r[1]) for r in e["rungs"]] if fam != "C" else None)
    return e


def stage(a):
    res = dict(ok=True, why=[], job=a.job, smoke=bool(a.smoke), k_flux=a.k_flux)
    if a.opts_json:
        ho = rjson(a.opts_json)
        src = a.opts_json
    else:
        sys.path.insert(0, os.path.join(S5, "lecoanet_kh2d"))
        import lk_valid as LV
        src = os.environ.get("HT_HERM_OPTS_SRC", LV.HERM_OPTS_SRC)
        ho = LV.herm_opts_record(src)
    if not (ho and ho.get("scheme_options")):
        res["ok"] = False
        res["why"].append("no production locked-HERM scheme_options record (%s)" % src)
    cids = job_case_ids(a.job, a.smoke)
    tasks = all_tasks(a.job, a.smoke)
    arms = sorted({t[1] for t in tasks})
    for arm in arms:
        d = arm_run(a.run, arm)
        sc = rjson(os.path.join(d, "scaled.json"), {}) or {}
        for cid in cids:
            new = scaled_entry(cid, a.k_flux, a.k_start)
            if cid in sc and sc[cid].get("k_flux") != new.get("k_flux"):
                res["ok"] = False
                res["why"].append("%s: scaled.json k_flux %s != %s (a RUN keeps one flux)" % (cid, sc[cid].get("k_flux"),
                                                                                             new.get("k_flux")))
                continue
            sc.setdefault(cid, new)
        wjson(os.path.join(d, "scaled.json"), sc)
        if ho:
            p = os.path.join(d, "inputs", "herm_scheme_options.json")
            if not os.path.isfile(p):
                wjson(p, ho)
    import pa_run as R
    res.update(cases=cids, arms=arms, n_tasks=len(tasks), tasks=[list(t) for t in tasks], metric_version=R.metric_version(),
               rungs={c: HS.rungs(HS.fam_of(c)) for c in cids}, opts_src=src,
               c0_reuse=dict(run=C0_CAMPAIGN, herm_rungs=[0, 1, 2, 3], reference=["ref_h", "ref_h2"], job=32038445))
    wjson(os.path.join(a.run, "ht_stage_job%d%s.json" % (a.job, "_smoke" if a.smoke else "")), res)
    if res["ok"]:
        wjson(os.path.join(a.run, "done", "phase_stage_job%d%s.json" % (a.job, "_smoke" if a.smoke else "")), dict(ok=True))
    say("stage job %d: %s, %d tasks, %s" % (a.job, "OK" if res["ok"] else "REFUSED", len(tasks), res["why"]))
    return 0 if res["ok"] else 2


# ------------------------------------------------------------------------------------------------ pool
def card_mib():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        return float(o.decode().split()[0])
    except Exception:  # noqa: BLE001
        return float(os.environ.get("PA_CARD_MIB", "46068"))


def observed_peak(run, fam):
    """the largest peak_bytes a finished task of the family recorded (pa_run's end.json in seg_XX / the run dir)"""
    best = 0
    for arm in HS.ARMS + ("REF", "HREF"):
        for p in glob.glob(os.path.join(arm_run(run, arm), "runs", "*", "*", "end.json")) + glob.glob(
                os.path.join(arm_run(run, arm), "runs", "*", "*", "seg_*", "end.json")):
            cid = p.split(os.sep)[-3] if os.path.basename(os.path.dirname(p)).startswith(("rung", "ref_")) else \
                p.split(os.sep)[-4]
            try:
                if HS.fam_of(cid) != fam:
                    continue
            except KeyError:
                continue
            best = max(best, int((rjson(p, {}) or {}).get("peak_bytes") or 0))
    return best


def est_s(task):
    k, cid, x = task.split(":")
    fam = HS.fam_of(cid)
    rg = HS.rungs(fam)
    if k == "herm":
        return rg[int(x)][3] * S_STEP[fam]
    if k == "href":
        return rg[HS.href_idx(cid, x)][3] * S_STEP[fam]
    h = rg[-2 if cid == "C0" else -1][1] / 4.0
    return HS.T_END / h * (2 if x == "h2" else 1) * S_RK3[fam]


ORDER_FAMS = {"c0": ("C",), "r": ("R",), "u": ("U",), "k": ("K",)}


def order_groups():
    """HT_ORDER (Sanaa 8 Dec): family blocks in run order, ':'-separated, e.g. 'c0:r:u' (C0 first, then every radiative
    task, then every uniform-Lecoanet task incl. its href legs).  Unset = the stage order (job 1: C0 + U group 0, R)"""
    v = os.environ.get("HT_ORDER", "").strip()
    if not v:
        return None
    blocks = [b.strip().lower() for b in v.replace(",", ":").split(":") if b.strip()]
    bad = [b for b in blocks if b not in ORDER_FAMS]
    if bad:
        raise SystemExit("ht_pool: HT_ORDER %r: unknown blocks %s (allowed %s)" % (v, bad, sorted(ORDER_FAMS)))
    return blocks


def queue(allt):
    """the pool's launch order: (group, -estimated seconds); with HT_ORDER the group = the family's block index (the
    FIRST block keeps pa's never-overtaken rule: group 0), every family not named goes last"""
    blocks = order_groups()
    if blocks:
        rank = {f: i for i, b in enumerate(blocks) for f in ORDER_FAMS[b]}
        allt = [(rank.get(HS.fam_of(t.split(":")[1]), len(blocks)), arm, t, tend) for g, arm, t, tend in allt]
    return sorted(allt, key=lambda x: (x[0], -est_s(x[2])))


def child_cmd(run, arm, task, ckpt, check):
    if arm == "REF":
        return [PY, "-B", HT_RUN, "ref", "--out", arm_run(run, arm), "--task", task]
    if arm == "HREF":
        return [PY, "-B", HT_RUN, "href", "--out", arm_run(run, arm), "--task", task]
    if arm == "PLAIN":                 # C0 too: its rung 4 exists only with ht_spec bound (rungs 0..3 = pa's)
        return [PY, "-B", HT_RUN, "plain", "--out", arm_run(run, arm), "--task", task]
    cmd = [PY, "-B", HT_RUN, "child", "--arm", arm, "--ckpt-dir", ckpt]
    if check and arm in ("N2C", "N2W"):
        cmd.append("--check")
    return cmd + ["--out", arm_run(run, arm), "--task", task]


def _term(*_a):
    STOP["flag"] = True


def pool(a):
    tag = "job%d%s" % (a.job, "_smoke" if a.smoke else "")
    if not (rjson(os.path.join(a.run, "done", "phase_stage_%s.json" % tag), {}) or {}).get("ok"):
        raise SystemExit("ht_pool: stage of %s not ok" % tag)
    card = card_mib()
    check = os.environ.get("HT_CHECK", "1") != "0"
    log_p = os.path.join(a.run, "log", "pool_%s.jsonl" % tag)
    crashes = {}
    for line in (open(log_p) if os.path.isfile(log_p) else []):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("rc") not in (0, 75, None) and not r.get("stopped"):
            crashes[(r["arm"], r["task"])] = crashes.get((r["arm"], r["task"]), 0) + 1
    allt = all_tasks(a.job, a.smoke)

    def done(arm, t):
        d = tdir(a.run, arm, t)
        return os.path.isfile(os.path.join(d, "end.json")) or os.path.isfile(os.path.join(d, "fail.json"))
    todo, skipped = [], []
    for g, arm, t, tend in queue(allt):
        if done(arm, t):
            continue
        if crashes.get((arm, t), 0) >= MAX_CRASH:
            skipped.append(dict(arm=arm, task=t, crashes=crashes[(arm, t)]))
            continue
        todo.append((g, arm, t, tend))
    if skipped:
        wjson(os.path.join(a.run, "done", "skipped_%s.json" % tag), skipped)
    peaks = {f: max(PEAK[f], observed_peak(a.run, f)) for f in PEAK}
    signal.signal(signal.SIGTERM, _term)
    running, plan = {}, []
    say("pool %s: %d tasks to run (%d skipped), card %.0f MiB, peaks %s" % (tag, len(todo), len(skipped), card, peaks))
    while todo or running:
        for key, (p, fr, fh) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                fh.close()
                del running[key]
                with open(log_p, "a") as f2:
                    f2.write(json.dumps(dict(arm=key[0], task=key[1], rc=rc, stopped=STOP["flag"],
                                             utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
                fam = HS.fam_of(key[1].split(":")[1])
                peaks[fam] = max(peaks[fam], observed_peak(a.run, fam))
        if STOP["flag"]:
            for key, (p, fr, fh) in running.items():
                p.send_signal(signal.SIGTERM)
            for key, (p, fr, fh) in running.items():
                p.wait()
            return 75
        used = sum(fr for _, fr, _ in running.values())
        for item in list(todo):
            g, arm, t, tend = item
            if len(running) >= NPROC_MAX:
                break
            fam = HS.fam_of(t.split(":")[1])
            fr = min(CARD_FRAC, MEM_MARGIN * float(peaks[fam]) / (card * 2 ** 20) + MEM_PAD_MIB / card)
            if used + fr > CARD_FRAC:
                if g == 0:
                    break                                # group 0 is never overtaken
                continue
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr)
            if tend is not None:
                env.update(PA_TEST_TEND=repr(float(tend)), PA_SMOKE_JOB="1")
            log = os.path.join(a.run, "log", "task_%s_%s.log" % (arm, t.replace(":", "_")))
            os.makedirs(os.path.dirname(log), exist_ok=True)
            fh = open(log, "a")
            fh.write("== %s launch %s %s frac %.3f\n" % (time.strftime("%FT%TZ", time.gmtime()), arm, t, fr))
            fh.flush()
            p = subprocess.Popen(child_cmd(a.run, arm, t, a.ckpt_dir, check), env=env, stdout=fh,
                                 stderr=subprocess.STDOUT, cwd=SI)
            running[(arm, t)] = (p, fr, fh)
            used += fr
            todo.remove(item)
            plan.append(dict(arm=arm, task=t, group=g, frac=fr, tend=tend, utc=time.strftime("%FT%TZ", time.gmtime())))
            wjson(os.path.join(a.run, "log", "packing_%s_%s.json" % (tag, os.environ.get("SLURM_JOB_ID", "x"))),
                  dict(card_mib=card, peaks=peaks, launched=plan))
        time.sleep(float(os.environ.get("HT_POOL_POLL_S", "10")))
    bad = [dict(arm=arm, task=t) for g, arm, t, tend in allt if not os.path.isfile(os.path.join(tdir(a.run, arm, t),
                                                                                                "end.json"))]
    wjson(os.path.join(a.run, "done", "phase_pool_%s.json" % tag), dict(ok=not bad, not_finished=bad, skipped=skipped))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ errors
HREF_HEADERS = {2: "3-D references are HERM self-references (not independent)",
                1: "U references: HERM self-reference (not independent), cross-checked against the independent RK3 "
                   "validation run V_4 rk3_s_256; R references: RK3 h, h/2; C0 reference: the campaign's RK3 (reused)"}
HREF_HEADER = HREF_HEADERS[2]
HREF_FLOOR_FAC = 32.0 / 31.0                     # Richardson, HERM order 5: (2^5 / (2^5 - 1)) |u_h - u_h2|
HREF_MARGIN = 10.0                               # the floor must be >= 10 x below the finest test rung's error


def observed_order(e_far, e_near, r_far=8.0, r_near=2.0):
    """p with e_far / e_near = (r_far^p - 1) / (r_near^p - 1): errors of steps r_far h2 and r_near h2 against the h2 leg
    (the 3-point estimate; N1810 = 8 h2, h_ref = 2 h2); None when the ratio is outside the monotone range"""
    if not (e_far and e_near) or e_far <= 0 or e_near <= 0:
        return None
    q = e_far / e_near
    f = lambda p: (r_far ** p - 1.0) / (r_near ** p - 1.0)      # noqa: E731  increasing from ln8/ln2 = 3 (p -> 0)
    lo, hi = 1e-6, 20.0
    if not (f(lo) < q < f(hi)):
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < q else (lo, mid)
    return 0.5 * (lo + hi)


def _load(np, d, tt, smoke):
    """the state of run dir d at save time tt; smoke: the end state (ckpt.npy) and its t"""
    if smoke:
        ck = rjson(os.path.join(d, "ckpt.json"), {}) or {}
        p = os.path.join(d, "ckpt.npy")
        return (np.load(p)[:5], float(ck["t"])) if os.path.isfile(p) and ck.get("t") is not None else (None, None)
    p = os.path.join(d, "state_t%s.npy" % (("%g" % tt).replace(".", "p")))
    return (np.load(p)[:5], tt) if os.path.isfile(p) else (None, None)


U_XCHECK = "/orcd/scratch/orcd/010/sanaamz/lecoanet_kh2d/V_4/runs/rk3_s_256"
XCHECK_CH = (0, 1, 2, 4)          # rho, rho u, rho v, E: lk_valid.save_snap's U[:, :, :, 0] of [rho, rho u, rho v, rho w, E,
#                                   rho c, rho c1] (the JAX-Fluids conservative state + the two dye rows) = our layout 0..4


def u_xcheck(a, np, R, tt, d_h2=None):
    """the INDEPENDENT cross-check of U's reference (Sanaa 7 Dec): the h/2 HERM leg vs the validation RK3 run V_4
    rk3_s_256 (lk_valid.child_rk3: lk_ctx.make_ctx(256, 2e-5, flux smooth), same d 0.4082482904638631, h 5.1673e-4 ->
    dt 0.1 / 194 = 5.1546e-4, dye carried passively) at t: snap_t<t>.npz U (7, 256, 512) = the z = 0 plane.  Compared:
    rho, rho u, rho v, E (channels 0, 1, 2, 4) rel L2 over the four together; rho w (channel 3) max |.| on both sides
    (expected 0); our state's z-uniformity.  Read-only.  Expected size ~8e-8 (RK3 at 3.9x the h/2 step)"""
    src = getattr(a, "u_xcheck", None) or U_XCHECK
    if tt is None:
        return dict(note="smoke: no save time", src=src)
    p = os.path.join(src, "snap_t%d.npz" % int(round(tt))) if abs(tt - round(tt)) < 1e-9 else None
    if not p or not os.path.isfile(p):
        return dict(note="validation snapshot missing", path=p)
    z = np.load(p)
    V = np.asarray(z["U"])
    if V.shape[0] != 7 or tuple(V.shape[1:]) != tuple(R.shape[1:3]):
        return dict(note="layout differs: snapshot %s vs ours %s" % (V.shape, R.shape))
    O = np.asarray(R)[:, :, :, 0]
    ch = list(XCHECK_CH)
    num = float(np.linalg.norm(O[ch] - V[ch]))
    return dict(t=float(z["t"]), src=p, compared="rho, rho u, rho v, E (channels 0 1 2 4) at the z = 0 plane",
                rel_l2=num / float(np.linalg.norm(V[ch])),
                rel_l2_per_field={n: float(np.linalg.norm(O[i] - V[i]) / max(np.linalg.norm(V[i]), 1e-300))
                                  for n, i in zip(("rho", "rho_u", "rho_v", "E"), ch)},
                rho_w_max_ours=float(np.max(np.abs(O[3]))), rho_w_max_val=float(np.max(np.abs(V[3]))),
                z_uniform_ours=float(np.max(np.abs(np.asarray(R) - np.asarray(R)[:, :, :, :1]))),
                z_uniform_val=float(z["z_uniform"]), expected="~8e-8 (RK3 at 3.9x the h/2 step)",
                setup="V_4: lk_ctx smooth flux d 0.4082482904638631, h_RK3 5.167324090599385e-4 (ours 5.167324090599386e-4 "
                      "on the laptop CPU: last digit), dt 5.154639175257732e-4, chi = nu = nu_dye 2e-5, dye carried "
                      "(passive, not fed back): same flow equations")


def _ref_at(np, d_leg, tau, tau_end, nl_tag):
    """the href leg's state at EXACTLY tau: its branch state (ht_branch), or its own end state when tau = tau_end"""
    import ht_branch as HB
    if abs(tau - tau_end) <= 1e-12 * max(1.0, tau_end):
        X, t = _load(np, d_leg, tau_end, False)
        return X, ("end state (t 8 exact)" if X is not None else None)
    rec = HB.index(d_leg).get(repr(float(tau)))
    if rec is None:
        return None, None
    return np.load(os.path.join(d_leg, "branch", rec["file"]))[:5], "branch h_b %.3e from tau %.6g (%s passes)" % (
        rec["h_branch"], rec["t_from"], rec.get("passes"))


def errors_kw(a, np, cid, rows, checks):
    """K windowed (coordinator ruling 7 Dec): every test-rung save is compared with the reference (h/2 leg) AT THE RUNG'S
    ACTUAL SAVED TIME (|dt| <= 1e-12): the href branch state at that tau (ht_branch), t = 8 = both end states; the
    Richardson floor from the h and h/2 states at that same tau; no nominal-time rows"""
    rg = HS.k_rungs(cid)
    nl = HS.n_ladder("K")
    t0 = HS.k_t0(cid)
    tau_end = HS.T_END - t0
    per, _ = HS.k_save_taus(cid)
    dh2, dh = tdir(a.run, "HREF", "href:%s:h2" % cid), tdir(a.run, "HREF", "href:%s:h" % cid)
    floors = {}

    def floor_at(tau):
        k = repr(float(tau))
        if k not in floors:
            R, src2 = _ref_at(np, dh2, tau, tau_end, None)
            H, src1 = _ref_at(np, dh, tau, tau_end, None)
            if R is None or H is None:
                floors[k] = (None, None, None, (src2, src1))
            else:
                nr = float(np.linalg.norm(R))
                e = float(np.linalg.norm(H - R)) / nr
                floors[k] = (R, nr, e, (src2, src1))
        return floors[k]
    for j, x in enumerate((2.0, 4.0, 6.0, 8.0)):
        for arm in HS.ARMS:
            for i in range(nl):
                tau = per[i][j] if j < 3 else tau_end
                R, nr, e_ref, src = floor_at(tau)
                d = tdir(a.run, arm, "herm:%s:%d" % (cid, i))
                X, _ = _load(np, d, x - t0 if j < 3 else tau_end, False)
                row = dict(case=cid, t=x, t_saved=t0 + tau, t_offset=t0 + tau - x, arm=arm, rung=i,
                           rung_N_or_cfl=rg[i][0], dt=rg[i][1], exit_rule="ON", source="new",
                           ref_at="h/2 leg at the rung's actual saved time: %s" % (src[0],), note=HREF_HEADERS[a.job])
                if R is None:
                    row["note"] = "reference at the actual saved time missing (%s); %s" % (src, HREF_HEADERS[a.job])
                elif X is None:
                    row["note"] = "state missing (%s); %s" % ("failed" if os.path.isfile(os.path.join(d, "fail.json"))
                                                              else "not reached", HREF_HEADERS[a.job])
                else:
                    row.update(rel_l2=float(np.linalg.norm(X - R)) / nr, floor=HREF_FLOOR_FAC * e_ref)
                rows.append(row)
        # the check at this save time: floor (at N1810's actual time) x 10 <= the HERM N1810 error there
        tau = per[nl - 1][j] if j < 3 else tau_end
        R, nr, e_ref, src = floor_at(tau)
        F, _ = _load(np, tdir(a.run, "HERM", "herm:%s:%d" % (cid, nl - 1)), x - t0 if j < 3 else tau_end, False)
        e_fin = None if (F is None or R is None) else float(np.linalg.norm(F - R)) / nr
        p = observed_order(e_fin, e_ref) if e_ref is not None else None
        floor = None if e_ref is None else HREF_FLOOR_FAC * e_ref
        rows.append(dict(case=cid, t=x, t_saved=t0 + tau, t_offset=t0 + tau - x, arm="HREF", rung="h_vs_h2",
                         rung_N_or_cfl="href_h", dt=rg[nl][1], rel_l2=e_ref, floor=floor,
                         observed_order=("n/a" if p is None else p), exit_rule="ON", source="HERM self-reference",
                         ref_at="h and h/2 at the N1810 save time: %s | %s" % src, note=HREF_HEADERS[a.job]))
        ok = None if (e_fin is None or floor is None) else bool(floor * HREF_MARGIN <= e_fin)
        checks.append(dict(case=cid, coef=HS.coef_of(cid), t=x, t_saved=t0 + tau, floor=floor, err_N1810_HERM=e_fin,
                           margin=HREF_MARGIN, ok=ok, flag=(ok is False), observed_order=("n/a" if p is None else p),
                           note=None if ok is not None else "N1810 or reference state missing: n/a"))


def errors_href(a, np, cid, rows, checks):
    """K / U: the h/2 HERM self-reference is the reference; per save time ||u_h - u_h2|| / ||u_h2||, the Richardson floor
    (32/31) of it, the observed order from (N1810, h, h2) where all three exist, every arm / rung vs h2, and the
    check floor x HREF_MARGIN <= the HERM N1810 error (flagged otherwise).  U: + the independent cross-check (u_xcheck)"""
    fam = HS.fam_of(cid)
    sc = (rjson(os.path.join(arm_run(a.run, "HREF"), "scaled.json"), {}) or {}).get(cid) or {}
    kw = fam == "K" and sc.get("k_start", "window") == "window"
    rg = HS.k_rungs(cid) if kw else HS.new_rungs(fam)
    nl = HS.n_ladder(fam)
    t0 = HS.k_t0(cid) if kw else 0.0          # K windowed: the run clock is tau = t - t0 (file names in tau)
    dh2, dh = tdir(a.run, "HREF", "href:%s:h2" % cid), tdir(a.run, "HREF", "href:%s:h" % cid)
    if a.smoke and SMOKE_HREF.get(a.job, (None,))[0] != cid:
        return                                                   # smoke: only the case carrying the href pair
    if kw and not a.smoke:
        return errors_kw(a, np, cid, rows, checks)
    times = [None] if a.smoke else [2.0, 4.0, 6.0, 8.0]
    for j, tt in enumerate(times):
        tn = None if tt is None else tt - t0
        R, t2 = _load(np, dh2, tn, a.smoke)
        H, t1 = _load(np, dh, tn, a.smoke)
        if R is None or H is None or (a.smoke and abs(t1 - t2) > 1e-12):
            rows.append(dict(case=cid, t=tt, arm="HREF", note="href state missing / end times differ (%s, %s)" % (t1, t2)))
            checks.append(dict(case=cid, t=tt, ok=None, note="no href pair"))
            continue
        tt = t2 + t0 if a.smoke else tt
        tn = t2 if a.smoke else tn
        off_h = (round(tn / rg[nl][1]) * rg[nl][1] - tn) if kw else 0.0       # K windowed: nearest-step saves
        off_h2 = (round(tn / rg[nl + 1][1]) * rg[nl + 1][1] - tn) if kw else 0.0
        nr = float(np.linalg.norm(R))
        e_ref = float(np.linalg.norm(H - R)) / nr
        floor = HREF_FLOOR_FAC * e_ref
        F, tf = _load(np, tdir(a.run, "HERM", "herm:%s:%d" % (cid, nl - 1)), tn, a.smoke)
        if F is not None and abs(tf - tn) > 1e-12:
            F = None                                             # smoke: N1810 not at the pair's end time
        e_fin = None if F is None else float(np.linalg.norm(F - R)) / nr
        p = observed_order(e_fin, e_ref)
        rows.append(dict(case=cid, t=tt, arm="HREF", rung="h_vs_h2", rung_N_or_cfl="href_h", dt=rg[nl][1], rel_l2=e_ref,
                         floor=floor, observed_order=("n/a" if p is None else p), exit_rule="ON",
                         source="HERM self-reference", note=HREF_HEADERS[a.job], t_offset=off_h,
                         t_offset_href_h2=off_h2,
                         time_note=(None if not kw or tt == 8.0 else "nearest-step saves: |u_h - u_h2| includes the "
                                    "time offset (h %.2e, h2 %.2e); the exact comparison is at t = 8" % (off_h, off_h2))))
        ok = None if e_fin is None else bool(floor * HREF_MARGIN <= e_fin)
        chk = dict(case=cid, coef=HS.coef_of(cid), t=tt, floor=floor, err_N1810_HERM=e_fin, margin=HREF_MARGIN, ok=ok,
                   flag=(ok is False), observed_order=("n/a" if p is None else p),
                   note=None if ok is not None else "N1810 state missing: n/a")
        if fam == "U":
            chk["xcheck"] = u_xcheck(a, np, R, tt, d_h2=dh2)
        checks.append(chk)
        for arm in HS.ARMS:
            for i in range(nl):
                d = tdir(a.run, arm, "herm:%s:%d" % (cid, i))
                X, _ = _load(np, d, tn, a.smoke) if not a.smoke else (None, None)
                row = dict(case=cid, t=tt, arm=arm, rung=i, rung_N_or_cfl=rg[i][0], dt=rg[i][1], floor=floor,
                           exit_rule="ON", source="new", note=HREF_HEADERS[a.job])
                if kw and not a.smoke:               # the test rung saved at the step nearest to t (pa_run.on_grid)
                    row["t_saved"] = HS.k_save_offsets(cid, i)[j][1]
                    row["t_offset"] = HS.k_save_offsets(cid, i)[j][2]
                    row["t_offset_href_h2"] = round(tn / rg[nl + 1][1]) * rg[nl + 1][1] - tn
                if X is not None:
                    row["rel_l2"] = float(np.linalg.norm(X - R)) / nr
                elif not a.smoke:
                    row["note"] = "state missing (%s); %s" % ("failed" if os.path.isfile(os.path.join(d, "fail.json"))
                                                              else "not reached", HREF_HEADERS[a.job])
                else:
                    continue
                rows.append(row)


def errors(a):
    import numpy as np
    rows, checks = [], []
    c0run = a.c0_run or C0_CAMPAIGN
    for cid in job_case_ids(a.job, a.smoke):
        fam = HS.fam_of(cid)
        if fam in HS.HREF_FAMS:
            errors_href(a, np, cid, rows, checks)
            continue
        if a.smoke:
            continue
        refrun = os.path.join(c0run, "runs", cid) if cid == "C0" else os.path.join(arm_run(a.run, "REF"), "runs", cid)
        for tt in HS.T_SAVE[fam][1:]:
            nm = "state_t%s.npy" % (("%g" % tt).replace(".", "p"))
            pr, ph = os.path.join(refrun, "ref_h2", nm), os.path.join(refrun, "ref_h", nm)
            if not (os.path.isfile(pr) and os.path.isfile(ph)):
                rows.append(dict(case=cid, t=tt, note="reference state missing", ref=refrun))
                continue
            R = np.load(pr)[:5]
            nr = float(np.linalg.norm(R))
            floor = (8.0 / 7.0) * float(np.linalg.norm(np.load(ph)[:5] - R)) / nr
            rows.append(dict(case=cid, t=tt, arm="REF", rung="ref_floor", rel_l2=floor, source="new" if cid != "C0"
                             else "reused campaign_2d_2"))
            rg = HS.rungs(fam)
            for arm in HS.ARMS:
                for i in range(HS.n_ladder(fam)):
                    reused = cid == "C0" and arm == "HERM" and i not in HS.C0_HERM_NEW
                    d = os.path.join(c0run, "runs", "C0", "rung%d" % i) if reused else \
                        tdir(a.run, arm, "herm:%s:%d" % (cid, i))
                    p = os.path.join(d, nm)
                    row = dict(case=cid, t=tt, arm=arm, rung=i, rung_N_or_cfl=rg[i][0], dt=rg[i][1], floor=floor,
                               exit_rule="ON", source="reused campaign_2d_2" if reused else "new")
                    if os.path.isfile(p):
                        row["rel_l2"] = float(np.linalg.norm(np.load(p)[:5] - R)) / nr
                    else:
                        row["note"] = "state missing (%s)" % ("failed" if os.path.isfile(os.path.join(d, "fail.json"))
                                                              else "not reached")
                    rows.append(row)
    tag = "job%d%s" % (a.job, "_smoke" if a.smoke else "")
    k = any(HS.fam_of(c) in HS.HREF_FAMS for c in job_case_ids(a.job, a.smoke))
    flagged = [c for c in checks if c.get("flag")]
    hdr = dict(header=HREF_HEADERS[a.job] if k else "references: RK3 h, h/2 (C0: the campaign's, reused)",
               floor_rule=("K / U: (32/31) ||u_h - u_h2|| / ||u_h2|| (Richardson, HERM order 5); check: floor x %g <= the "
                           "HERM N1810 error, else flagged" % HREF_MARGIN) if k else "(8/7) ||u_h - u_h2|| (RK3 order 3)",
               checks=checks, flagged=flagged, n_rows=len(rows))
    wjson(os.path.join(a.run, "report", "errors_%s.json" % tag), dict(hdr, rows=rows))
    cols = ["case", "t", "t_saved", "t_offset", "arm", "rung", "rung_N_or_cfl", "dt", "rel_l2", "floor", "observed_order",
            "ref_at", "exit_rule", "source", "note"]
    with open(os.path.join(a.run, "report", "errors_%s.csv" % tag), "w", newline="") as fh:
        fh.write("# %s\n" % hdr["header"])
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    say("errors %s: %d rows; %s; flagged %s" % (tag, len(rows), hdr["header"], [(c["case"], c["t"]) for c in flagged]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "pool", "errors", "tasks"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--job", type=int, required=True, choices=(1, 2))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--k-flux", default=os.environ.get("HT_K_FLUX", "stock"), choices=("stock", "smooth"))
    ap.add_argument("--opts-json", default=None)
    ap.add_argument("--k-start", default=os.environ.get("HT_K_START", "window"), choices=("window", "u0"),
                    help="K: the windowed runs' developed start (Sanaa 7 Dec, default) | u(0) (laptop tests / old rule)")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--c0-run", default=None)
    ap.add_argument("--u-xcheck", default=None, help="U's independent validation run (default V_4 rk3_s_256)")
    a = ap.parse_args(argv)
    if a.phase == "tasks":
        for t in all_tasks(a.job, a.smoke):
            print(*t)
        return 0
    if a.phase == "pool" and not a.ckpt_dir:
        raise SystemExit("ht_pool: --ckpt-dir required")
    return dict(stage=stage, pool=pool, errors=errors)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
