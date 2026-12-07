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
          within a group; resumable (a task with end.json or fail.json is done; a task whose child crashed 3 times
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
    return os.path.join(run, "ref" if arm == "REF" else ("plain" if arm == "PLAIN" else "arm_%s" % arm))


def tdir(run, arm, task):
    k, cid, x = task.split(":")
    return os.path.join(arm_run(run, arm), "runs", cid, ("rung%s" % x) if k == "herm" else ("ref_%s" % x))


# ------------------------------------------------------------------------------------------------ smoke task list
SMOKE = {1: [("C0", 4, 0.05), ("U0", 0, 0.1), ("R0p01", 0, 0.05)],
         2: [("K0p003", 9, 0.3), ("K0p048", 14, 0.1)]}
SMOKE_REF_TEND = 0.02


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
    for cid, r, tend in lst:
        for arm in HS.ARMS + ("PLAIN",):
            out.append((0, arm, "herm:%s:%d" % (cid, r), tend))
        if HS.is_new(cid) and not any(t[2] == "ref:%s:h" % cid for t in out):
            out.append((0, "REF", "ref:%s:h" % cid, SMOKE_REF_TEND))
    return out


def all_tasks(job, smoke):
    if smoke:
        return smoke_tasks(job)
    return [(g, arm, t, None) for g, arm, t in HS.job_tasks(job)]


def job_case_ids(job, smoke):
    return sorted({t[2].split(":")[1] for t in all_tasks(job, smoke)})


# ------------------------------------------------------------------------------------------------ stage
def scaled_entry(cid, k_flux):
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
            e["k_flux"] = k_flux
            e["nu_note"] = "K: nu_final = the case's constant dynamic viscosity mu 1e-6 (case file)"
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
            new = scaled_entry(cid, a.k_flux)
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
    for arm in HS.ARMS + ("REF",):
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
    h = rg[-2 if cid == "C0" else -1][1] / 4.0
    return HS.T_END / h * (2 if x == "h2" else 1) * S_RK3[fam]


def child_cmd(run, arm, task, ckpt, check):
    if arm == "REF":
        return [PY, "-B", HT_RUN, "ref", "--out", arm_run(run, arm), "--task", task]
    if arm == "PLAIN":                 # C0 too: its rung 4 exists only with ht_spec bound (rungs 0..3 = pa's)
        return [PY, "-B", HT_RUN, "plain", "--out", arm_run(run, arm), "--task", task]
    cmd = [PY, "-B", HT_RUN, "child", "--arm", arm, "--ckpt-dir", ckpt]
    if check and arm != "HERM":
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
    for g, arm, t, tend in sorted(allt, key=lambda x: (x[0], -est_s(x[2]))):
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
def errors(a):
    import numpy as np
    rows = []
    c0run = a.c0_run or C0_CAMPAIGN
    for cid in job_case_ids(a.job, False):
        fam = HS.fam_of(cid)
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
                for i in range(len(rg)):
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
    wjson(os.path.join(a.run, "report", "errors_job%d.json" % a.job), rows)
    cols = ["case", "t", "arm", "rung", "rung_N_or_cfl", "dt", "rel_l2", "floor", "exit_rule", "source", "note"]
    with open(os.path.join(a.run, "report", "errors_job%d.csv" % a.job), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    say("errors job %d: %d rows" % (a.job, len(rows)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("stage", "pool", "errors", "tasks"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--job", type=int, required=True, choices=(1, 2))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--k-flux", default=os.environ.get("HT_K_FLUX", "stock"), choices=("stock", "smooth"))
    ap.add_argument("--opts-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--c0-run", default=None)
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
