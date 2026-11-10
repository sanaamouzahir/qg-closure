"""n2d3_restart_test.py -- preemption / restart test of the NN2 data v3 driver on CPU (numpy toy; no jax, no GPU).
The production path minus the GPU-only parts: the SAME lane loop (n2d3_core.lane_loop: skip finished, redo interrupted,
error record, worst rc), the SAME run_step (Collector + StopStep, targets, records, background Writer, atomic writes,
DONE.json last) on the numpy toy problem (beat_ark3_night test_bn.ToyProb, real rhem3 preset g10p); only the reference
history (in-memory RK4 of the toy instead of the stored 3-D reference) and the feature builder (1-D toy) are stubs.
    python -B n2d3_restart_test.py --out DIR [--keep]
Phases (each a separate PROCESS, as a requeued job would be):
  R  reference: the whole toy lane, uninterrupted                                  -> DIR/ref
  A  the lane killed hard (os._exit 137, writes in flight) after the 13th record     -> DIR/run, rc 137 expected
  B  resume: finished steps skipped, the interrupted one redone from scratch, the rest done
  C  SIGTERM in the middle of a later step of a fresh lane (a scheduler kill), then resume (POSIX only)
  D  the multi-worker queue (n2d3_core.queue_build / queue_claim / worker_loop, the production functions): 3 worker
     processes on one queue of 4 groups (8 samples); then a second queue run where one worker is killed hard inside its
     group while the others go on; then the job-restart rebuild of the queue reclaims the killed worker's samples
Checks: no sample claimed / run by two workers; every step DONE once; no tmp / partial file; the resumed records equal the reference record by record (arrays and
scalars except walls / times); the skipped steps' files untouched (mtime and sha) by the resume; worst rc 0 after resume.
Exit 0 = all checks pass, 1 = a check failed."""
import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "beat_ark3_night", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

PLAN = [dict(sid="TOY__N080__s%03d" % i, dt=dt, c=c, case="KHr_64", N=80, c0=50.0 * i, map_full=0, map_tot=3)
        for i, (dt, c) in enumerate([(0.9, 0), (0.9, 1), (0.7, 2), (0.9, 3), (0.8, 4), (0.9, 5), (0.9, 6), (0.85, 7)])]
VOLATILE = ("utc", "walls", "provenance", "wall", "t_pass")


def say(m):
    print("[restart %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def lane(out, qdir=None, wid=None):
    """one lane process: the toy plan through n2d3_core.lane_loop / run_step; with qdir: one queue WORKER instead.
    The toy's FD map stalls at ~4e-11 and never reaches the 1e-12 polish of ruling 2 (9 Nov night), so with the ruling on
    every toy solve is Newton-routed and DROPPED: 0 records, and the record-count kill triggers of phases A / D2 never
    fire (dry run 28557066, INCIDENT_LOG 2026-11-10).  This test checks restart MECHANICS, not labels: the polish
    requirement is lifted for the toy lane only (as test_n2d3.one_step does) and restored on exit; production unchanged"""
    import numpy as np
    import test_bn as TB
    import n2d3_core as K
    import n2d3_names as NM
    from integrators.scheme import rhem3 as R3
    keep_req = NM.NEWTON_POLISH_REQUIRED
    NM.NEWTON_POLISH_REQUIRED = False
    try:
        return _lane(out, qdir, wid, np, TB, K, R3)
    finally:
        NM.NEWTON_POLISH_REQUIRED = keep_req


def _lane(out, qdir, wid, np, TB, K, R3):
    prob = TB.ToyProb()
    o = dict(R3.RULES_G7, preset="g10p", warm_start="off", fallback_schedule="halves", substep_net="off")

    def rk4(u, h, m=64):
        k = h / m
        for _ in range(m):
            a1 = prob.f(u, 0)
            a2 = prob.f(u + 0.5 * k * a1, 0)
            a3 = prob.f(u + 0.5 * k * a2, 0)
            a4 = prob.f(u + k * a3, 0)
            u = u + k / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        return u

    def feat(dup, dup_prev, u, un, kappa, gamma, h, dx, q):
        sd = np.array([max(np.max(np.abs(dup)), 1e-300)])
        su = np.array([max(np.max(np.abs(u - un)), 1e-300)])
        x = np.stack([dup / sd[0], dup_prev / sd[0], (u - un) / su[0]] + [u * 0.0] * 16)
        return x, np.array([math.log10(h), 0.0, 0.0, math.log10(max(q, 1e-3))]), max(q, 1e-3) * sd, sd, su

    def do_step(pr):
        u0 = rk4(TB.u0_of(prob.n), 0.3 * pr["c"]) if pr["c"] else TB.u0_of(prob.n)
        lev = [u0, rk4(u0, pr["dt"])]
        lev.append(rk4(lev[1], pr["dt"]))
        plan = dict(case="KHr_64", N=80, M=pr["dt"], c_start=2.0 * pr["dt"], c0=0.0, third=0, window=0,
                    split="test_rung", sid=pr["sid"], step=int(pr["sid"][-3:]), priority="piece", map_full=0, map_piece=1)
        K.run_step(plan, out, lambda: R3.RHEM3(prob, **o), lambda: R3.RHEM3(prob, **o), lev, 0.0, pr["dt"], 1.0, np.array,
                   np.asarray, None, None, R3.StepFail, featurize=feat, prov=dict(test="restart"), log=say,
                   net=K.net_input("none"))
        if wid is not None:                                # phase D: which worker ran which sample (duplicate check)
            with open(os.path.join(out, "ran_%s.txt" % wid), "a") as fh:
                fh.write(pr["sid"] + "\n")
        if os.environ.get("N2D3_SLOW_S"):                  # phase C: time for the SIGTERM to land between / inside steps
            time.sleep(float(os.environ["N2D3_SLOW_S"]))
    if qdir is not None:
        def run_group(g):
            return K.lane_loop([r for r in g["rows"]], out, do_step, log=say)[0]
        return K.worker_loop(qdir, "KHr_64", wid, run_group, log=say)
    rc, cnt = K.lane_loop(PLAN, out, do_step, log=say)
    say("lane: %s rc %d" % (cnt, rc))
    return rc


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def snapshot(out):
    """{sid: {file: (sha, mtime_ns)}} of the finished steps"""
    import n2d3_core as K
    s = {}
    for p in PLAN:
        d = K.step_dir(out, p["sid"])
        if K.step_done(out, p["sid"]):
            s[p["sid"]] = {f: (sha(os.path.join(d, f)), os.stat(os.path.join(d, f)).st_mtime_ns) for f in sorted(os.listdir(d))}
    return s


def strip(sc):
    return {k: v for k, v in sc.items() if not any(x in k for x in VOLATILE) and k != "_arrays"}


def compare(ref, run):
    """records of every step equal: arrays bit for bit, scalars except volatile keys"""
    import numpy as np
    import n2d3_core as K
    bad = []
    for p in PLAN:
        dr, dx = K.step_dir(ref, p["sid"]), K.step_dir(run, p["sid"])
        a, b = json.load(open(os.path.join(dr, "DONE.json"))), json.load(open(os.path.join(dx, "DONE.json")))
        if a["records"] != b["records"] or a["n_dropped"] != b["n_dropped"]:
            bad.append("%s: record list differs" % p["sid"])
            continue
        for f in a["records"] + ["solve_%03d.npz" % s["id"] for s in a["solves"] if s["kept"]]:
            if not os.path.exists(os.path.join(dr, f)):
                continue
            with np.load(os.path.join(dr, f)) as za, np.load(os.path.join(dx, f)) as zb:
                if sorted(za.files) != sorted(zb.files):
                    bad.append("%s/%s: arrays differ" % (p["sid"], f))
                    continue
                for k in za.files:
                    if k == "_scalars":
                        if strip(json.loads(str(za[k]))) != strip(json.loads(str(zb[k]))):
                            bad.append("%s/%s: scalars differ" % (p["sid"], f))
                    elif not np.array_equal(za[k], zb[k]):
                        bad.append("%s/%s: %s differs" % (p["sid"], f, k))
    return bad


def leftovers(out):
    return [os.path.join(r, f) for r, _d, fs in os.walk(out) for f in fs if ".tmp" in f]


def child(out, env_extra=None, qdir=None, wid=None):
    env = dict(os.environ, **(env_extra or {}))
    q = ["--qdir", qdir, "--wid", str(wid)] if qdir else []
    return subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "--lane", out] + q, env=env)


def ran(out):
    """[(wid, sid)] of every sample run by a worker"""
    out_ = []
    for f in sorted(os.listdir(out)):
        if f.startswith("ran_"):
            out_ += [(f[4:-4], x.strip()) for x in open(os.path.join(out, f)) if x.strip()]
    return out_


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--lane")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--qdir")
    ap.add_argument("--wid")
    a = ap.parse_args(argv)
    if a.lane:
        return lane(a.lane, a.qdir, a.wid)
    import n2d3_core as K
    out = os.path.abspath(a.out)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    ref, run, run2 = (os.path.join(out, x) for x in ("ref", "run", "run_sigterm"))
    res = []

    def chk(name, cond):
        res.append((name, bool(cond)))
        say("%s %s" % ("OK  " if cond else "FAIL", name))
    t0 = time.time()
    r = child(ref).wait()
    nref = sum(json.load(open(os.path.join(K.step_dir(ref, p["sid"]), "DONE.json")))["n_records"] for p in PLAN)
    chk("R: reference lane rc %d, %d steps done, %d records (%.0f s)" % (r, len(snapshot(ref)), nref, time.time() - t0),
        r == 0 and len(snapshot(ref)) == len(PLAN) and nref > 13)
    # ---- A: hard kill after the 13th record (inside the second step with records)
    r = child(run, {"N2D3_KILL_AFTER_RECORDS": "13"}).wait()
    s_a = snapshot(run)
    partial = [p["sid"] for p in PLAN if os.path.isdir(K.step_dir(run, p["sid"])) and not K.step_done(run, p["sid"])]
    chk("A: killed with rc %d (137 expected); finished steps %s; interrupted step without DONE.json %s; tmp files %d" % (
        r, sorted(s_a), partial, len(leftovers(run))), r == 137 and len(partial) == 1 and 0 < len(s_a) < len(PLAN))
    # ---- B: resume
    r = child(run).wait()
    s_b = snapshot(run)
    chk("B: resume rc %d; all %d steps done" % (r, len(s_b)), r == 0 and len(s_b) == len(PLAN))
    chk("B: the steps finished before the kill were skipped (files byte- and mtime-identical)",
        all(s_b[k] == v for k, v in s_a.items()))
    chk("B: no tmp / partial file anywhere (%d)" % len(leftovers(run)), not leftovers(run))
    bad = compare(ref, run)
    chk("B: every record of the resumed lane equals the reference (arrays bit for bit, scalars): %s" % (bad[:3] or "all"),
        not bad)
    # ---- C: SIGTERM inside a later step, then resume (POSIX)
    if os.name == "posix":
        p = child(run2, {"N2D3_SLOW_S": "2"})
        while not K.step_done(run2, PLAN[1]["sid"]) and p.poll() is None:
            time.sleep(0.05)
        time.sleep(0.5)
        p.send_signal(signal.SIGTERM)
        rt = p.wait()
        s_c = snapshot(run2)
        chk("C: SIGTERM -> rc %d; finished steps %d of %d" % (rt, len(s_c), len(PLAN)), rt != 0 and len(s_c) < len(PLAN))
        r = child(run2).wait()
        chk("C: resume after SIGTERM rc %d, all done, no leftovers, records equal the reference" % r,
            r == 0 and len(snapshot(run2)) == len(PLAN) and not leftovers(run2) and not compare(ref, run2))
        n_out = len(K.assemble(run2, os.path.join(run2, "root"), log=lambda m: None)[1])
        chk("C: assemble on the resumed output (%d folders)" % n_out, n_out >= 1)
    else:
        say("SKIP phase C (SIGTERM) on %s" % os.name)
    # ---- D: the multi-worker queue (3 workers, 4 groups of 2 samples: chunk by the 100 h_RK3 mark of c0)
    qo, qd = os.path.join(out, "queue_run"), os.path.join(out, "queue_run", "queue")
    os.makedirs(qo)
    groups = K.queue_build(qd, PLAN, qo, log=say)
    ps = [child(qo, qdir=qd, wid="w%d" % i) for i in range(3)]
    rcs = [p_.wait() for p_ in ps]
    rr = ran(qo)
    sids = [x for _w, x in rr]
    _t, cl, fi = K.queue_dirs(qd)
    chk("D1: 3 workers, %d groups: rcs %s; every sample run exactly once (%d runs, %d distinct, by %s)" % (
        len(groups), rcs, len(sids), len(set(sids)), sorted(set(w for w, _x in rr))),
        rcs == [0, 0, 0] and sorted(sids) == sorted(p_["sid"] for p_ in PLAN) and len(groups) == 4)
    chk("D1: queue drained: todo empty, claimed empty, finished %d" % len(os.listdir(fi)),
        not os.listdir(K.queue_dirs(qd, "KHr_64")[0]) and not os.listdir(cl) and len(os.listdir(fi)) == len(groups))
    chk("D1: records equal the reference", not compare(ref, qo))
    # D2: a fresh queue, worker w0 killed hard after its 3rd record (inside its first group), w1 / w2 go on
    qo2, qd2 = os.path.join(out, "queue_kill"), os.path.join(out, "queue_kill", "queue")
    os.makedirs(qo2)
    K.queue_build(qd2, PLAN, qo2, log=say)
    p0 = child(qo2, {"N2D3_KILL_AFTER_RECORDS": "3"}, qdir=qd2, wid="w0")
    time.sleep(0.3)
    ps = [child(qo2, qdir=qd2, wid="w%d" % i) for i in (1, 2)]
    r0 = p0.wait()
    rcs = [p_.wait() for p_ in ps]
    stale = os.listdir(K.queue_dirs(qd2)[1])
    undone = [p_["sid"] for p_ in PLAN if not K.step_done(qo2, p_["sid"])]
    chk("D2: killed worker rc %d (137), others %s; its claim left stale %s; unfinished samples %s" % (r0, rcs, stale, undone),
        r0 == 137 and rcs == [0, 0] and len(stale) == 1 and 1 <= len(undone) <= 2)
    snap = snapshot(qo2)
    # the job restart: the queue is rebuilt (stale claim dropped, finished samples skipped), one worker finishes
    g2 = K.queue_build(qd2, PLAN, qo2, log=say)
    r = child(qo2, qdir=qd2, wid="r0").wait()
    rr = ran(qo2)
    rerun = [x for w, x in rr if w == "r0"]
    chk("D2: restart rebuilt %d group(s) from the unfinished samples only; the new worker ran exactly %s (rc %d)" % (
        len(g2), rerun, r), r == 0 and sorted(rerun) == sorted(undone) and all(K.step_done(qo2, p_["sid"]) for p_ in PLAN))
    chk("D2: samples finished before the restart untouched; no tmp file; records equal the reference",
        all(snapshot(qo2)[k] == v for k, v in snap.items()) and not leftovers(qo2) and not compare(ref, qo2))
    n_ok = sum(1 for _n, v in res if v)
    say("restart test: %d / %d OK" % (n_ok, len(res)))
    if not a.keep:
        shutil.rmtree(out, ignore_errors=True)
    return 0 if n_ok == len(res) else 1


if __name__ == "__main__":
    sys.exit(main())
