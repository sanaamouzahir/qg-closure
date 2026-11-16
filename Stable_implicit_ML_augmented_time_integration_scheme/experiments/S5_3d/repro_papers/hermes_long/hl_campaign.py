"""hl_campaign.py -- (copy of tgvh_campaign.py for HERMES-long; the earlier files are unchanged) runs one job's share of the campaign as parallel processes (Sanaa's amendment 15 Nov 17:10:
job A = the seven 256^3 runs, job B = the nine 64^3 / 128^3 runs; post-processing at the end of whichever job finishes
last, guarded by all 16 DONE.json).

    <py> -B repro_campaign.py --job A|B --out ROOT [--slots-per-gpu K] [--frac F] [--post-only]

Slots: every visible GPU gets K process slots; each child sees ONE GPU (CUDA_VISIBLE_DEVICES) and
  K = 1: XLA_PYTHON_CLIENT_MEM_FRACTION = 0.9 (preallocated, spec 1.4);
  K > 1: XLA_PYTHON_CLIENT_PREALLOCATE = false + MEM_FRACTION = F (default 0.9/K) as a per-process cap.
Runs are started longest-first into the first free slot.  A child that already has DONE.json returns at once.
Signals: SIGUSR1 / SIGTERM are forwarded (as SIGUSR1) to every child; children checkpoint and exit 99; this process
exits 99 so the batch script requeues the job.  Exit 0 = every run of this job done; 5 = some run failed (guard).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hl_cases as RC     # noqa: E402

ORDER = {"A": RC.JOB_A, "B": RC.JOB_B}
_STOP = {"flag": False}


def say(msg):
    print("[repro_campaign %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def gpus():
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v:
        return [g for g in v.split(",") if g != ""]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=60).stdout.split()
        return out or ["0"]
    except Exception:        # noqa: BLE001
        return ["0"]


def done(root, rid):
    return os.path.exists(os.path.join(root, RC.RUNS[rid]["case"], rid, "DONE.json"))


def settled(root, rid):
    """DONE, or stopped by the guard (FAILED.json: the spec-2 KH stability rule keeps the run's CSVs)"""
    d = os.path.join(root, RC.RUNS[rid]["case"], rid)
    return os.path.exists(os.path.join(d, "DONE.json")) or os.path.exists(os.path.join(d, "FAILED.json"))


def all_done(root):
    return [rid for rid in RC.RUNS if not settled(root, rid)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("A", "B"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--slots-per-gpu", type=int, default=1)
    ap.add_argument("--frac", type=float, default=None)
    ap.add_argument("--ckpt-s", type=float, default=1800.0)
    ap.add_argument("--post-only", action="store_true")
    ap.add_argument("--assign", default=None,
                    help="static GPU lanes, e.g. 'KS1,KS3;KS2,TP2;TP1,TP3,TP4': lane i = i-th visible GPU; a run "
                         "starts only in a slot of its own GPU (load balance from the dry-run estimates)")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    rc_all = 0
    if not a.post_only:
        rc_all = run_job(a)
        if rc_all == 99:
            return 99
    missing = all_done(a.out)
    if missing:
        say("POST DEFERRED: DONE.json missing for %s (the other job is not finished)" % " ".join(missing))
        return rc_all
    say("all %d DONE.json present: post-processing (spec 4.5)" % len(RC.RUNS))
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_PLATFORMS="cpu")
    env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    rc = subprocess.call([a.python, "-B", os.path.join(HERE, "hl_post.py"), "--out", a.out], env=env)
    say("post rc %d" % rc)
    return rc_all or rc


def run_job(a):
    signal.signal(signal.SIGUSR1, lambda s, f: _STOP.update(flag=True))
    signal.signal(signal.SIGTERM, lambda s, f: _STOP.update(flag=True))
    G = gpus()
    K = max(1, int(a.slots_per_gpu))
    frac = a.frac if a.frac is not None else round(0.9 / K, 3)
    slots = [(g, i) for i in range(K) for g in G]
    lane = {}
    if a.assign:
        for gi, grp in enumerate(a.assign.split(";")):
            for rid in [x for x in grp.split(",") if x]:
                lane[rid] = G[gi % len(G)]
        order = [r for grp in a.assign.split(";") for r in grp.split(",") if r]
        assert sorted(order) == sorted(ORDER[a.job]), (order, ORDER[a.job])
    else:
        order = list(ORDER[a.job])
    queue = [r for r in order if not settled(a.out, r)]
    say("job %s: GPUs %s, %d slot(s)/GPU, frac %.3f, preallocate %s; queue %s; lanes %s" % (
        a.job, G, K, frac, "true" if K == 1 else "false", " ".join(queue), lane or "dynamic"))
    running = {}                       # slot -> (rid, Popen, log fh, t0)
    rcs = {}
    while queue or running:
        if _STOP["flag"]:
            say("stop requested: forwarding SIGUSR1 to %d child(ren)" % len(running))
            for _, (rid, p, fh, _) in running.items():
                try:
                    p.send_signal(signal.SIGUSR1)
                except Exception:        # noqa: BLE001
                    pass
            for _, (rid, p, fh, _) in running.items():
                rc = p.wait()
                fh.close()
                say("%s exited %d after the stop signal" % (rid, rc))
            return 99
        for s in slots:
            if s not in running and queue:
                cand = [r for r in queue if lane.get(r, s[0]) == s[0]]
                if not cand:
                    continue
                rid = cand[0]
                queue.remove(rid)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=s[0], XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % frac)
                if K > 1:
                    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
                else:
                    env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
                lp = os.path.join(a.out, "logs", "%s.log" % rid)
                fh = open(lp, "a")
                fh.write("== %s start %s slot %s seg %s\n" % (rid, time.strftime("%c"), s,
                                                             os.environ.get("SLURM_RESTART_COUNT", "0")))
                fh.flush()
                p = subprocess.Popen([a.python, "-B", os.path.join(HERE, "hl_run.py"), "run", "--run", rid,
                                      "--out", a.out, "--ckpt-s", str(a.ckpt_s)], env=env, stdout=fh,
                                     stderr=subprocess.STDOUT)
                running[s] = (rid, p, fh, time.time())
                say("start %s on GPU %s slot %d (pid %d)" % (rid, s[0], s[1], p.pid))
        time.sleep(5)
        for s in list(running):
            rid, p, fh, t0 = running[s]
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[s]
            rcs[rid] = rc
            say("%s finished rc %d after %.0f s" % (rid, rc, time.time() - t0))
            if rc == 99:                                    # a child caught a signal on its own: treat as stop
                _STOP["flag"] = True
    bad = {r: c for r, c in rcs.items() if c != 0}
    json.dump(dict(job=a.job, rcs=rcs, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
              open(os.path.join(a.out, "logs", "job%s_rcs_%s.json" % (a.job, os.environ.get("SLURM_JOB_ID", "x"))), "w"))
    say("job %s finished: %s" % (a.job, rcs))
    return 5 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
