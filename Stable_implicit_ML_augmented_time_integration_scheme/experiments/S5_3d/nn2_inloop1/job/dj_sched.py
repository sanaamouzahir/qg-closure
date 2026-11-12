#!/usr/bin/env python3
"""dj_sched.py -- task-queue launcher of the piece-stop / floor / net diagnostic job (diagjob/SPEC.txt, 11 Nov 2026).
Stdlib only; never imports JAX.  exec'd by dj.slurm, so it IS the batch process and receives Slurm's USR1.

One process per task, at most --slots tasks at once on the ONE shared GPU, longest first (est_s), each task with
XLA_PYTHON_CLIENT_PREALLOCATE=false and a fixed XLA_PYTHON_CLIENT_MEM_FRACTION, its own log and rc marker.

Stages (tasks.json "stage"; Sanaa 11 Nov speed-up: stages 1 and 2 run AT ONCE, no smoke barrier):
  1+2 every arm task in one pool: critical first (preflight, arm A on both flows), then longest first; the bit-for-bit
     gate of arm A vs job 28724047's net-off arms (gate_stage1.py, critical, takes no slot) starts the moment both A
     runs end.  A critical failure (rc != 0) or a failed gate = STOP EVERYTHING at once (running tasks TERMed, STOP
     marker, exit 1).  Any other arm's failure (also in its first steps, which are its smoke) ends only that arm.
  3  in-job checks, one after the other (cost rebuilt from the ledger, fingerprints, net sha, finite values, the
     output checker).
Resumable: $OUT/done/<id>.rc holds a finished task's rc.  On a rerun (requeue) a task with rc 0 is skipped; a
non-critical task that FAILED (rc not 0/124) is not retried (recorded); a task with no marker or rc 124 is rerun.  A STOP marker refuses every rerun.
USR1 (Slurm, before the limit): TERM every running task (process groups), wait, leave their markers unwritten,
`scontrol requeue $SLURM_JOB_ID`, exit 0.  Restart cap DJ_MAX_RESTARTS (default 3).
Commands
  dj_sched.py run  --tasks tasks.json --out OUT [--slots 6] [--mem-fraction 0.14] [--mode full|smoke]
  dj_sched.py dry  --tasks tasks.json --out OUT          plan + input checks, starts nothing
OPEN QUEUE (job 2, Sanaa 11 Nov evening): stage-2 and stage-3 tasks may be APPENDED while the job runs, one JSON object
per line to $OUT/queue/append.jsonl (only complete lines ending in a newline are read; re-read each poll when the file
grew).  Every appended line names its tree: "code" (a deployed s5_trees/<sha> root; the task runs there with
S5_CODE_ROOT = it, every env value under the base tree re-pointed) and "tree_sha" (must be in that tree's COMMIT.txt
first line, else rc 2, not started).  An appended arm may carry "expect" (its check_outputs entry, merged into
$OUT/queue/expect_merged.json = {EXPECT}).  Stages 1+2 end when $OUT/queue/SEALED exists and every task is finished,
or at the open-queue deadline DJ_OPEN_DEADLINE_S (default 9600 s = 2 h 40 after this segment's start; running tasks
TERMed, markers unwritten): stage 3 then runs (base + appended stage-3 tasks).  {TREE_MAP} = 'sha8:arm,arm;...' of
every arm task present, {TREE_CODES} = 'sha8=root;...' (stage-3 fingerprints / repricing per tree).
Exit: 0 all ok; 1 STOP (A / gate failed) or a stage-2/3 failure; 2 bad usage / inputs; 6 restart cap; 0 after requeue.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

STATE = {"procs": {}, "usr1": False, "sig": None}


def say(msg):
    print("[dj %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def load_tasks(path):
    with open(path) as f:
        spec = json.load(f)
    tasks = spec["tasks"]
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate task ids in %s" % path)
    for t in tasks:
        for k in ("id", "stage", "cmd", "est_s"):
            if k not in t:
                raise SystemExit("task %s: missing %s" % (t.get("id"), k))
        if t["stage"] not in (1, 2, 3):
            raise SystemExit("task %s: stage %r" % (t["id"], t["stage"]))
        for d in t.get("after", []):
            if d not in ids:
                raise SystemExit("task %s: unknown dependency %s" % (t["id"], d))
    return spec, tasks


def subst(s, ctx):
    for k, v in ctx.items():
        s = s.replace("{" + k + "}", str(v))
    return s


def rc_path(out, tid):
    return os.path.join(out, "done", tid + ".rc")


def read_rc(out, tid):
    p = rc_path(out, tid)
    if not os.path.exists(p):
        return None
    try:
        return int(open(p).read().strip())
    except ValueError:
        return 99


def write_rc(out, tid, rc):
    p = rc_path(out, tid)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        f.write("%d\n" % rc)
    os.replace(tmp, p)


def dropped_load(out):
    p = os.path.join(out, "done", "dropped.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def dropped_save(out, d):
    p = os.path.join(out, "done", "dropped.json")
    with open(p + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(p + ".tmp", p)


def task_code(t, ctx):
    return t.get("code") or ctx["CODE"]


def start(t, ctx, a):
    code = task_code(t, ctx)
    if code != ctx["CODE"]:
        ctx = dict(ctx, CODE=code)
    env = dict(os.environ)
    if code != ctx["BASE_CODE"]:                                  # appended task on another tree: re-point the env
        env = {k: v.replace(ctx["BASE_CODE"], code) for k, v in env.items()}
    env["S5_CODE_ROOT"] = code
    env.update({k: subst(str(v), ctx) for k, v in t.get("env", {}).items()})
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if t.get("gpu", True):
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "%.3f" % a.mem_fraction
    env.setdefault("OMP_NUM_THREADS", str(a.threads))
    env["DJ_TASK_ID"] = t["id"]
    cmd = subst(t["cmd"], ctx)
    log = os.path.join(a.out, "log", "task_%s_%s.log" % (t["id"], ctx["SEG"]))
    lf = open(log, "ab")
    lf.write(("== task %s  %s  cmd: %s\n== MEM_FRACTION %s PREALLOCATE false\n"
              % (t["id"], time.strftime("%c"), cmd, env.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "unset"))).encode())
    lf.flush()
    p = subprocess.Popen(["bash", "-c", cmd], cwd=code, env=env, stdout=lf, stderr=subprocess.STDOUT,
                         start_new_session=True)               # own process group: TERM reaches the whole tree
    lf.close()
    STATE["procs"][t["id"]] = (p, time.time(), log)
    with open(os.path.join(a.out, "log", "pidmap_%s.txt" % ctx["SEG"]), "a") as f:
        f.write("%s %d\n" % (t["id"], p.pid))
    say("start %-14s stage %d est %5ds pid %d%s" % (t["id"], t["stage"], t["est_s"], p.pid,
                                                     "" if code == ctx["BASE_CODE"] else "  tree " + code))


def tree_first_line(code):
    try:
        return open(os.path.join(code, "COMMIT.txt")).readline().strip()
    except OSError:
        return ""


def tree8(code):
    ln = tree_first_line(code).split()
    return ln[1][:8] if len(ln) >= 2 and ln[0] == "commit" else "?"


class Appender(object):
    """reads $OUT/queue/append.jsonl incrementally (complete lines only); validates; returns new tasks"""

    def __init__(self, out, ctx):
        self.path = os.path.join(out, "queue", "append.jsonl")
        self.sealed = os.path.join(out, "queue", "SEALED")
        self.pos = 0
        self.ctx = ctx
        self.expects = {}

    def poll(self, known):
        new = []
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return new
        if size <= self.pos:
            return new
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            buf = f.read(size - self.pos)
        end = buf.rfind(b"\n")
        if end < 0:
            return new
        self.pos += end + 1
        for ln in buf[:end + 1].decode("utf-8", "replace").splitlines():
            if not ln.strip():
                continue
            try:
                t = json.loads(ln)
                for k in ("id", "stage", "cmd", "est_s", "code", "tree_sha"):
                    if k not in t:
                        raise ValueError("missing " + k)
                if t["stage"] not in (2, 3):
                    raise ValueError("stage %r (appended tasks are stage 2 or 3)" % t["stage"])
                if t["id"] in known:
                    raise ValueError("duplicate id")
                for d in t.get("after", []):
                    if d not in known and d not in [x["id"] for x in new]:
                        raise ValueError("unknown dependency " + d)
            except Exception as e:
                say("APPEND REFUSED line %r: %s" % (ln[:120], e))
                continue
            if t["tree_sha"] not in tree_first_line(t["code"]):
                say("APPEND %s: tree %s COMMIT.txt %r does not name %s: rc 2, not started"
                    % (t["id"], t["code"], tree_first_line(t["code"]), t["tree_sha"]))
                t["_bad_tree"] = True
            if t.get("expect"):
                self.expects[t["id"]] = t["expect"]
            say("APPEND %-14s stage %d est %5ds tree %s" % (t["id"], t["stage"], t["est_s"], t["code"]))
            new.append(t)
        return new

    def is_sealed(self):
        return os.path.exists(self.sealed)


def kill_all(sig=signal.SIGTERM, grace=30):
    for tid, (p, _, _) in STATE["procs"].items():
        if p.poll() is None:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
    t0 = time.time()
    while time.time() - t0 < grace and any(p.poll() is None for p, _, _ in STATE["procs"].values()):
        time.sleep(1)
    for tid, (p, _, _) in STATE["procs"].items():
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def on_usr1(signum, frame):
    STATE["usr1"] = True
    STATE["sig"] = "USR1" if signum == signal.SIGUSR1 else "TERM"


def tail(path, n=12):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


def run_pool(todo, ctx, a, stop_on_critical, opener=None):
    """Run the list (already ordered longest first) with dependencies; return {id: rc}.  A critical failure
    with stop_on_critical TERMs the rest and returns at once.  opener(pending) (open queue): adds appended tasks to
    pending and returns 'go' (keep waiting), 'sealed' (end when empty) or 'deadline' (stop now)."""
    res = {}
    pending = list(todo)
    while True:
        st = opener(pending) if opener else "sealed"
        if st == "deadline":
            say("open-queue deadline: %d running task(s) TERMed (markers unwritten), %d pending not started"
                % (len(STATE["procs"]), len(pending)))
            kill_all()
            STATE["procs"].clear()
            STATE["deadline"] = True
            return res
        if not (pending or STATE["procs"]) and st == "sealed":
            break
        if STATE["usr1"]:
            return res
        for tid in list(STATE["procs"]):
            p, t0, log = STATE["procs"][tid]
            r = p.poll()
            if r is None:
                continue
            del STATE["procs"][tid]
            if r < 0:
                r = 128 - r
            res[tid] = r
            write_rc(a.out, tid, r)
            say("end   %-14s rc %d  wall %ds" % (tid, r, time.time() - t0))
            if r != 0:
                say("task %s FAILED; last log lines:\n%s" % (tid, tail(log)))
                t = ctx["BYID"][tid]
                if stop_on_critical and t.get("critical"):
                    return res
        free = a.slots - len(STATE["procs"])
        for t in list(pending):
            if free <= 0 and t.get("kind") != "gate":            # the gate takes no slot (CPU, seconds)
                continue
            deps = t.get("after", [])
            if any(read_rc(a.out, d) is None for d in deps):
                continue                                         # dependency not finished yet
            if any(read_rc(a.out, d) != 0 for d in deps):
                pending.remove(t)
                res[t["id"]] = 97
                write_rc(a.out, t["id"], 97)
                say("skip  %-14s a dependency failed (rc 97)" % t["id"])
                continue
            pending.remove(t)
            if t.get("_bad_tree"):
                res[t["id"]] = 2
                write_rc(a.out, t["id"], 2)
                continue
            start(t, ctx, a)
            if t.get("kind") != "gate":
                free -= 1
        if st == "sealed" and pending and not STATE["procs"] and all(
                any(read_rc(a.out, d) is None for d in t.get("after", [])) for t in pending):
            for t in pending:
                res[t["id"]] = 98
                say("skip  %-14s unresolvable dependency (rc 98)" % t["id"])
            return res
        time.sleep(a.poll)
    return res


def order(tasks):
    return sorted(tasks, key=lambda t: (-float(t["est_s"]), t["id"]))


def check_inputs(spec, ctx):
    probs = []
    for p in spec.get("inputs_must_exist", []):
        q = subst(p, ctx)
        if not os.path.exists(q):
            probs.append("missing input " + q)
    if not os.path.isfile(os.path.join(ctx["CODE"], "COMMIT.txt")):
        probs.append("tree %s has no COMMIT.txt (not a verified deploy)" % ctx["CODE"])
    else:
        first = open(os.path.join(ctx["CODE"], "COMMIT.txt")).readline()
        if spec.get("tree_sha") and spec["tree_sha"] not in first:
            probs.append("COMMIT.txt names %r, expected %s" % (first.strip(), spec["tree_sha"]))
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "dry"))
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code", default=os.environ.get("S5_CODE_ROOT"))
    ap.add_argument("--jobdir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--py", default=os.environ.get("DJ_PY", sys.executable))
    ap.add_argument("--slots", type=int, default=int(os.environ.get("DJ_SLOTS", 6)))
    ap.add_argument("--mem-fraction", type=float, default=float(os.environ.get("DJ_MEM_FRACTION", 0.14)))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("DJ_THREADS", 2)))
    ap.add_argument("--poll", type=float, default=float(os.environ.get("DJ_POLL", 10)))
    ap.add_argument("--max-restarts", type=int, default=int(os.environ.get("DJ_MAX_RESTARTS", 3)))
    a = ap.parse_args(argv)
    if not a.code:
        print("== STOP: --code / S5_CODE_ROOT not set")
        return 2
    if a.slots * a.mem_fraction > 0.92:
        print("== STOP: slots %d x mem fraction %.3f > 0.92 of the GPU" % (a.slots, a.mem_fraction))
        return 2
    spec, tasks = load_tasks(a.tasks)
    seg = "%s_%s" % (os.environ.get("SLURM_JOB_ID", "nojob"), os.environ.get("SLURM_RESTART_COUNT", "0"))
    ctx = {"OUT": a.out, "CODE": a.code, "BASE_CODE": a.code, "JOBDIR": a.jobdir, "PY": a.py, "SEG": seg,
           "BYID": {t["id"]: t for t in tasks}, "EXPECT": os.path.join(a.out, "queue", "expect_merged.json")}
    ctx.update({k: v for k, v in spec.get("vars", {}).items()})
    ctx.update({k: subst(str(v), ctx) for k, v in spec.get("vars", {}).items()})
    probs = check_inputs(spec, ctx)
    st = {s: order([t for t in tasks if t["stage"] == s]) for s in (1, 2, 3)}
    say("tasks %s  out %s  code %s  slots %d  mem fraction %.3f  segment %s"
        % (a.tasks, a.out, a.code, a.slots, a.mem_fraction, seg))
    if a.cmd == "dry":
        for s in (1, 2, 3):
            print("== stage %d (%d tasks, est total %d s)" % (s, len(st[s]), sum(t["est_s"] for t in st[s])))
            for t in st[s]:
                print("   %-14s est %5d s  %s%s%s\n      %s" % (
                    t["id"], t["est_s"], "critical " if t.get("critical") else "",
                    "arm %s " % t["arm"] if t.get("arm") else "",
                    "after %s" % ",".join(t["after"]) if t.get("after") else "", subst(t["cmd"], ctx)))
        crit = [t["est_s"] for t in st[1]]
        est = max(crit + [0]) + sum(t["est_s"] for t in st[2]) / max(1, a.slots) + sum(t["est_s"] for t in st[3])
        print("== crude wall estimate %.0f min (stage-1 max + stage-2 sum / slots + stage 3)" % (est / 60))
        for p in probs:
            print("== PROBLEM " + p)
        print("== DRY %s (%d problems)" % ("OK" if not probs else "FAILED", len(probs)))
        return 0 if not probs else 2

    for d in ("done", "log", "queue"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    if probs:
        for p in probs:
            say("STOP: " + p)
        return 2
    if os.path.exists(os.path.join(a.out, "done", "STOP")):
        say("STOP marker present (%s): an earlier segment stopped the job; refusing"
            % open(os.path.join(a.out, "done", "STOP")).read().strip())
        return 1
    if int(os.environ.get("SLURM_RESTART_COUNT", 0)) > a.max_restarts:
        say("restart cap %d reached" % a.max_restarts)
        return 6
    signal.signal(signal.SIGUSR1, on_usr1)
    signal.signal(signal.SIGTERM, on_usr1)                      # scancel / preemption: same clean stop, no requeue
    sampler = subprocess.Popen([a.py, "-B", os.path.join(a.jobdir, "gpu_sampler.py"),
                                "--pidmap", os.path.join(a.out, "log", "pidmap_%s.txt" % seg),
                                "--csv", os.path.join(a.out, "log", "gpu_samples_%s.csv" % seg),
                                "--peak", os.path.join(a.out, "log", "gpu_peak_%s.json" % seg),
                                "--interval", os.environ.get("DJ_SAMPLE_S", "60")],
                               stdout=open(os.path.join(a.out, "log", "gpu_sampler_%s.log" % seg), "a"),
                               stderr=subprocess.STDOUT)

    def finish(code, why):
        sampler.terminate()
        say("FINISH rc %d: %s" % (code, why))
        summ = {t["id"]: read_rc(a.out, t["id"]) for t in tasks}
        with open(os.path.join(a.out, "log", "rcs_%s.json" % seg), "w") as f:
            json.dump({"rc": code, "why": why, "tasks": summ, "dropped": dropped_load(a.out)}, f, indent=1)
        for tid, r in summ.items():
            print("   %-14s %s" % (tid, "not run" if r is None else "rc %d" % r))
        return code

    def requeue():
        say("USR1/TERM: stopping %d running task(s); their markers stay unwritten" % len(STATE["procs"]))
        kill_all()
        if STATE["sig"] != "USR1":
            return finish(124, "TERM (scancel / preemption): stopped, NOT requeued (done markers resume a resubmit)")
        if os.environ.get("DJ_SIGNAL_REQUEUE", "1") == "1" and os.environ.get("SLURM_JOB_ID"):
            r = subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]]).returncode
            say("scontrol requeue rc %d" % r)
        return finish(0, "time limit near: requeued (done markers resume)")

    def stop(why):
        kill_all()
        with open(os.path.join(a.out, "done", "STOP"), "w") as f:
            f.write(why + "\n")
        return finish(1, "STOP: " + why)

    def todo(stage_tasks):
        out = []
        for t in stage_tasks:
            r = read_rc(a.out, t["id"])
            if r == 0:
                say("skip  %-14s finished earlier (rc 0)" % t["id"])
                continue
            if r is not None and r != 124 and not t.get("critical"):
                say("skip  %-14s failed earlier (rc %d), not retried" % (t["id"], r))
                continue
            out.append(t)
        return out

    # prio 1 first (preflight, the EARLY 2-step arm-A gate runs + gate_early), then critical, then longest first.
    # ---- stages 1 + 2 AT ONCE (Sanaa 11 Nov: no smoke barrier).  Critical tasks (preflight, arm A) first, then
    # longest first; the gate starts the moment both A runs end (it takes no slot).  A failed preflight / arm A / gate
    # kills every running task at once and writes STOP.  Any other arm's failure (also in its first steps) ends only
    # that arm.
    pool = [t for t in st[1] + st[2] if t.get("kind") != "smoke"]
    pool = sorted(pool, key=lambda t: (-int(t.get("prio", 0)), not t.get("critical"), -float(t["est_s"]), t["id"]))
    app = Appender(a.out, ctx)
    deadline = time.time() + float(os.environ.get("DJ_OPEN_DEADLINE_S", 9600))
    st3_extra = []
    say("OPEN QUEUE: append to %s, seal with %s; deadline in %.0f s" % (app.path, app.sealed, deadline - time.time()))

    def opener(pending):
        new = app.poll(ctx["BYID"])
        for t in new:
            ctx["BYID"][t["id"]] = t
            if t["stage"] == 3:
                st3_extra.append(t)
                continue
            pool.append(t)
            r = read_rc(a.out, t["id"])
            if r == 0 or (r is not None and r != 124 and not t.get("critical")):
                say("skip  %-14s finished earlier (rc %d)" % (t["id"], r))
                continue
            pending.append(t)
        if new:
            pending.sort(key=lambda t: (-int(t.get("prio", 0)), not t.get("critical"), -float(t["est_s"]), t["id"]))
        if time.time() > deadline:
            return "deadline"
        return "sealed" if app.is_sealed() else "go"
    run_pool(todo(pool), ctx, a, stop_on_critical=True, opener=opener)
    if STATE["usr1"]:
        return requeue()
    for t in pool:
        if t.get("critical") and read_rc(a.out, t["id"]) != 0:
            why = ("gate %s rc %s (arm A does not reproduce the reference arm-A run)" if t.get("kind") == "gate"
                   else "critical task %s rc %s") % (t["id"], read_rc(a.out, t["id"]))
            return stop(why)
    say("stages 1+2 done (%s); the early gate passed (arm A reproduces the reference run bit for bit)"
        % ("open-queue DEADLINE, not sealed" if STATE.get("deadline") else "sealed"))
    # ---- stage 3 (one at a time): base + appended stage-3 tasks; expect.json + appended expects; per-task tree map
    ctx["ARMS_PRESENT"] = " ".join(t["id"] for t in pool if t.get("kind") == "arm") or "none"
    ex = json.load(open(os.path.join(a.jobdir, "expect.json")))
    ex["tasks"].update(app.expects)
    with open(ctx["EXPECT"], "w") as f:
        json.dump(ex, f, indent=1)
    tm, codes = {}, {}
    for t in pool:
        if t.get("kind") == "arm" and not t.get("_bad_tree") and read_rc(a.out, t["id"]) is not None:   # ran
            c = task_code(t, ctx)
            tm.setdefault(tree8(c), set()).add(t["arm"])
            codes[tree8(c)] = c
    ctx["TREE_MAP"] = ";".join("%s:%s" % (k, ",".join(sorted(v))) for k, v in sorted(tm.items())) or "none:none"
    ctx["TREE_CODES"] = ";".join("%s=%s" % kv for kv in sorted(codes.items()))
    say("stage 3: tree map %s" % ctx["TREE_MAP"])
    st[3] = order(st[3] + st3_extra)
    a3 = argparse.Namespace(**vars(a))
    a3.slots = 1
    run_pool(todo(st[3]), ctx, a3, stop_on_critical=False)
    if STATE["usr1"]:
        return requeue()
    bad = [t["id"] for t in pool + st[3] if read_rc(a.out, t["id"]) != 0]
    if STATE.get("deadline"):
        bad.append("open-queue deadline (not sealed / unfinished tasks)")
    return finish(1 if bad else 0, "failed: %s" % bad if bad else "all stages done")


if __name__ == "__main__":
    sys.exit(main())
