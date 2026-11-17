"""p2d.jobs -- packing a stage's tasks as parallel processes on one GPU (or CPU workers), resumable.

Memory caps (standing practice: parallel runs on one card, caps from MEASURED peaks):
    cap_gb(task) = resources.cap_factor x resources.peaks_gb[task.mem_class]      (cap_factor >= 1.8, refused below)
    XLA_PYTHON_CLIENT_MEM_FRACTION = cap_gb / resources.gpu_mem_gb, XLA_PYTHON_CLIENT_PREALLOCATE=false
    tasks start, longest first, while the sum of the running caps fits in gpu_mem_gb (a task whose cap alone exceeds
    the card is refused at planning time)
A task class without a measured peak is refused (no guessed memory).  Resume: a task whose done marker exists is
skipped; a task that failed resources.max_tries times is not retried (its rc file is kept).  Stop: SIGTERM / SIGUSR1
-> every running child gets SIGTERM, then each NAMED child is waited for with a timeout (resources.stop_timeout_s),
then killed; never a bare wait.  Exit 143 so the job script requeues."""
import json
import os
import signal
import subprocess
import sys
import time

from .config import Refused


class Task:
    def __init__(self, id, cmd, env=None, mem_class=None, gpu=True, done=None, est=1.0, cwd=None, log=None):
        self.id, self.cmd, self.env = id, list(cmd), dict(env or {})
        self.mem_class, self.gpu, self.done, self.est, self.cwd, self.log = mem_class, gpu, done, est, cwd, log

    def as_dict(self):
        return dict(id=self.id, cmd=self.cmd, env=self.env, mem_class=self.mem_class, gpu=self.gpu, done=self.done,
                    est=self.est, cwd=self.cwd)


def caps(cfg, tasks):
    fac = cfg.get_float("resources.cap_factor")
    if fac < 1.8:
        raise Refused("resources.cap_factor %g < 1.8 (cap >= 1.8 x the measured peak)" % fac)
    tot = cfg.get_float("resources.gpu_mem_gb")
    cfg.section("resources.peaks_gb")
    out = {}
    for t in tasks:
        if not t.gpu:
            out[t.id] = 0.0
            continue
        if not (t.mem_class and cfg.has("resources.peaks_gb.%s" % t.mem_class)):
            raise Refused("task %s: no measured peak for memory class %r (resources.peaks_gb)" % (t.id, t.mem_class))
        c = fac * cfg.get_float("resources.peaks_gb.%s" % t.mem_class)
        if c > tot:
            raise Refused("task %s: cap %.1f GB > the card's %.1f GB" % (t.id, c, tot))
        out[t.id] = c
    return out, tot


def plan(cfg, tasks):
    cp, tot = caps(cfg, tasks)
    todo = [t for t in sorted(tasks, key=lambda x: -x.est) if not (t.done and os.path.exists(t.done))]
    return dict(n=len(tasks), todo=[dict(t.as_dict(), cap_gb=cp[t.id], mem_fraction=(cp[t.id] / tot if t.gpu else None))
                                    for t in todo], skipped=len(tasks) - len(todo), gpu_mem_gb=tot)


def tries(rc_dir, tid):
    p = os.path.join(rc_dir, tid + ".rc")
    try:
        return sum(1 for ln in open(p) if ln.strip() and int(ln.split()[0]) > 0 and int(ln.split()[0]) != 143)
    except OSError:
        return 0


def run(cfg, tasks, work, label, dry=False, say=print):
    """run every task not done; returns the number that failed"""
    P = plan(cfg, tasks)
    if dry:
        say("[dry] %s: %d tasks, %d already done, card %.1f GB" % (label, P["n"], P["skipped"], P["gpu_mem_gb"]))
        for t in P["todo"]:
            say("[dry]   %s cap %s GB mf %s: %s" % (t["id"], t["cap_gb"], t["mem_fraction"], " ".join(t["cmd"])))
        return 0
    cp, tot = caps(cfg, tasks)
    ncpu = cfg.get_int("resources.cpu_workers")
    maxt = cfg.get_int("resources.max_tries")
    stop_to = cfg.get_float("resources.stop_timeout_s")
    rc_dir = os.path.join(work, "done")
    os.makedirs(rc_dir, exist_ok=True)
    os.makedirs(os.path.join(work, "log"), exist_ok=True)
    todo = []
    for t in sorted(tasks, key=lambda x: -x.est):
        if t.done and os.path.exists(t.done):
            continue
        if tries(rc_dir, t.id) >= maxt:
            say("%s: task %s used %d tries: not retried" % (label, t.id, maxt))
            continue
        todo.append(t)
    live = []
    state = {"stop": False}

    def stop(signum, _frame):
        state["stop"] = True
        say("%s: signal %d: stopping %d children" % (label, signum, len(live)))
        for p, _lf, _t, _t0 in live:
            try:
                p.terminate()
            except OSError:
                pass
        for p, lf, t, _t0 in live:
            try:
                p.wait(timeout=stop_to)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(timeout=stop_to)
                except subprocess.TimeoutExpired:
                    say("%s: child %s (pid %d) did not exit after kill" % (label, t.id, p.pid))
            lf.close()
        sys.exit(143)
    for sg in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
        if sg is not None:
            signal.signal(sg, stop)
    failed = 0
    while todo or live:
        used = sum(cp[x[2].id] for x in live)
        ncpu_live = sum(1 for x in live if not x[2].gpu)
        started = False
        for t in list(todo):
            fits = (used + cp[t.id] <= tot) if t.gpu else (ncpu_live < ncpu)
            if not fits:
                continue
            env = dict(os.environ, **{k: str(v) for k, v in t.env.items()})
            if t.gpu:
                env.update(XLA_PYTHON_CLIENT_PREALLOCATE="false",
                           XLA_PYTHON_CLIENT_MEM_FRACTION="%.4f" % (cp[t.id] / tot))
            lf = open(t.log or os.path.join(work, "log", t.id + ".log"), "a")
            lf.write("== %s start %s job %s cap %.2f GB\n" % (t.id, time.strftime("%F %T"),
                                                               os.environ.get("SLURM_JOB_ID"), cp[t.id]))
            lf.flush()
            p = subprocess.Popen(t.cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=t.cwd)
            live.append((p, lf, t, time.time()))
            todo.remove(t)
            used += cp[t.id]
            ncpu_live += 0 if t.gpu else 1
            started = True
            say("%s: start %s (pid %d)" % (label, t.id, p.pid))
        for x in list(live):
            p, lf, t, t0 = x
            if p.poll() is None:
                continue
            lf.close()
            with open(os.path.join(rc_dir, t.id + ".rc"), "a") as fh:
                fh.write("%d %s %.0f\n" % (p.returncode, time.strftime("%F %T"), time.time() - t0))
            if p.returncode == 0 and t.done:
                with open(t.done, "w") as fh:
                    json.dump(dict(rc=0, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), fh)
            failed += int(p.returncode != 0)
            say("%s: end %s rc %d" % (label, t.id, p.returncode))
            live.remove(x)
        if not started:
            time.sleep(2)
    return failed
