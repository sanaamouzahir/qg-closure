"""rc_pool.py -- the memory-aware pool of the radiative-conduction job: cs.run_dag's loop (same task markers, rc lines, logs, skip of
dependents, SIGTERM stop) with ONE change, the admission rule: each task carries its OWN memory cap (its kind's measured
smoke peak x 1.8 / card, in task.env XLA_PYTHON_CLIENT_MEM_FRACTION) and a task starts when
    n_live < NMAX (9, the standing rule)   and   sum over live + it of (cap x card + 512 MiB) <= SHARE x 0.9 x card
(first fit, longest first; a task whose cap alone exceeds the budget runs ALONE when nothing else runs, cs9's alone rule).
SHARE = 1 for one pipeline per card; 1 / k when k grid pipelines share one card (the small-grid job).  OOM retries and
the given-up rule are cs9's (imported: cs9 patches cs.given_up).  Pure python, no jax."""
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
if CS16 not in sys.path:
    sys.path.insert(1, CS16)

NMAX = 9
CTX_MIB = 512
CARD_LIMIT = 0.9


def share():
    v = float(os.environ.get("RC_CARD_SHARE", "1.0"))
    if not 0.0 < v <= 1.0:
        raise SystemExit("rc_pool: RC_CARD_SHARE %r not in (0, 1]" % v)
    return v


def nmax():
    return max(1, min(NMAX, int(os.environ.get("RC_NPROC_MAX", str(NMAX)))))


def task_mf(t):
    import cs
    v = (t.env or {}).get("XLA_PYTHON_CLIENT_MEM_FRACTION")
    return float(v if v is not None else cs.mf(t.kind))


def need_mib(mf, card):
    return float(mf) * float(card) + CTX_MIB


def admit(live_mfs, mf, card, budget, n_max):
    """pure: may a task with cap mf start next to live caps live_mfs?"""
    if len(live_mfs) >= n_max:
        return False
    if not live_mfs:
        return True                                   # alone: always (its cap <= 0.9 is checked when it is made)
    return sum(need_mib(x, card) for x in live_mfs) + need_mib(mf, card) <= budget


def run_dag(out, tasks, label, card=None):
    import cs
    import cs9
    card = float(card or cs9.card_mib())
    budget = share() * CARD_LIMIT * card
    n_max = nmax()
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    os.makedirs(os.path.join(out, "log"), exist_ok=True)
    T = {t.id: t for t in tasks}
    for t in tasks:
        if task_mf(t) > CARD_LIMIT:
            raise SystemExit("rc_pool: task %s cap %.3f > %.2f card" % (t.id, task_mf(t), CARD_LIMIT))
        if any(o for rc, o in cs9.attempts(out, t.id) if rc > 0):
            t.est = -1.0                              # cs9: a task with an OOM attempt goes last
    live = []

    def term(signum, _frame):
        for x in live:
            try:
                x[0].terminate()
            except OSError:
                pass
        for x in live:
            try:
                x[0].wait(timeout=60)
            except Exception:                         # noqa: BLE001
                x[0].kill()
        cs.say("%s: TERM: %d children stopped" % (label, len(live)))
        sys.exit(143)
    signal.signal(signal.SIGTERM, term)
    cs.say("%s: %d tasks, <= %d at a time, memory budget %.0f MiB (share %.2f of 0.9 x %.0f MiB)" % (
        label, len(tasks), n_max, budget, share(), card))
    trace = os.path.join(out, "done", "pool_trace.jsonl")
    while True:
        state = {}
        for t in tasks:
            if cs.ok(out, t):
                state[t.id] = "ok"
            elif cs.given_up(out, t):
                state[t.id] = "failed"
        for t in tasks:
            if t.id not in state and any(state.get(d) == "failed" or (d in T and state.get(d) == "skipped")
                                         for d in t.deps):
                state[t.id] = "skipped"
                fp = os.path.join(out, "done", t.id + ".final")
                if not os.path.exists(fp):
                    with open(fp, "w") as fh:
                        fh.write("skipped: a dependency failed (%s)\n" % [d for d in t.deps if state.get(d) != "ok"])
        running = {x[2] for x in live}
        ready = [t for t in tasks if t.id not in state and t.id not in running and
                 all(state.get(d) == "ok" or d not in T for d in t.deps)]
        if not ready and not live:
            break
        for t in sorted(ready, key=lambda t: -t.est):
            mf = task_mf(t)
            if not admit([x[4] for x in live], mf, card, budget, n_max):
                continue
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", **t.env)
            env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "%.3f" % mf
            lf = open(os.path.join(out, "log", t.id.replace(":", "_") + ".log"), "a")
            lf.write("== %s start %s job %s seg %s mf %.3f\n" % (t.id, time.strftime("%F %T"), os.environ.get("SLURM_JOB_ID"),
                                                                os.environ.get("SLURM_RESTART_COUNT", "0"), mf))
            lf.flush()
            p = subprocess.Popen(t.cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=cs.SI)
            live.append((p, lf, t.id, time.time(), mf))
            cs.say("start %s (pid %d, mf %.3f; live %d, %.0f MiB)" % (t.id, p.pid, mf, len(live),
                                                                       sum(need_mib(x[4], card) for x in live)))
            with open(trace, "a") as fh:
                fh.write('{"utc": "%s", "start": "%s", "mf": %.3f, "live": %d}\n' % (
                    time.strftime("%FT%TZ", time.gmtime()), t.id, mf, len(live)))
        time.sleep(5)
        for x in list(live):
            p, lf, tid, t0, _mf = x
            if p.poll() is not None:
                lf.close()
                with open(os.path.join(out, "done", tid + ".rc"), "a") as fh:
                    fh.write("%d %s %.0f\n" % (p.returncode, time.strftime("%F %T"), time.time() - t0))
                cs.say("end %s rc %d (%.0f s)" % (tid, p.returncode, time.time() - t0))
                live.remove(x)
    n = {}
    for t in tasks:
        s = "ok" if cs.ok(out, t) else ("failed/skipped" if cs.given_up(out, t) or os.path.exists(
            os.path.join(out, "done", t.id + ".final")) else "not run")
        n[s] = n.get(s, 0) + 1
    cs.say("%s: done %s" % (label, n))
    return 0 if set(n) == {"ok"} else 1
