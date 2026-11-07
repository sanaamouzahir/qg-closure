"""ltj_drytest.py -- the CPU dry run of the lean jobs' scheduler (ORCD compute node, NOT the laptop: it spawns
processes).  No jax.  A SIMULATED 46068 MiB card (stub tasks write their use); every case checks its exit code and
markers:
  1 normal       x0 (declared 4000), then y0..y3 (declared 15000, real 3000) after it: y2 is HELD on the budget
                 (3 x 15000 > 0.92 card) until y0 finished and its MEASURED 3000 replaced the declared 15000; 12 a-stubs
                 (declared 4000, real 3000, max 8 alive); a failing task is retried once then final (rc 1), its rc-0
                 dependent is skipped (rc 7) and its '~' (finished) dependent runs; a task failing once then passing
                 releases its dependent (no stale marker); exit 0; the admitted estimate never exceeds 0.92 x card
  2 resume       the same state again: every task final, nothing launched, exit 0 (marker skip)
  3 all fail     every task rc 1 -> exit 10; 3b every GATE fails while a setup passes -> exit 11, reset-failed + rerun;
                 3c every ARMS task fails while the refs pass -> exit 13, reset-failed + rerun
  4 TERM         SIGTERM mid-run (= the USR1 path of the job body): exit 0, no rc for the killed tasks, no stub left alive;
                 a rerun finishes them, exit 0
  5 foreign      a foreign 40000 MiB process on the card: the task is HELD until it exits (memory rule), then runs
  6 preflight    refusals (exit 4): budget 0.95, a memory fraction set, PREALLOCATE unset, an oversubscribed first wave
  7 hard kill    scheduler + task SIGKILLed (a preemption, GraceTime 0): no marker, no try; the rerun fails once then
                 passes with max_tries 2 (a try = an rc marker written, 7 Nov)
    python -B ltj_drytest.py <work dir>"""
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCHED = os.path.join(HERE, "ltj_sched.py")
TOT = 46068
RES = []


def check(name, cond, info=""):
    RES.append((name, bool(cond)))
    print("%s %s %s" % ("OK  " if cond else "FAIL", name, info), flush=True)


def stub(sim, mib, secs, rc=0, grow=True, fail_once=None):
    c = [sys.executable, "-B", SCHED, "stub", "--mib", str(mib), "--secs", str(secs), "--rc", str(rc), "--sim", sim]
    return c + (["--grow"] if grow else []) + (["--fail-once", fail_once] if fail_once else [])


def cfg_of(tasks, **kw):
    c = dict(budget=0.92, margin_mib=2048, max_procs=8, poll_s=1, settle_s=5, max_tries=2,
             declared_mib={"a": 4000, "b": 4000, "f": 4000, "c": 4000, "d": 15000}, tasks=tasks)
    c.update(kw)
    return c


def run(work, name, cfg, env=None, term_after=None, cmd="run"):
    d = os.path.join(work, name)
    os.makedirs(d, exist_ok=True)
    cp = os.path.join(d, "config.json")
    json.dump(cfg, open(cp, "w"), indent=1)
    e = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    e.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    e.update(env or {})
    for k, v in list(e.items()):
        if v is None:
            e.pop(k)
    log = open(os.path.join(d, "%s_%d.log" % (cmd, int(time.time()))), "w")
    p = subprocess.Popen([sys.executable, "-B", SCHED, cmd, "--config", cp, "--state", os.path.join(d, "state"),
                          "--sim", os.path.join(d, "sim"), "--sim-total-mib", str(TOT)], stdout=log, stderr=subprocess.STDOUT,
                         env=e)
    if term_after:
        time.sleep(term_after)
        p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=900)
    log.close()
    return rc, d


def rcs(d):
    out = {}
    rd = os.path.join(d, "state", "rc")
    for f in os.listdir(rd) if os.path.isdir(rd) else []:
        out[f[:-3].replace("__", ":")] = int(open(os.path.join(rd, f)).read().strip())
    return out


def alive_stubs(sim):
    n = 0
    for f in os.listdir(sim) if os.path.isdir(sim) else []:
        if f.startswith("use_"):
            try:
                os.kill(int(f[4:]), 0)
                n += 1
            except OSError:
                pass
    return n


def main(work):
    os.makedirs(work, exist_ok=True)
    # 1 normal
    sim = os.path.join(work, "normal", "sim")
    os.makedirs(sim, exist_ok=True)
    T = [dict(id="x0", type="c", deps=[], cmds=[stub(sim, 1000, 2)])]
    T += [dict(id="y%d" % i, type="d", deps=["x0"], cmds=[stub(sim, 3000, 8)]) for i in range(4)]
    T += [dict(id="a%d" % i, type="a", deps=["y0"], cmds=[stub(sim, 3000, 4)]) for i in range(12)]
    T += [dict(id="b0", type="b", deps=["a0"], cmds=[stub(sim, 3000, 3), stub(sim, 3500, 3)]),
          dict(id="f0", type="f", deps=[], cmds=[stub(sim, 1000, 2, rc=1)]),
          dict(id="g0", type="a", deps=["f0"], cmds=[stub(sim, 1000, 1)]),
          dict(id="h0", type="a", deps=["~f0"], cmds=[stub(sim, 1000, 1)]),
          dict(id="r0", type="b", deps=[], cmds=[stub(sim, 1000, 1, fail_once=os.path.join(sim, "r0.flag"))]),
          dict(id="s0", type="b", deps=["r0"], cmds=[stub(sim, 1000, 1)])]
    t1 = time.time()
    rc, d = run(work, "normal", cfg_of(T))
    r = rcs(d)
    sj = json.load(open(os.path.join(d, "state", "sched.json")))
    check("1 normal: exit 0", rc == 0, "rc %s, %.0f s" % (rc, time.time() - t1))
    check("1 normal: 21 tasks rc 0, f0 rc 1 after 2 tries, g0 skipped rc 7, h0 ('~f0') ran, r0 retried -> s0 ran",
          sum(1 for k, v in r.items() if v == 0) == 21 and r.get("f0") == 1 and sj["tries"].get("f0") == 2 and
          r.get("g0") == 7 and r.get("h0") == 0 and r.get("r0") == 0 and sj["tries"].get("r0") == 2 and
          r.get("s0") == 0, json.dumps(r))
    check("1 normal: measured peak of type d ~3000 (declared 15000)", 2000 <= sj["measured_mib"].get("d", 0) <= 3100,
          str(sj["measured_mib"]))
    check("1 normal: admitted concurrent estimate <= 0.92 card", sj["max_alive_est_mib"] <= 0.92 * TOT,
          "%s of %d" % (sj["max_alive_est_mib"], TOT))
    lg = open([os.path.join(d, x) for x in os.listdir(d) if x.startswith("run_")][0]).read()
    check("1 normal: the first wave was budget-held, later admissions on the measured peak",
          "hold y2: budget" in lg and lg.count("launch y") == 4 and lg.count("launch a") == 12)
    # 2 resume
    rc, d = run(work, "normal", cfg_of(T))
    lg2 = sorted([os.path.join(d, x) for x in os.listdir(d) if x.startswith("run_")])[-1]
    check("2 resume: exit 0, nothing launched (marker skip)", rc == 0 and "launch" not in open(lg2).read())
    # 3 all fail
    sim = os.path.join(work, "allfail", "sim")
    rc, d = run(work, "allfail", cfg_of([dict(id="x%d" % i, type="f", deps=[], cmds=[stub(sim, 500, 1, rc=1)])
                                         for i in range(3)], max_tries=1))
    check("3 all fail: exit 10", rc == 10, "rc %s" % rc)
    # 3b every gate fails while a setup passes (job 28121460's pattern: it exited 0) -> exit 11; reset-failed + rerun
    sim = os.path.join(work, "gates", "sim")
    T3 = [dict(id="setup:S", type="c", deps=[], cmds=[stub(sim, 500, 1)]),
          dict(id="ident:I", type="f", deps=[], gate=True, cmds=[stub(sim, 500, 1, rc=2)]),
          dict(id="ref:S", type="b", deps=["setup:S", "ident:I"], gate=True, cmds=[stub(sim, 500, 1)]),
          dict(id="arms:S", type="a", deps=["ref:S"], cmds=[stub(sim, 500, 1)])]
    rc, d = run(work, "gates", cfg_of(T3))
    r = rcs(d)
    check("3b every gate failed, setup passed: exit 11", rc == 11 and r.get("setup:S") == 0 and r.get("ident:I") == 2
          and r.get("ref:S") == 7, "rc %s %s" % (rc, json.dumps(r)))
    p = subprocess.run([sys.executable, "-B", SCHED, "reset-failed", "--state", os.path.join(d, "state")],
                       capture_output=True, text=True)
    T3b = [dict(t, cmds=[stub(sim, 500, 1)]) for t in T3]                 # the fixed gate now passes
    rc, d = run(work, "gates", cfg_of(T3b))
    r = rcs(d)
    lg = sorted([os.path.join(d, x) for x in os.listdir(d) if x.startswith("run_")])[-1]
    check("3b reset-failed + rerun: setup NOT relaunched (rc-0 marker kept), gates + science run, exit 0",
          p.returncode == 0 and rc == 0 and all(v == 0 for v in r.values()) and len(r) == 4
          and "launch setup:S" not in open(lg).read(), "rc %s %s" % (rc, json.dumps(r)))
    # 3c every ARMS task fails while refs + idents pass (job 28233542's pattern: it exited 0) -> exit 13; reset-failed
    #    + rerun relaunches only the arms and the comparators that ran after them
    sim = os.path.join(work, "armsfail", "sim")
    T3c = [dict(id="ident:I", type="f", deps=[], cmds=[stub(sim, 500, 1)]),
           dict(id="ref:S", type="b", deps=[], gate=True, cmds=[stub(sim, 500, 1)]),
           dict(id="arms:S:plain", type="a", deps=["ref:S"], arms=True, cmds=[stub(sim, 500, 1, rc=1)]),
           dict(id="arms:S:netA", type="a", deps=["ref:S"], arms=True, cmds=[stub(sim, 500, 1, rc=1)]),
           dict(id="cmp:S:rk3", type="c", deps=["ref:S", "~arms:S:plain", "~arms:S:netA"], cmds=[stub(sim, 500, 1, rc=1)])]
    rc, d = run(work, "armsfail", cfg_of(T3c))
    r = rcs(d)
    check("3c every arms task failed, refs passed: exit 13", rc == 13 and r.get("ref:S") == 0
          and r.get("arms:S:plain") == 1 and r.get("arms:S:netA") == 1, "rc %s %s" % (rc, json.dumps(r)))
    p = subprocess.run([sys.executable, "-B", SCHED, "reset-failed", "--state", os.path.join(d, "state")],
                       capture_output=True, text=True)
    T3d = [dict(t, cmds=[stub(sim, 500, 1)]) for t in T3c]
    T3d[3] = dict(T3d[3], cmds=[stub(sim, 500, 1, rc=1)])                 # one arm still fails -> not all: exit 0
    rc, d = run(work, "armsfail", cfg_of(T3d))
    r = rcs(d)
    lg = sorted([os.path.join(d, x) for x in os.listdir(d) if x.startswith("run_")])[-1]
    check("3c reset-failed + rerun: ref NOT relaunched, one arm passes, one fails -> exit 0",
          p.returncode == 0 and rc == 0 and r.get("arms:S:plain") == 0 and r.get("arms:S:netA") == 1
          and r.get("cmp:S:rk3") == 0 and "launch ref:S" not in open(lg).read(), "rc %s %s" % (rc, json.dumps(r)))
    # 4 TERM
    sim = os.path.join(work, "term", "sim")
    T4 = [dict(id="L%d" % i, type="a", deps=[], cmds=[stub(sim, 2000, 40, grow=False)]) for i in range(3)]
    rc, d = run(work, "term", cfg_of(T4, declared_mib={"a": 3000}), term_after=8)
    time.sleep(2)
    check("4 TERM: exit 0, no rc for the killed tasks, no stub alive", rc == 0 and rcs(d) == {} and alive_stubs(sim) == 0,
          "rc %s, rc files %s, alive %d" % (rc, rcs(d), alive_stubs(sim)))
    T4b = [dict(t, cmds=[stub(sim, 2000, 2, grow=False)]) for t in T4]
    rc, d = run(work, "term", cfg_of(T4b, declared_mib={"a": 3000}))
    check("4 TERM: the rerun finishes them, exit 0", rc == 0 and rcs(d) == {"L0": 0, "L1": 0, "L2": 0}, str(rcs(d)))
    # 5 foreign memory
    sim = os.path.join(work, "foreign", "sim")
    os.makedirs(sim, exist_ok=True)
    fp = subprocess.Popen(stub(sim, 40000, 15, grow=False))
    time.sleep(2)
    t1 = time.time()
    rc, d = run(work, "foreign", cfg_of([dict(id="y", type="a", deps=[], cmds=[stub(sim, 3000, 1)])],
                                       declared_mib={"a": 6000}))
    fp.wait()
    lg = open([os.path.join(d, x) for x in os.listdir(d) if x.startswith("run_")][0]).read()
    check("5 foreign: held on the memory rule, then run after the foreign process exited (exit 0)",
          rc == 0 and "hold y: memory" in lg and time.time() - t1 >= 10, "%.0f s" % (time.time() - t1))
    # 6 preflight refusals
    sim = os.path.join(work, "pre", "sim")
    T6 = [dict(id="p%d" % i, type="a", deps=[], cmds=[stub(sim, 1, 1)]) for i in range(6)]
    for nm, cfg, env in (("budget 0.95", cfg_of(T6, budget=0.95), None),
                         ("memory fraction set", cfg_of(T6), {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.22"}),
                         ("PREALLOCATE unset", cfg_of(T6), {"XLA_PYTHON_CLIENT_PREALLOCATE": None}),
                         ("first wave 6 x 12000 > 0.92 card", cfg_of(T6, declared_mib={"a": 12000}), None)):
        rc, d = run(work, "pre", cfg, env=env, cmd="preflight")
        check("6 preflight refuses %s (exit 4)" % nm, rc == 4, "rc %s" % rc)
    rc, d = run(work, "pre", cfg_of(T6[:3], declared_mib={"a": 12000}), cmd="preflight")
    check("6 preflight accepts 3 x 12000 (exit 0)", rc == 0, "rc %s" % rc)
    # 7 hard kill (7 Nov, mit_preemptable GraceTime 0): the scheduler AND its tasks SIGKILLed (no reap, no marker); the
    #   rerun's task fails once then passes: with max_tries 2 it must still pass (a try = an rc marker written)
    sim = os.path.join(work, "hardkill", "sim")
    os.makedirs(sim, exist_ok=True)
    T7 = [dict(id="k0", type="a", deps=[], cmds=[stub(sim, 1000, 60, grow=False)])]
    d7 = os.path.join(work, "hardkill")
    cp7 = os.path.join(d7, "config.json")
    json.dump(cfg_of(T7, declared_mib={"a": 3000}), open(cp7, "w"), indent=1)
    e7 = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    e7.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    lg7 = open(os.path.join(d7, "run_hardkill_%d.log" % int(time.time())), "w")
    p7 = subprocess.Popen([sys.executable, "-B", SCHED, "run", "--config", cp7, "--state", os.path.join(d7, "state"),
                           "--sim", sim, "--sim-total-mib", str(TOT)], stdout=lg7, stderr=subprocess.STDOUT, env=e7)
    time.sleep(8)
    pgs = set()
    for f in os.listdir(sim):
        if f.startswith("use_"):
            try:
                pgs.add(os.getpgid(int(f[4:])))
            except OSError:
                pass
    p7.send_signal(signal.SIGKILL)
    for g in pgs:
        try:
            os.killpg(g, signal.SIGKILL)
        except OSError:
            pass
    p7.wait()
    lg7.close()
    time.sleep(2)
    for f in os.listdir(sim):                            # a SIGKILLed stub leaves its use file behind
        if f.startswith("use_"):
            os.remove(os.path.join(sim, f))
    sj7 = json.load(open(os.path.join(d7, "state", "sched.json")))
    check("7 hard kill: no marker, no try counted (the launch is not a try)", rcs(d7) == {} and len(pgs) == 1
          and int(sj7["tries"].get("k0", 0)) == 0, "tries %s, groups %d" % (sj7.get("tries"), len(pgs)))
    T7b = [dict(t, cmds=[stub(sim, 1000, 1, fail_once=os.path.join(sim, "k0.flag"))]) for t in T7]
    rc, d = run(work, "hardkill", cfg_of(T7b, declared_mib={"a": 3000}))
    sj7 = json.load(open(os.path.join(d, "state", "sched.json")))
    check("7 hard kill: the rerun fails once then passes (2 tries = 2 markers; the old code made it final rc 1)",
          rc == 0 and rcs(d) == {"k0": 0} and sj7["tries"].get("k0") == 2, "rc %s %s tries %s" % (
              rc, rcs(d), sj7.get("tries")))
    nb = sum(1 for _n, v in RES if not v)
    print("DRYTEST %s (%d checks, %d failed)" % ("ALL OK" if not nb else "FAILED", len(RES), nb), flush=True)
    return 1 if nb else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
