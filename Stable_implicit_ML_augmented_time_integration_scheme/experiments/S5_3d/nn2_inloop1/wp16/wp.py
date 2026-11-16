"""wp.py -- the work-precision job's scheduler (KH + TGV; Sanaa's rulings 16 Nov).  No jax in this process.
Phases (wp.slurm; each resumable from its own markers, USR1 -> requeue):
  runs     every task of plan.json, packed WP_NPROC at a time on the one L40S, longest first; one process per task:
             solver  wp_solver.py HERM|HERMES (= il5.slurm one_run's command; IL_REC_OFF=1, --no-save --no-eps)
             cmp     wp_cmp.py run --task ID (its N list / stability record + ladder, sequentially, resumable per N)
           per process XLA_PYTHON_CLIENT_MEM_FRACTION = WP_MF_SOLVER / WP_MF_CMP (caps); rc files under OUT/done/
  tables   per flow ALONE: wp_table.py table at each method's 3 dts (smallest, base, largest COMPLETED rung), then
           wp_report.py agree; a method whose 3-dt fits disagree gets every completed rung measured (tag 'rungs')
  report   wp_report.py (no jax)
    python -B wp.py runs|tables|check --plan P --out O --work W
    python -B wp.py dry --out O --work W        (the dry-run task list: every arm type x both flows, then the tables)"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
PY = sys.executable
HERM_BASE = {"KHr_64": 80, "TGVL_64": 65}
MAX_TRIES = 2


def say(m):
    print("[wp %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def solver_out(out):
    return os.path.join(out, "solver")


def solver_cmd(out, t, max_steps=None):
    arm = "plain" if t["arm"] == "HERM" else "IL2"
    o = os.path.join(solver_out(out), t["arm"])
    cmd = [PY, "-B", os.path.join(CODE, "wp_solver.py"), t["arm"], "run", "--case", t["case"], "--N", str(t["N"]),
           "--arm", arm, "--out", o, "--no-save", "--no-eps"]
    if max_steps:
        cmd += ["--max-steps", str(max_steps)]
    e = dict(IL_REC_OFF="1", NOF_OUT=o)
    if t["arm"] == "HERMES":
        e.update(IL_DATA_ROOT=os.path.join(o, "no_rec"), N2D3_NET=os.environ["WP_NET_ZM"],
                 N2D3_NET_SHA256=os.environ["WP_NET_ZM_SHA256"], N2D3_V3_NET_STOP_READS="D")
    return cmd, e


def solver_dir(out, t, smoke=False):
    arm = ("plain" if t["arm"] == "HERM" else "IL2") + ("_smoke" if smoke else "")
    return os.path.join(solver_out(out), t["arm"], t["case"], "N%04d" % t["N"], arm)


def task_done(out, t):
    if t["kind"] == "solver":
        sm = rjson(os.path.join(solver_dir(out, t), "summary.json"), None)    # written at the end of every run
        return sm is not None or os.path.exists(os.path.join(out, "done", t["id"] + ".final"))
    e = rjson(os.path.join(out, "cmp", "%s__%s" % (t["scheme"], t["variant"]), t["case"], "task_end.json"), {})
    return e.get("rc") == 0 or os.path.exists(os.path.join(out, "done", t["id"] + ".final"))


def est_len(t):
    if t["kind"] == "cmp":
        return 1e6 + sum(t["Ns"]) + (20000 if t.get("search") else 0)
    return t["N"] * (3 if t["arm"] == "HERMES" else 2)


def pool(out, items, nproc, label):
    """items: [(id, cmd, env_add, mem_fraction)], at most nproc at a time; rc to OUT/done/<id>.rc"""
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    os.makedirs(os.path.join(out, "log"), exist_ok=True)
    todo, live = list(items), []
    say("%s: %d to run, %d at a time" % (label, len(todo), nproc))

    def term(signum, _frame):                                   # USR1 path: wp.slurm TERMs this process -> children
        for x in live:
            try:
                x[0].terminate()
            except OSError:
                pass
        for x in live:
            try:
                x[0].wait(timeout=60)
            except Exception:                                   # noqa: BLE001
                x[0].kill()
        say("%s: TERM: %d children stopped" % (label, len(live)))
        sys.exit(143)
    signal.signal(signal.SIGTERM, term)
    while todo or live:
        while todo and len(live) < nproc:
            tid, cmd, ea, mf = todo.pop(0)
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=str(mf), **ea)
            lf = open(os.path.join(out, "log", tid + ".log"), "a")
            lf.write("== %s start %s job %s seg %s mf %s\n" % (tid, time.strftime("%F %T"), os.environ.get("SLURM_JOB_ID"),
                                                                os.environ.get("SLURM_RESTART_COUNT", "0"), mf))
            lf.flush()
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=SI)
            live.append((p, lf, tid, time.time()))
            say("start %s (pid %d, mf %s)" % (tid, p.pid, mf))
        time.sleep(5)
        for x in list(live):
            p, lf, tid, t0 = x
            if p.poll() is not None:
                lf.close()
                with open(os.path.join(out, "done", tid + ".rc"), "a") as fh:
                    fh.write("%d %s %.0f\n" % (p.returncode, time.strftime("%F %T"), time.time() - t0))
                say("end %s rc %d (%.0f s)" % (tid, p.returncode, time.time() - t0))
                live.remove(x)


def tries(out, tid):
    p = os.path.join(out, "done", tid + ".rc")
    try:
        return sum(1 for ln in open(p) if ln.strip() and int(ln.split()[0]) > 0)   # a signal (requeue) is not a try
    except OSError:
        return 0


def runs(a):
    P = rjson(a.plan)
    nproc = int(os.environ.get("WP_NPROC", "10"))
    mfs, mfc = os.environ.get("WP_MF_SOLVER", "0.085"), os.environ.get("WP_MF_CMP", "0.085")
    items = []
    for t in sorted(P["tasks"], key=lambda t: -est_len(t)):
        if task_done(a.out, t):
            continue
        n = tries(a.out, t["id"])
        if n >= MAX_TRIES:
            say("task %s: %d tries used, not retried (rc file kept)" % (t["id"], n))
            if not os.path.exists(os.path.join(a.out, "done", t["id"] + ".final")):
                with open(os.path.join(a.out, "done", t["id"] + ".final"), "w") as fh:
                    fh.write("given up after %d tries\n" % n)
            continue
        if t["kind"] == "solver":
            cmd, ea = solver_cmd(a.out, t)
            items.append((t["id"], cmd, ea, mfs))
        else:
            items.append((t["id"], [PY, "-B", os.path.join(CODE, "wp_cmp.py"), "run", "--plan", a.plan, "--task",
                                    t["id"], "--out", a.out], {}, mfc))
    pool(a.out, items, nproc, "runs")
    return 0


def completed_Ns(out, P):
    """{(case, method): sorted completed N} over this job's runs (method: hermes | ark3 | ark4 | rk3 | rk4)"""
    got = {}
    for t in P["tasks"]:
        if t["kind"] == "solver":
            sm = rjson(os.path.join(solver_dir(out, t), "summary.json"), {})
            if sm.get("complete"):
                got.setdefault((t["case"], "hermes"), set()).add(int(t["N"]))
        else:
            d = os.path.join(out, "cmp", "%s__%s" % (t["scheme"], t["variant"]), t["case"])
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.startswith("N") and f.endswith(".json") and f[1:-5].isdigit():
                    r = rjson(os.path.join(d, f), {})
                    if r.get("completed"):
                        got.setdefault((t["case"], t["scheme"]), set()).add(int(r["N"]))
    return {k: sorted(v) for k, v in got.items()}


def three(ns, base=None):
    if not ns:
        return []
    lo, hi = ns[0], ns[-1]
    if base is None:
        g = math.sqrt(lo * hi)
        base = min(ns, key=lambda n: abs(math.log(n / g)))
    return sorted(set([lo, int(base), hi]))


def table_dts(case, got, which="three"):
    out = []
    for meth in ("hermes", "ark3", "ark4", "rk3", "rk4"):
        ns = got.get((case, meth))
        if not ns:
            continue
        sel = three(ns, HERM_BASE[case] if meth == "hermes" and HERM_BASE[case] in ns else None) if which == "three" \
            else ns
        out.append("%s:%s" % (meth, ",".join(str(n) for n in sel)))
    return out


def tables(a):
    P = rjson(a.plan)
    got = completed_Ns(a.out, P)
    wjson(os.path.join(a.out, "tables", "completed_Ns.json"), {"%s|%s" % k: v for k, v in got.items()})
    mf = os.environ.get("WP_MF_TABLE", "0.95")
    for case in P["flows"]:
        dts = table_dts(case, got, "three")
        items = [("table_%s_main" % case, [PY, "-B", os.path.join(CODE, "wp_table.py"), "table", "--case", case, "--out",
                                           a.out, "--work", a.work, "--tag", "main", "--dts"] + dts, {}, mf)]
        if not rjson(os.path.join(a.out, "tables", "%s__main.json" % case), {}).get("complete"):
            pool(a.out, items, 1, "table %s" % case)
    rc = subprocess.call([PY, "-B", os.path.join(CODE, "wp_report.py"), "agree", "--plan", a.plan, "--out", a.out])
    ag = rjson(os.path.join(a.out, "tables", "agree.json"), {})
    for case in P["flows"]:
        bad = [m for m, v in (ag.get(case) or {}).items() if not v.get("one_fit")]
        if not bad:
            continue
        dts = [x for x in table_dts(case, got, "all") if x.split(":")[0] in bad]
        if not rjson(os.path.join(a.out, "tables", "%s__rungs.json" % case), {}).get("complete"):
            pool(a.out, [("table_%s_rungs" % case, [PY, "-B", os.path.join(CODE, "wp_table.py"), "table", "--case", case,
                                                    "--out", a.out, "--work", a.work, "--tag", "rungs", "--dts"] + dts,
                          {}, mf)], 1, "table %s per-rung (%s)" % (case, bad))
    return rc


def check(a):
    P = rjson(a.plan)
    miss = [t["id"] for t in P["tasks"] if not task_done(a.out, t)]
    tabs = [c for c in P["flows"] if not rjson(os.path.join(a.out, "tables", "%s__main.json" % c), {}).get("complete")]
    say("check: tasks not done %s; tables missing %s" % (miss, tabs))
    return 0 if not (miss or tabs) else 1


def dry(a):
    """every arm type on both flows, short, with the job's caps; then the table step per flow alone"""
    nproc = int(os.environ.get("WP_NPROC", "10"))
    mfs, mfc = os.environ.get("WP_MF_SOLVER", "0.085"), os.environ.get("WP_MF_CMP", "0.085")
    steps = int(os.environ.get("WP_DRY_STEPS", "6"))
    items = []
    for case, nb in HERM_BASE.items():
        for arm in ("HERM", "HERMES"):
            t = dict(arm=arm, case=case, N=nb)
            cmd, ea = solver_cmd(a.out, t, max_steps=steps)
            items.append(("dry_%s_%s" % (arm, case), cmd, ea, mfs))
        for sch, var, N in (("rk4", "cold", 1000), ("ark3", "warm", nb + 20), ("ark4", "warm", nb + 20),
                            ("ark4", "cold", 400 if case == "KHr_64" else 366), ("rk3", "cold", 1000)):
            if sch == "rk3" and case != "TGVL_64":
                continue
            items.append(("dry_%s_%s_%s" % (sch, var, case), [PY, "-B", os.path.join(CODE, "wp_cmp.py"), "dry",
                                                               "--scheme", sch, "--variant", var, "--case", case,
                                                               "--N", str(N), "--steps", str(steps), "--out", a.out],
                          {}, mfc))
    pool(a.out, items, nproc, "dry runs")
    mf = os.environ.get("WP_MF_TABLE", "0.95")
    for case, nb in HERM_BASE.items():
        dts = ["hermes:%d" % nb, "ark3:%d" % (nb + 20), "ark4:%d" % (nb + 20), "rk3:1000", "rk4:1000"]
        pool(a.out, [("dry_table_%s" % case, [PY, "-B", os.path.join(CODE, "wp_table.py"), "dry", "--case", case,
                                              "--out", a.out, "--work", a.work, "--dts"] + dts, {}, mf)], 1,
             "dry table %s" % case)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("runs", "tables", "check", "dry"))
    ap.add_argument("--plan", default=os.path.join(CODE, "plan.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args(argv)
    return {"runs": runs, "tables": tables, "check": check, "dry": dry}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
