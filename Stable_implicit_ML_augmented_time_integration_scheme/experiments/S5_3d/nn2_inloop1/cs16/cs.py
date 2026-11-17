"""cs.py -- the conduction-strength sweep's scheduler (16 Nov; coord/cs_build_spec.md + Sanaa's rulings).  No jax here.
One L40S, packed processes (each with its own XLA memory cap, >= 1.8 x the measured peak), a dependency DAG, LONGEST
FIRST among the ready tasks, resumable (done markers / rc files; a task with 2 failed tries is given up and its
dependents skipped and recorded).  Phases (cs.slurm):
  build   setup:C (cs_case.py setup: spin-up, h_RK3, window, record)  ->  ref:C (cs_ltj.py ref: sfc's reference
          stage, ltj job 1's path)  +  prices:C (cs_ltj.py prices: ljc's locked-style table, nof's in-run cost only)
          ->  q:C:N (cs_solver.py HERM --max-steps CS_QSTEPS at every candidate rung of QRUNGS)  ->  cs_qsum.py
  runs    every (arm, case, N) of ladder.json: cs_solver.py HERM | HERMES (wp_solver's commands), longest first
  tables  per case ALONE (cap CS_MF_TABLE): cs_table.py table at the HERM/HERMES 3 dts (smallest, middle, largest
          completed N), wp_report agree (per-rung table when the 3-dt fits disagree)
  report  wp_report5b.py + wp_report6.py over this run's plan (no jax) + cs_report.py (the kappa0 table, endpoints)
  dry     every task type on the cases of --cases, short (spin-up / reference / runs truncated), then one table each
    python -B cs.py build|runs|tables|plan|dry --out RUN [--cases C ...]"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
WP = os.path.join(INL, "wp16")
PY = sys.executable
MAX_TRIES = 2
sys.path.insert(0, CODE)
import cs_case as CC  # noqa: E402  (pure python)

# candidate rungs of the q probe = wp16's HERM ladders, interleaved by sqrt(2) (same T_phys: N <-> the same physical dt)
QRUNGS = {"KH": (20, 28, 40, 57, 80, 113, 160, 226, 320, 453, 640, 905, 1280),
          "TGV": (20, 26, 33, 46, 65, 92, 130, 184, 260, 368, 520, 735, 1040)}
STAGE1 = ("TGVk0p1_64", "TGVk0p2_64", "TGVk0p252_64", "TGVk0p317_64", "TGVk0p4_64", "TGVk0p8_64",
          "KHk0p0101_64", "KHk0p0336_64", "KHk0p0502_64", "KHk0p075_64")       # Sanaa 16 Nov: KH 0.112, 0.373 left out
WP16_LADDER = {"KH": (20, 40, 80, 160, 320, 640, 1280), "TGV": (20, 33, 65, 130, 260, 520, 1040)}


def say(m):
    print("[cs %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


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


def paths(out):
    return dict(cases=os.path.join(out, "cases"), ref_out=os.path.join(out, "ref_out"),
                ref_work=os.path.join(out, "ref_work"), prices=os.path.join(out, "prices"),
                qprobe=os.path.join(out, "qprobe"), solver=os.path.join(out, "solver"))


def env_common(out):
    P = paths(out)
    return dict(LTJ_CASE_ROOT=P["cases"], G10P_SRC_OUT=P["ref_out"], G10P_SRC_WORK=P["ref_work"],
                G10P_PRICE_ROOT=P["prices"])


def mf(kind):
    return os.environ.get({"setup": "CS_MF_SETUP", "ref": "CS_MF_REF", "prices": "CS_MF_PRICES", "q": "CS_MF_SOLVER",
                           "solver": "CS_MF_SOLVER", "table": "CS_MF_TABLE", "samples": "CS_MF_REF"}[kind],
                          "0.085" if kind != "table" else "0.95")


# ------------------------------------------------------------------------------------------------ the DAG pool
class Task:
    def __init__(self, tid, cmd, env=None, kind="x", deps=(), est=1.0, done=None):
        self.id, self.cmd, self.env, self.kind, self.deps, self.est = tid, cmd, dict(env or {}), kind, list(deps), est
        self.done_fn = done


def rc_lines(out, tid):
    p = os.path.join(out, "done", tid + ".rc")
    try:
        return [ln.split() for ln in open(p) if ln.strip()]
    except OSError:
        return []


def ok(out, t):
    if t.done_fn is not None and t.done_fn():
        return True
    return any(x[0] == "0" for x in rc_lines(out, t.id))


def given_up(out, t):
    return os.path.exists(os.path.join(out, "done", t.id + ".final")) or \
        sum(1 for x in rc_lines(out, t.id) if int(x[0]) > 0) >= MAX_TRIES


def run_dag(out, tasks, nproc, label):
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    os.makedirs(os.path.join(out, "log"), exist_ok=True)
    T = {t.id: t for t in tasks}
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
            except Exception:                                   # noqa: BLE001
                x[0].kill()
        say("%s: TERM: %d children stopped" % (label, len(live)))
        sys.exit(143)
    signal.signal(signal.SIGTERM, term)
    say("%s: %d tasks, %d at a time" % (label, len(tasks), nproc))
    while True:
        state = {}
        for t in tasks:
            if ok(out, t):
                state[t.id] = "ok"
            elif given_up(out, t):
                state[t.id] = "failed"
        for t in tasks:                                         # dependents of a failed task: skipped (recorded)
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
            if len(live) >= nproc:
                break
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=mf(t.kind),
                       **t.env)
            lf = open(os.path.join(out, "log", t.id.replace(":", "_") + ".log"), "a")
            lf.write("== %s start %s job %s seg %s mf %s\n" % (t.id, time.strftime("%F %T"), os.environ.get("SLURM_JOB_ID"),
                                                                os.environ.get("SLURM_RESTART_COUNT", "0"), mf(t.kind)))
            lf.flush()
            p = subprocess.Popen(t.cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=SI)
            live.append((p, lf, t.id, time.time()))
            say("start %s (pid %d, mf %s)" % (t.id, p.pid, mf(t.kind)))
        time.sleep(5)
        for x in list(live):
            p, lf, tid, t0 = x
            if p.poll() is not None:
                lf.close()
                with open(os.path.join(out, "done", tid + ".rc"), "a") as fh:
                    fh.write("%d %s %.0f\n" % (p.returncode, time.strftime("%F %T"), time.time() - t0))
                say("end %s rc %d (%.0f s)" % (tid, p.returncode, time.time() - t0))
                live.remove(x)
    n = {}
    for t in tasks:
        s = "ok" if ok(out, t) else ("failed/skipped" if given_up(out, t) or os.path.exists(
            os.path.join(out, "done", t.id + ".final")) else "not run")
        n[s] = n.get(s, 0) + 1
    say("%s: done %s" % (label, n))
    return 0 if set(n) == {"ok"} else 1


# ------------------------------------------------------------------------------------------------ task lists
def est_case(out, c, what):
    """longest-first weights from the probe (h_RK3 -> W) or the setup record"""
    rec = rjson(os.path.join(paths(out)["cases"], c, "setup.json"), {}) or {}
    pr = rjson(os.path.join(os.environ.get("CS_PROBE", ""), "cases", "probe", c + ".json"), {}) or {}
    W = rec.get("window") or (pr.get("window") or {}).get("W") or 10000
    if what == "setup":
        return float((pr.get("est") or {}).get("spinup_steps") or 1e4) * 1.0
    return 14.0 * W


def solver_cmd(out, arm, case, N, root, max_steps=None):
    o = os.path.join(root, arm)
    cmd = [PY, "-B", os.path.join(CODE, "cs_solver.py"), arm, "run", "--case", case, "--N", str(N),
           "--arm", "plain" if arm == "HERM" else "IL2", "--out", o, "--no-save", "--no-eps"]
    if max_steps:
        cmd += ["--max-steps", str(max_steps)]
    e = dict(env_common(out), IL_REC_OFF="1", NOF_OUT=o)
    if arm == "HERMES":
        e.update(IL_DATA_ROOT=os.path.join(o, "no_rec"), N2D3_NET=os.environ["WP_NET_ZM"],
                 N2D3_NET_SHA256=os.environ["WP_NET_ZM_SHA256"], N2D3_V3_NET_STOP_READS="D")
    return cmd, e


def solver_dir(root, arm, case, N, smoke=False):
    return os.path.join(root, arm, case, "N%04d" % N, ("plain" if arm == "HERM" else "IL2") + ("_smoke" if smoke else ""))


def build_tasks(out, cases, qsteps, ref_extra=(), setup_dry=False):
    P = paths(out)
    E = env_common(out)
    T = []
    for c in cases:
        fl = CC.CASES[c]["flow"]
        T.append(Task("setup:%s" % c, [PY, "-B", os.path.join(CODE, "cs_case.py"), "setup", "--case", c, "--root",
                                       P["cases"]], E, "setup", (), est_case(out, c, "setup"),
                      done=lambda c=c: bool((rjson(os.path.join(P["cases"], c, "setup.json"), {}) or {}).get("complete"))))
        T.append(Task("ref:%s" % c, [PY, "-B", os.path.join(CODE, "cs_ltj.py"), "ref", "--out", P["ref_out"], "--work",
                                     P["ref_work"], "--case", c, "--stock-work", P["ref_work"]] + list(ref_extra),
                      dict(E, LTJ_MON=os.path.join(out, "mon"), LTJ_DUMP=os.path.join(out, "dump")), "ref",
                      ["setup:%s" % c], est_case(out, c, "ref")))
        T.append(Task("prices:%s" % c, [PY, "-B", os.path.join(CODE, "cs_prices.py"), "--case", c,
                                        "--price-root", P["prices"]], E, "prices", ["setup:%s" % c], 100.0))
        T.append(Task("samples:%s" % c, [PY, "-B", os.path.join(CODE, "cs_samples.py"), "--case", c, "--work",
                                         os.path.join(out, "work")], E, "samples", ["ref:%s" % c],
                      0.75 * est_case(out, c, "ref") / 3.5,
                      done=lambda c=c: _samples_done(out, c)))
        for N in QRUNGS[fl]:
            cmd, e = solver_cmd(out, "HERM", c, N, P["qprobe"], max_steps=qsteps)
            T.append(Task("q:%s:%d" % (c, N), cmd, e, "q", ["ref:%s" % c, "prices:%s" % c], 50.0 + N / 100.0,
                          done=lambda c=c, N=N: os.path.exists(os.path.join(solver_dir(P["qprobe"], "HERM", c, N, True),
                                                                             "passes.csv"))))
    return T


def plan_of(out):
    return rjson(os.path.join(out, "plan.json"))


def run_tasks(out):
    """ladder.json {case: {"N": [...]}} -> plan.json (wp layout: flows, tasks kind solver) + the DAG tasks"""
    lad = rjson(os.path.join(out, "ladder.json"))
    if not lad:
        raise SystemExit("cs: no ladder.json in %s" % out)
    tasks, ptasks = [], []
    for c, d in lad["cases"].items():
        for N in d["N"]:
            for arm in ("HERM", "HERMES"):
                tid = "%s_%s_N%04d" % (arm, c, N)
                ptasks.append(dict(id=tid, kind="solver", arm=arm, case=c, N=int(N)))
                cmd, e = solver_cmd(out, arm, c, N, paths(out)["solver"])
                rec = rjson(os.path.join(paths(out)["cases"], c, "setup.json"), {}) or {}
                tasks.append(Task(tid, cmd, e, "solver", (), float(N) * (3 if arm == "HERMES" else 2) *
                                  (1.0 + float(d.get("weight", 1.0))),
                                  done=lambda c=c, N=N, arm=arm: bool(rjson(os.path.join(solver_dir(
                                      paths(out)["solver"], arm, c, N), "summary.json"), None))))
    wjson(os.path.join(out, "plan.json"), dict(flows=sorted(lad["cases"]), tasks=ptasks,
                                               note="wp-layout plan of the conduction sweep (cs.py from ladder.json)"))
    return tasks


# ------------------------------------------------------------------------------------------------ phases
def _samples_done(out, c):
    d = os.path.join(out, "work", "samples", c)
    return os.path.isdir(d) and len([f for f in os.listdir(d) if f.startswith("u_k") and f.endswith(".npy")]) >= 3


def table_tasks(out, cases, tag="main"):
    """the V2 table per case ALONE, HERMES families at 3 dts of the q-probe rungs (smallest, middle, largest N)"""
    E = env_common(out)
    T = []
    for c in cases:
        r = QRUNGS[CC.CASES[c]["flow"]]
        sel = sorted(set([r[0], r[len(r) // 2], r[-1]]))
        T.append(Task("table_%s_%s" % (c, tag), [PY, "-B", os.path.join(CODE, "cs_table.py"), "table", "--case", c,
                                                 "--out", out, "--work", os.path.join(out, "work"), "--tag", tag,
                                                 "--dts", "hermes:%s" % ",".join(str(n) for n in sel)],
                      E, "table", ["samples:%s" % c], 1.0,
                      done=lambda c=c: bool((rjson(os.path.join(out, "tables", "%s__%s.json" % (c, tag)), {}) or {}).get(
                          "complete"))))
    return T


def build(a):
    """Job A (Sanaa 16 Nov): builds, references, prices, sample states, q probe (packed), then the V2 tables ALONE"""
    cases = a.cases or list(STAGE1)
    rc = run_dag(a.out, build_tasks(a.out, cases, int(os.environ.get("CS_QSTEPS", "3"))),
                 int(os.environ.get("CS_NPROC", "10")), "build")
    done_s = [c for c in cases if _samples_done(a.out, c)]
    rc = max(rc, run_dag(a.out, table_tasks(a.out, done_s), 1, "tables (alone)"))
    subprocess.call([PY, "-B", os.path.join(CODE, "cs_qsum.py"), "--root", os.path.join(paths(a.out)["qprobe"], "HERM"),
                     "--out", os.path.join(a.out, "report", "qprobe.csv"), "--md",
                     os.path.join(a.out, "report", "qprobe.md")])
    return rc


def runs(a):
    return run_dag(a.out, run_tasks(a.out), int(os.environ.get("CS_NPROC", "10")), "runs")


def completed(out, c):
    got = []
    for f in rjson(os.path.join(out, "plan.json"), {}).get("tasks", []):
        if f["case"] == c and f["arm"] == "HERM":
            sm = rjson(os.path.join(solver_dir(paths(out)["solver"], "HERM", c, f["N"]), "summary.json"), {}) or {}
            if sm.get("complete"):
                got.append(int(f["N"]))
    return sorted(set(got))


def tables(a):
    P = plan_of(a.out)
    E = env_common(a.out)
    work = os.path.join(a.out, "work")
    T = []
    for c in P["flows"]:
        ns = completed(a.out, c)
        if not ns:
            say("tables: %s has no completed HERM run" % c)
            continue
        sel = sorted(set([ns[0], ns[len(ns) // 2], ns[-1]]))
        T.append(Task("table_%s_main" % c, [PY, "-B", os.path.join(CODE, "cs_table.py"), "table", "--case", c, "--out",
                                             a.out, "--work", work, "--tag", "main", "--dts",
                                             "hermes:%s" % ",".join(str(n) for n in sel)], E, "table", (), 1.0,
                      done=lambda c=c: bool((rjson(os.path.join(a.out, "tables", "%s__main.json" % c), {}) or {}).get(
                          "complete"))))
    rc = run_dag(a.out, T, 1, "tables (alone)")
    subprocess.call([PY, "-B", os.path.join(WP, "wp_report.py"), "agree", "--plan", os.path.join(a.out, "plan.json"),
                     "--out", a.out])
    ag = rjson(os.path.join(a.out, "tables", "agree.json"), {})
    T2 = []
    for c in P["flows"]:
        if (ag.get(c) or {}).get("hermes", {}).get("one_fit", True):
            continue
        ns = completed(a.out, c)
        T2.append(Task("table_%s_rungs" % c, [PY, "-B", os.path.join(CODE, "cs_table.py"), "table", "--case", c, "--out",
                                               a.out, "--work", work, "--tag", "rungs", "--dts",
                                               "hermes:%s" % ",".join(str(n) for n in ns)], E, "table", (), 1.0,
                       done=lambda c=c: bool((rjson(os.path.join(a.out, "tables", "%s__rungs.json" % c), {}) or {}).get(
                           "complete"))))
    if T2:
        rc = max(rc, run_dag(a.out, T2, 1, "tables per rung (alone)"))
    return rc


def dry(a):
    """every task type on --cases through the REAL entry points, short: the case build with a truncated spin-up
    (CS_DRY_T0_H x h_RK3(u(0))) and a short window (CS_DRY_W h_RK3; the reference then covers it in full), the locked-style
    price table, the q probe at 2 rungs, HERM + HERMES --max-steps WP_DRY_STEPS, then one dry table per case alone.
    The dry case records carry dry=True (cs_case.setup); nothing of the dry run feeds the main job."""
    cases = a.cases
    E = dict(env_common(a.out), CS_DRY_T0_H=os.environ.get("CS_DRY_T0_H", "60"), CS_DRY_W=os.environ.get("CS_DRY_W", "400"))
    P = paths(a.out)
    steps = os.environ.get("WP_DRY_STEPS", "4")
    T = []
    for c in cases:
        fl = CC.CASES[c]["flow"]
        T.append(Task("setup:%s" % c, [PY, "-B", os.path.join(CODE, "cs_case.py"), "setup", "--case", c, "--root",
                                       P["cases"]], E, "setup", (), 1.0))
        T.append(Task("ref:%s" % c, [PY, "-B", os.path.join(CODE, "cs_ltj.py"), "ref", "--out", P["ref_out"], "--work",
                                     P["ref_work"], "--case", c, "--stock-work", P["ref_work"]],
                      dict(E, LTJ_MON=os.path.join(a.out, "mon"), LTJ_DUMP=os.path.join(a.out, "dump")), "ref",
                      ["setup:%s" % c], 1.0))
        T.append(Task("prices:%s" % c, [PY, "-B", os.path.join(CODE, "cs_prices.py"), "--case", c, "--price-root",
                                        P["prices"]], E, "prices", ["setup:%s" % c], 1.0))
        T.append(Task("samples:%s" % c, [PY, "-B", os.path.join(CODE, "cs_samples.py"), "--case", c, "--work",
                                         os.path.join(a.out, "work")], E, "samples", ["ref:%s" % c], 1.0))
        for N in (8, 20):
            cmd, e = solver_cmd(a.out, "HERM", c, N, P["qprobe"], max_steps=2)
            T.append(Task("q:%s:%d" % (c, N), cmd, dict(E, **e), "q", ["ref:%s" % c, "prices:%s" % c], 1.0))
        for arm in ("HERM", "HERMES"):
            cmd, e = solver_cmd(a.out, arm, c, 20, P["solver"], max_steps=steps)
            T.append(Task("dry_%s_%s" % (arm, c), cmd, dict(E, **e), "solver", ["ref:%s" % c, "prices:%s" % c], 1.0))
    rc = run_dag(a.out, T, int(os.environ.get("CS_NPROC", "10")), "dry")
    subprocess.call([PY, "-B", os.path.join(CODE, "cs_qsum.py"), "--root", os.path.join(P["qprobe"], "HERM"),
                     "--out", os.path.join(a.out, "report", "qprobe.csv"), "--md",
                     os.path.join(a.out, "report", "qprobe.md")])
    for c in cases:
        rc = max(rc, run_dag(a.out, [Task("dry_table_%s" % c, [PY, "-B", os.path.join(CODE, "cs_table.py"), "dry",
                                                                "--case", c, "--out", a.out, "--work",
                                                                os.path.join(a.out, "work"), "--dts", "hermes:20"],
                                          E, "table", (), 1.0)], 1, "dry table %s" % c))
        if os.environ.get("CS_DRY_FULLTABLE") == "1":       # the production table step (all states / tolerances)
            rc = max(rc, run_dag(a.out, table_tasks(a.out, [c], tag="dryfull"), 1, "dry full table %s" % c))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "runs", "tables", "dry"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="*", default=None)
    a = ap.parse_args(argv)
    return {"build": build, "runs": runs, "tables": tables, "dry": dry}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
