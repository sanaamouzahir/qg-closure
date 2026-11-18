"""r4.py -- the rules4 job's scheduler (Sanaa 18 Nov): 4 arms x the cells of r4_cells.json with the round-5 champion,
reusing the sweep's run_1 (cases, references, start states, V2 tables: NOT rebuilt).  No jax here.  cs.py's packed DAG
pool (+ cs9's card-total packing check and OOM-aware retries).
Trees (wp layout, each priced by the unchanged report chain on the SAME V2 tables via tables -> ../../tables):
  R4/A1 .. R4/A4                 the new arms (solver/HERMES|HERM/<case>/N..../IL2|plain)
  R4/B_floor, R4/B_eref          the baselines of the same cells, NOT rerun: solver -> RUN/solver (floor-only sweep) and
                                 RUN/eref/solver (E11 Eref runs); a cell without a baseline run = 'run missing'
Commands
  stage   --run RUN --r4 R4          trees, plans, symlinks (idempotent)
  pre     --run RUN --r4 R4          the GATE (gate cell, FULL window: A1 with the three fixes off vs the sweep's HERMES,
                                     A3 with the exit rule off vs the sweep's HERM: passes / pieces / steps CSVs without
                                     timing columns + the row ledger, bit for bit) and the SMOKE (each arm, smoke cell,
                                     --max-steps R4_SMOKE_STEPS) -> R4/done/r4_gate.json, r4_smoke.json
  runs    --run RUN --r4 R4          refused unless r4_gate.json ok (same tree commit) and r4_smoke.json ok; 192 runs
  report  --run RUN --r4 R4          (no jax) cs_report5c per tree (V2 pricing, runs_all.csv), then r4_report.py
Env: RUN_TREE_COMMIT (the deployed commit), R4_BUDGET_JSON (the derived budget; its BUDGET is passed to A3 / A4 and the
gate), WP_NET_ZM / WP_NET_ZM_SHA256 (the net), CS_NPROC, CS_MF_SOLVER."""
import argparse
import hashlib
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402
import cs9  # noqa: E402,F401  (packing check vs the card total + OOM-aware retries installed on cs)

ARMS = {"A1": "HERMES", "A2": "HERMES", "A3": "HERM", "A4": "HERM"}
VAR = {"HERMES": "IL2", "HERM": "plain"}
CELLS = os.path.join(CODE, "r4_cells.json")
GATE_ENV = {"A1": dict(R4_FIX_CAPS="off", R4_FIX_FLOOR="d", R4_FIX_RATE="off"), "A3": dict(R4_EXIT="off")}
SMOKE_CELL = ("TGVk0p8_64", 130)


def cells():
    return cs.rjson(CELLS)


def budget():
    p = os.environ.get("R4_BUDGET_JSON") or os.path.join(CODE, "r4_budget.json")
    b = cs.rjson(p)
    if not b or not isinstance(b.get("BUDGET"), int):
        raise SystemExit("r4: no derived budget at %s" % p)
    return b["BUDGET"], p, hashlib.sha256(open(p, "rb").read()).hexdigest()


def link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def stage(a):
    C = cells()
    os.makedirs(os.path.join(a.r4, "done"), exist_ok=True)
    for t in list(ARMS) + ["B_floor", "B_eref"]:
        d = os.path.join(a.r4, t)
        os.makedirs(os.path.join(d, "report"), exist_ok=True)
        link(os.path.join("..", "..", "tables"), os.path.join(d, "tables"))
        link(os.path.join("..", "..", "inputs"), os.path.join(d, "inputs"))
        tasks = []
        for c, x in C["cases"].items():
            for N in x["N"]:
                arms = [ARMS[t]] if t in ARMS else ["HERM", "HERMES"]
                for arm in arms:
                    tasks.append(dict(id="%s_%s_%s_N%04d" % (t, arm, c, N), kind="solver", arm=arm, case=c, N=int(N)))
        cs.wjson(os.path.join(d, "plan.json"), dict(flows=sorted(C["cases"]), tasks=tasks,
                                                    note="rules4 tree %s (r4.py); cells from r4_cells.json" % t))
    link(os.path.join(a.run, "solver"), os.path.join(a.r4, "B_floor", "solver"))
    link(os.path.join(a.run, "eref", "solver"), os.path.join(a.r4, "B_eref", "solver"))
    return 0


def task(a, arm, case, N, root, tid, extra_env=None, max_steps=None, est=1.0):
    who = ARMS[arm]
    cmd, e = cs.solver_cmd(a.run, who, case, N, root, max_steps=max_steps)
    cmd[2] = os.path.join(CODE, "r4_solver.py")
    cmd[3] = arm
    e.update(R4_BUDGET=str(budget()[0]))
    if arm in ("A2", "A4"):
        e.update(R4_EREF="on")
    e.update(extra_env or {})
    d = os.path.join(root, who, case, "N%04d" % N, VAR[who] + ("_smoke" if max_steps else ""))
    return cs.Task(tid, cmd, e, "solver", (), est,
                   done=lambda d=d: bool(cs.rjson(os.path.join(d, "summary.json"), None)) and
                   os.path.exists(os.path.join(d, "r4_run.json")))


# ------------------------------------------------------------------------------------------------ gate
def cmp_dirs(da, db):
    """bit-for-bit: passes / pieces / steps CSVs (timing columns dropped, cs_erefcmp's rule) + the row ledger"""
    import cs_erefcmp as EC
    rec = {}
    for f in ("passes.csv", "pieces.csv", "steps.csv"):
        x, y = EC.rows(os.path.join(da, f)), EC.rows(os.path.join(db, f))
        rec[f] = dict(identical=(x is not None and x == y), rows=(None if x is None else len(x)),
                      rows_ref=(None if y is None else len(y)))
        if x is not None and y is not None and x != y:
            for i, (r1, r2) in enumerate(zip(x, y)):
                if r1 != r2:
                    rec[f]["first_diff_row"] = i
                    rec[f]["first_diff_cols"] = sorted(k for k in r1 if r1.get(k) != r2.get(k))[:12]
                    break
    try:
        la = json.load(open(os.path.join(da, "row.json"))).get("ledger")
        lb = json.load(open(os.path.join(db, "row.json"))).get("ledger")
        rec["ledger"] = dict(identical=la == lb)
    except (OSError, ValueError) as ex:
        rec["ledger"] = dict(identical=False, error=str(ex))
    rec["ok"] = all(v["identical"] for v in rec.values() if isinstance(v, dict))
    return rec


def pre(a):
    stage(a)
    C = cells()
    gc, gN = C["gate_cell"]["case"], int(C["gate_cell"]["N"])
    G = os.path.join(a.r4, "gate")
    S = os.path.join(a.r4, "smoke")
    steps = int(os.environ.get("R4_SMOKE_STEPS", "3"))
    T = [task(a, "A1", gc, gN, os.path.join(G, "A1_fixes_off", "solver"), "gate_A1_fixes_off", GATE_ENV["A1"], est=2.0),
         task(a, "A3", gc, gN, os.path.join(G, "A3_exit_off", "solver"), "gate_A3_exit_off", GATE_ENV["A3"], est=2.0)]
    for arm in ARMS:
        T.append(task(a, arm, SMOKE_CELL[0], SMOKE_CELL[1], os.path.join(S, arm, "solver"), "smoke_%s" % arm,
                      max_steps=steps))
    rc = cs.run_dag(a.r4, T, int(os.environ.get("CS_NPROC", "6")), "rules4 gate + smoke")
    gate = dict(case=gc, N=gN, tree_commit=os.environ.get("RUN_TREE_COMMIT"), budget=budget()[0],
                budget_sha256=budget()[2], pool_rc=rc, rule="A1 with fixes (i)-(iii) off == the sweep's HERMES run of the "
                "cell, A3 with the exit rule off == the sweep's HERM run, bit for bit (passes / pieces / steps CSVs "
                "without timing columns, row ledger)", net_sha256=os.environ.get("WP_NET_ZM_SHA256"))
    for arm, sub in (("A1", "A1_fixes_off"), ("A3", "A3_exit_off")):
        who = ARMS[arm]
        da = os.path.join(G, sub, "solver", who, gc, "N%04d" % gN, VAR[who])
        db = os.path.join(a.run, "solver", who, gc, "N%04d" % gN, VAR[who])
        gate[arm] = dict(new=da, sweep=db, **cmp_dirs(da, db))
        rr = cs.rjson(os.path.join(da, "r4_run.json"), {}) or {}
        gate[arm]["r4_run"] = dict(settings=rr.get("settings"), live=rr.get("live"), counters=rr.get("counters"))
    gate["ok"] = bool(gate["A1"]["ok"] and gate["A3"]["ok"])
    cs.wjson(os.path.join(a.r4, "done", "r4_gate.json"), gate)
    sm = dict(case=SMOKE_CELL[0], N=SMOKE_CELL[1], steps=steps, tree_commit=os.environ.get("RUN_TREE_COMMIT"), arms={})
    for arm in ARMS:
        who = ARMS[arm]
        d = os.path.join(S, arm, "solver", who, SMOKE_CELL[0], "N%04d" % SMOKE_CELL[1], VAR[who] + "_smoke")
        su = cs.rjson(os.path.join(d, "summary.json"), {}) or {}
        rr = cs.rjson(os.path.join(d, "r4_run.json"), {}) or {}
        live = (rr.get("live") or [{}])[0]
        chk = dict(summary=bool(su), rc=su.get("rc"), steps=su.get("n_steps"), r4_run=bool(rr),
                   rr_rc=rr.get("rc"), live=live, counters=(rr.get("counters") or [None])[0])
        if who == "HERMES":
            chk["live_ok"] = (live.get("il_gate_full_max"), live.get("il_gate_piece_max"),
                              live.get("piece_floor_reads"), live.get("rate_fix")) == (2.5, 1.1, "D", "on")
        else:
            chk["live_ok"] = (live.get("exit_rule") or {}).get("act") is True
        if arm in ("A2", "A4"):
            chk["live_ok"] = chk["live_ok"] and bool(live.get("eref_rule"))
        chk["ok"] = bool(su) and su.get("rc") in (0, 6) and rr.get("rc") in (0, 6) and su.get("n_steps") == steps and \
            chk["live_ok"]
        sm["arms"][arm] = chk
    sm["ok"] = all(v["ok"] for v in sm["arms"].values())
    cs.wjson(os.path.join(a.r4, "done", "r4_smoke.json"), sm)
    cs.say("rules4 gate %s (A1 %s, A3 %s), smoke %s" % ("PASS" if gate["ok"] else "FAIL", gate["A1"]["ok"],
                                                       gate["A3"]["ok"], "PASS" if sm["ok"] else "FAIL"))
    return 0 if (gate["ok"] and sm["ok"]) else 3


# ------------------------------------------------------------------------------------------------ runs
def sweep_wall(run, who, case, N):
    for x in reversed(cs.rc_lines(run, "%s_%s_N%04d" % (who, case, N))):
        try:
            return float(x[-1])
        except (ValueError, IndexError):
            pass
    return 1000.0


def runs(a):
    g = cs.rjson(os.path.join(a.r4, "done", "r4_gate.json")) or {}
    s = cs.rjson(os.path.join(a.r4, "done", "r4_smoke.json")) or {}
    b, _p, bsha = budget()
    why = []
    if not g.get("ok"):
        why.append("gate not ok")
    if not s.get("ok"):
        why.append("smoke not ok")
    if g.get("tree_commit") != os.environ.get("RUN_TREE_COMMIT"):
        why.append("gate tree %s != this tree %s" % (g.get("tree_commit"), os.environ.get("RUN_TREE_COMMIT")))
    if g.get("budget_sha256") != bsha or g.get("budget") != b:
        why.append("budget file changed since the gate")
    if g.get("net_sha256") != os.environ.get("WP_NET_ZM_SHA256"):
        why.append("net sha differs from the gate's")
    if why:
        cs.say("REFUSED: %s" % "; ".join(why))
        return 2
    stage(a)
    T = []
    for c, x in cells()["cases"].items():
        for N in x["N"]:
            for arm, who in ARMS.items():
                T.append(task(a, arm, c, N, os.path.join(a.r4, arm, "solver"), "R4_%s_%s_N%04d" % (arm, c, N),
                              est=sweep_wall(a.run, who, c, N)))
    return cs.run_dag(a.r4, T, int(os.environ.get("CS_NPROC", "9")), "rules4 runs, %d" % len(T))


# ------------------------------------------------------------------------------------------------ report
def report(a):
    stage(a)
    py = sys.executable
    census = os.path.join(a.run, "inputs", "empty_census.csv")
    rc = 0
    for t in list(ARMS) + ["B_floor", "B_eref"]:
        d = os.path.join(a.r4, t)
        # cs_report5c only: wp_report6 needs a comparator grid (one-arm trees: IndexError) and cs_runtable calls
        # wp_runtable.main, which does not exist (laptop test 18 Nov) -- r4_report.py writes the envelope (wp_report6's
        # front / envelope) and the per-level tables itself
        cmd = [py, "-B", os.path.join(CODE, "cs_report5c.py"), "report", "--plan", os.path.join(d, "plan.json"),
               "--out", d, "--census", census]
        r = subprocess.call(cmd)
        cs.say("report %s: cs_report5c rc %d" % (t, r))
        rc = max(rc, 1 if r else 0)
    r = subprocess.call([py, "-B", os.path.join(CODE, "r4_report.py"), "--run", a.run, "--r4", a.r4])
    cs.say("r4_report rc %d" % r)
    return max(rc, r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "pre", "runs", "report"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--r4", required=True)
    a = ap.parse_args(argv)
    return {"stage": stage, "pre": pre, "runs": runs, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
