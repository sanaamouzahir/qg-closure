"""cs8.py -- STAGE 2 as ONE job with all 4 arms (Sanaa's order 17 Nov): HERM, HERMES (floor-only pieces) and HERM+Eref,
HERMES+Eref (cs_eref, the ruled e_ref source), 7 cases x the approved N lists (ladder.json) = 604 runs, packed in one
cs.py DAG (longest first, caps), after the Eref GATE:
  gate     TGV 0.2, N 20 and 65, HERM and HERMES, --max-steps CS_GATE_STEPS, three variants each (base = cs_solver.py,
           off / on = cs_solver_eref.py CS_PIECE_EREF=off / on) -> cs_erefcmp.py: off must be BIT-IDENTICAL to base.
           FAIL -> the Eref arms are NOT run (the floor-only arms are), recorded in done/eref_gate.json + the report.
  runs     cs6's floor-only tasks (plan.json) + (gate passed) cs7's Eref tasks (eref/plan.json), ONE pool
  tables   cs.tables (the V2 tables; the Eref tree reads the same via eref/tables)
    python -B cs8.py gate|runs|tables --out RUN"""
import json
import os
import subprocess
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402
import cs6  # noqa: F401,E402  (CS_ARMS filter on cs.run_tasks)
import cs7  # noqa: E402

GATE_CASE, GATE_NS = "TGVk0p2_64", (20, 65)


def gate_path(out):
    return os.path.join(out, "done", "eref_gate.json")


def gate(a):
    g = cs.rjson(gate_path(a.out))
    if g is not None:
        cs.say("eref gate: done before (%s)" % g.get("ok"))
        return 0
    S = os.path.join(a.out, "eref_smoke")
    steps = int(os.environ.get("CS_GATE_STEPS", "6"))
    T = []
    for N in GATE_NS:
        for arm in ("HERM", "HERMES"):
            for var in ("base", "off", "on"):
                cmd, e = cs.solver_cmd(a.out, arm, GATE_CASE, N, os.path.join(S, var), max_steps=steps)
                if var != "base":
                    cmd[2] = os.path.join(CODE, "cs_solver_eref.py")
                    e["CS_PIECE_EREF"] = var
                T.append(cs.Task("gate_%s_%s_N%04d" % (var, arm, N), cmd, e, "solver", (), float(N)))
    rc = cs.run_dag(a.out, T, int(os.environ.get("CS_NPROC", "12")), "eref gate")
    r = subprocess.run([cs.PY, "-B", os.path.join(CODE, "cs_erefcmp.py"), "--smoke", S], capture_output=True, text=True)
    ok = r.returncode == 0 and rc == 0
    cs.wjson(gate_path(a.out), dict(ok=ok, runs_rc=rc, cmp_rc=r.returncode, steps=steps, case=GATE_CASE, Ns=list(GATE_NS),
                                    table=os.path.join(S, "eref_smoke.md"), stdout=r.stdout[-4000:],
                                    stderr=r.stderr[-2000:],
                                    rule="off must be bit-identical to base (passes / pieces / steps CSVs, ledger); "
                                         "FAIL -> no Eref arms"))
    md = os.path.join(a.out, "report", "progress.md")
    os.makedirs(os.path.dirname(md), exist_ok=True)
    with open(md, "a") as fh:
        fh.write("\n## Eref gate (smoke) -- %s\n\n%s\n" % ("PASS" if ok else "FAIL (Eref arms NOT run)", r.stdout))
    cs.say("eref gate: %s" % ("PASS" if ok else "FAIL"))
    return 0


def runs(a):
    T = cs.run_tasks(a.out)                              # floor-only arms (writes plan.json)
    g = cs.rjson(gate_path(a.out)) or {}
    if g.get("ok"):
        T += cs7.tasks(a.out)                            # Eref arms (writes eref/plan.json)
    else:
        cs.say("Eref arms NOT run: the gate did not pass (%s)" % gate_path(a.out))
    return cs.run_dag(a.out, T, int(os.environ.get("CS_NPROC", "12")), "stage 2, %d runs" % len(T))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gate", "runs", "tables"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "gate":
        return gate(a)
    if a.cmd == "runs":
        return runs(a)
    return cs.tables(a)


if __name__ == "__main__":
    sys.exit(main())
