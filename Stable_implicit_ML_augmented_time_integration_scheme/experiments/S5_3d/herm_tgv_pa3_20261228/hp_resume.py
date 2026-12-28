"""hp_resume.py -- hp_herm.py UNCHANGED with ONE declared difference (28 Dec, fix of job 34995713): the table child of
a 3-D case (plan dim 3) is hp_table3.py instead of tgv_price_fix_20261228/tcp_table.py (hp_table3 = tcp_table.main
after the tree root is put first; see its doc).  2-D table commands are byte-identical to hp_herm.table_cmd's.
Every phase keeps hp_herm's resume rule: a done phase / a complete table is skipped, so a rerun on job 34995713's OUT
re-does only the 5 missing 3-D hermfam tables, then price + cells.
    python -B hp_resume.py all|tables|price|cells|dry --out OUT"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(1, HERE)
import hp_herm as HP  # noqa: E402

TABLE3 = os.path.join(HERE, "hp_table3.py")
_orig_table_cmd = HP.table_cmd


def table_script(plan, lab):
    return TABLE3 if int(plan["cases"][lab]["dim"]) == 3 else HP.TCP_TABLE


def table_cmd(out, plan, lab, lad):
    cmd = _orig_table_cmd(out, plan, lab, lad)
    s = table_script(plan, lab)
    if s != HP.TCP_TABLE:
        i = cmd.index(HP.TCP_TABLE)
        cmd = cmd[:i] + [s] + cmd[i + 1:]
    return cmd


HP.table_cmd = table_cmd

# ---- release of the KNOWN job-34995713 failure records (28 Dec, fix of job 35019478)
# cs.run_dag gives a task up after MAX_TRIES (2) failed lines in OUT/done/<tid>.rc.  Job 34995713 left 2 failed lines
# for each 3-D hermfam task (the stale-cost3d AttributeError), so the resume job 35019478 skipped all 5 tables in 0 s
# ('failed/skipped').  Rule: a 3-D task's rc file is moved aside (never deleted) ONLY when its table is not complete,
# EVERY line of the rc file is a failure, and the task's log holds the exact known error below.  Any other failure
# stays given up.  Every move is recorded in OUT/done/released_rc.jsonl.
KNOWN = "AttributeError: module 'integrators.tools.cost3d' has no attribute 'axpy_slope'"


def release_known(out, plan=None, lad_of=None):
    import json
    import time
    plan = plan if plan is not None else HP.plan_of(out)
    L = None
    rel = []
    for lab in plan["order"]:
        if int(plan["cases"][lab]["dim"]) != 3:
            continue
        if lad_of is None:
            L = L or HP.ladders()
            lad = L["cases"][lab]["ladder"]
        else:
            lad = lad_of(lab)
        if HP.table_ok(HP.table_path(out, lab), lad)[0]:
            continue
        tid = "hermfam_%s" % lab
        rc = os.path.join(out, "done", tid + ".rc")
        lg = os.path.join(out, "log", tid + ".log")
        if not os.path.exists(rc):
            continue
        lines = [ln.split() for ln in open(rc) if ln.strip()]
        txt = open(lg, errors="replace").read() if os.path.exists(lg) else ""
        if not lines or any(int(x[0]) == 0 for x in lines) or KNOWN not in txt:
            continue
        d = os.path.join(out, "done", "superseded_rc")
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, "%s.rc.%s" % (tid, time.strftime("%Y%m%dT%H%M%S", time.gmtime())))
        os.replace(rc, dst)
        r = dict(task=tid, moved_to=dst, n_failed_lines=len(lines), known_error=KNOWN,
                 job=os.environ.get("SLURM_JOB_ID"), utc=time.strftime("%FT%TZ", time.gmtime()))
        with open(os.path.join(out, "done", "released_rc.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n")
        rel.append(tid)
    HP.say("release_known: %d rc file(s) moved aside %s" % (len(rel), rel))
    return rel


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] in ("all", "tables") and "--out" in a:
        release_known(a[a.index("--out") + 1])
    sys.exit(HP.main())
