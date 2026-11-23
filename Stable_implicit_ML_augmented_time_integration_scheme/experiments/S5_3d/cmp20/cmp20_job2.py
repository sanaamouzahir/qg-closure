"""cmp20_job2.py -- campaign continuation after job 29752695 (runs20 ok: 122/122 tasks; tables20 refused by cs9's packing
check: a task alone needs cap <= 0.9, cmp20_job.tables20 sets CS_MF_TABLE 0.95 -> 'overpacked pool refused').
cmp20_job.py is NOT changed (the run folder's code sha list stays valid): this wrapper sets the table cap to TABLE_MF
(0.90, the largest cs9 accepts for a task alone) at the moment the pool starts, then runs cmp20_job's own tables20 and
price20.  runs20 is not re-run (its done marker and the 122 task markers are kept and checked).
    python -B cmp20_job2.py campaign2 --out OUT"""
import argparse
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import cmp20_job as JB  # noqa: E402
J = JB.J
TABLE_MF = "0.90"


def install_table_cap():
    """cs.run_dag (as replaced by cs9) wrapped: CS_MF_TABLE = TABLE_MF whenever a pool starts"""
    import cs
    import cs9  # noqa: F401  (cs.run_dag = cs9.run_dag)
    if getattr(cs.run_dag, "_cmp20_cap", False):
        return cs
    inner = cs.run_dag

    def run_dag(out, tasks, nproc, label):
        os.environ["CS_MF_TABLE"] = TABLE_MF
        return inner(out, tasks, nproc, label)
    run_dag._cmp20_cap = True
    cs.run_dag = run_dag
    return cs


def campaign2(a):
    J.need(a.out, "stage20", "dry20", "smoke20", "runs20")
    install_table_cap()
    rc_t = JB.tables20(a)
    if rc_t:
        J.say("tables20 rc %s: STOP (no pricing)" % rc_t)
        return rc_t
    return JB.price20(a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("campaign2",))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return campaign2(a)


if __name__ == "__main__":
    sys.exit(main())
