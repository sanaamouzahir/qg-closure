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


if __name__ == "__main__":
    sys.exit(HP.main())
