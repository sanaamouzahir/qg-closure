"""test_kh2d_prio.py -- HM_PRIO reorders only (18 Dec): same task set, no duplicates, named tasks first in order,
the rest in the old order; unset = old order; a task outside the set is refused.  Laptop + preflight, no jax."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["HM_HERM_REUSE"] = "lab"
os.environ.pop("HM_TASKS", None)
os.environ.pop("HM_PRIO", None)
import hm_kh2d_run as R                                                  # noqa: E402

base = R.tasks_of()
want = ["HL3", "HL2", "HL1", "HL0", "HL4", "RL4", "HX3", "RX3", "HX2", "RX2", "HX1", "RX1", "HX0", "RX0", "HX4", "RX4"]
assert ["%s%d" % t for t in base] == want, base
os.environ["HM_PRIO"] = "RX:1;HX:1;RX:2;HX:2;RX:3;HX:3"
pr = R.tasks_of()
assert sorted(pr) == sorted(base) and len(set(pr)) == len(pr)
assert ["%s%d" % t for t in pr[:6]] == ["RX1", "HX1", "RX2", "HX2", "RX3", "HX3"], pr
rest = [t for t in base if t not in pr[:6]]
assert pr[6:] == rest
os.environ["HM_PRIO"] = "RL:0"
try:
    R.tasks_of()
    raise AssertionError("RL:0 (lab reuse, not a task) must be refused")
except SystemExit:
    pass
print("test_kh2d_prio: OK", ["%s%d" % t for t in pr])
