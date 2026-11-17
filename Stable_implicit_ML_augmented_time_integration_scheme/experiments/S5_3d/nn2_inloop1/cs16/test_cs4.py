"""test_cs4.py -- pure-python checks (no jax): the absolute guard threshold, the other-job wait rule, cs4's task ids.
    python -B test_cs4.py"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cs_spinguard2 as G  # noqa: E402
import cs4  # noqa: E402


def test_threshold():
    assert G.ABS_THR == 5e-2
    assert G.abs_guard([1e-5, 1e-6, 4e-4, 1.9e-2, 1.2e-3]) == (True, [])          # the worst clean state seen
    assert G.abs_guard([1.6e-4, 0, 0, 6.6e-3, 0]) == (True, [])                   # the roll-up that tripped the old rule
    assert G.abs_guard([0, 0, 0, 0.051, 0]) == (False, [3])
    assert G.abs_guard([0.2, 0, 0, 0.06, 0]) == (False, [0, 3])


def test_wait_rule():
    d = tempfile.mkdtemp()
    rc, sj = os.path.join(d, "x.rc"), os.path.join(d, "setup.json")
    assert G.finished_elsewhere(rc, sj)                                           # never ran there
    open(rc, "w").write("2 2026-11-17 11:04:16 411\n")
    assert not G.finished_elsewhere(rc, sj)                                       # one failed try: may still run
    open(rc, "a").write("2 2026-11-17 11:10:33 376\n")
    assert G.finished_elsewhere(rc, sj)                                           # given up
    open(rc, "w").write("2 a b\n")
    json.dump({"complete": True}, open(sj, "w"))
    assert G.finished_elsewhere(rc, sj)                                           # built


def test_tasks():
    T = cs4.tasks("/tmp/x", list(cs4.KH_REBUILD))
    assert all(t.id.startswith("kh2_") for t in T) and all(d.startswith("kh2_") for t in T for d in t.deps)
    s = [t for t in T if t.id == "kh2_setup:KHk0p075_64"][0]
    assert s.cmd[2].endswith("cs_spinguard2.py") and s.cmd[-1].endswith(os.path.join("done", "setup:KHk0p075_64.rc"))
    assert len(T) == 3 * (4 + 13)


if __name__ == "__main__":
    for f in (test_threshold, test_wait_rule, test_tasks):
        f()
        print("ok", f.__name__)
    print("3 tests passed")
