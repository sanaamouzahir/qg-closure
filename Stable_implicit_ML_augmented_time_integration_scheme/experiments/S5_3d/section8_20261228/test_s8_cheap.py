"""test_s8_cheap.py -- pure-python checks of SPEC HERM_partI_cheaper_20261229 (no jax):
  T2 in exact rational arithmetic (s8_cheap_coef.t2_all: 2.1 weights, 2.2 eta, 2.3 predictor, HERM(3,1) construction) and
  the X-dependent order conditions of every member (record checks that must also hold);
  the switch S8_CHEAP is OFF by default and the new arms / K4 are refused when it is off;
  the ladder task list is in the spec 6 priority order.
    python -B test_s8_cheap.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.pop("S8_CHEAP", None)
import s8_cheap_coef as CF  # noqa: E402


def test_t2():
    r = CF.t2_all()
    assert r["ok"], r
    for n, m in r["members"].items():
        assert m["checks"]["f_order_conditions_X"]["ok"], (n, m["checks"]["f_order_conditions_X"])
        assert m["checks"]["f_pade_order"]["ok"], n
    assert r["herm31_construction"]["ok"]
    assert r["predictor"]["ok"]


def test_levels():
    assert CF.levels_needed(CF.herm33()) == 3
    assert CF.levels_needed(CF.herm44()) == 4
    assert CF.levels_needed(CF.herm71()) == 7
    assert CF.levels_needed(CF.herm31()) == 3


def test_switch_off():
    import s8_cheap as SC
    assert SC.ENABLE is False and SC.PRICE_FPAIR is False
    SC.require_on("H0", "K2")
    for arm, case in (("H1", "K2"), ("C6", "K1"), ("H0", "K4")):
        try:
            SC.require_on(arm, case)
        except SystemExit:
            continue
        raise AssertionError("switch off must refuse %s / %s" % (arm, case))


def test_tasks_order():
    import s8_cheap as SC
    t = [x.split()[0] for x in SC.tasks()]
    assert t[:8] == ["K2_H0", "K2_H1", "K2_H2", "K2_H3", "K2_H4", "K2_C2", "K2_C3", "K2_C4"], t[:8]
    assert t[-1] == "K2_H5"
    assert t.index("K1_C4") < t.index("K2_C6") < t.index("K4_H2") < t.index("K3_H2")


if __name__ == "__main__":
    for f in (test_t2, test_levels, test_switch_off, test_tasks_order):
        f()
        print("ok", f.__name__)


class _Slow:
    """an array leaf whose computation finishes only when waited on (stands in for an asynchronous device array)"""
    def __init__(self, s):
        self.s, self.done = s, False

    def block_until_ready(self):
        import time
        time.sleep(self.s)
        self.done = True
        return self


def test_timeit_waits_on_tuple_and_refuses_host_values():
    """INCIDENT 29 Dec (lev_blk): the price timer must wait on EVERY array leaf of a tuple result, and must refuse a
    result with no leaf to wait on (it would be timed at dispatch)"""
    import s8_cheap as SC
    a, b = _Slow(0.05), _Slow(0.03)
    t = SC._timeit(lambda: (a, (b, 1.0)), 1)
    assert a.done and b.done, "timer did not wait on every leaf of a tuple result"
    assert t >= 0.08 * 0.95, t
    import pytest
    assert SC._timeit(lambda: 1.0, 1) >= 0.0                 # host numbers are synchronous: accepted
    assert SC._timeit(lambda: (True, [2.0]), 1) >= 0.0
    with pytest.raises(TypeError):                           # nothing to wait on
        SC._timeit(lambda: None, 1)
    with pytest.raises(TypeError):                           # an opaque object (e.g. an operator holding arrays)
        SC._timeit(lambda: (a, object()), 1)
