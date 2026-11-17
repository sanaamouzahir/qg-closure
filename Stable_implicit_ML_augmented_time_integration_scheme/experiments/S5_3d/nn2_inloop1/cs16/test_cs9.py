"""test_cs9.py -- cs9's packing check, OOM-aware tries, cs_report5c's pricing-only rule (no jax)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("WP_NET_ZM", "x")
os.environ.setdefault("WP_NET_ZM_SHA256", "y")
import cs  # noqa: E402
import cs9  # noqa: E402


def test_packing():
    assert not cs9.packing_ok(12, 0.07, 46068)[0]          # job 29456263's packing: refused
    assert cs9.packing_ok(9, 0.085, 46068)[0]
    assert cs9.packing_ok(1, 0.9, 46068)[0] and not cs9.packing_ok(1, 0.95, 46068)[0]


def test_oom_tries():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "done"))
    os.makedirs(os.path.join(d, "log"))
    t = cs.Task("HERMES_X_N0130", ["x"])
    open(os.path.join(d, "done", t.id + ".rc"), "w").write("1 a 25\n1 b 25\n")
    open(os.path.join(d, "log", t.id + ".log"), "w").write(
        "== HERMES_X_N0130 start 1\nRESOURCE_EXHAUSTED: Out of memory\n== HERMES_X_N0130 start 2\nCUDA_ERROR_OUT_OF_MEMORY\n")
    assert not cs9.given_up(d, t)                          # two OOM attempts: still allowed
    open(os.path.join(d, "done", t.id + ".rc"), "a").write("1 c 25\n")
    open(os.path.join(d, "log", t.id + ".log"), "a").write("== HERMES_X_N0130 start 3\nTraceback ValueError\n")
    assert not cs9.given_up(d, t)                          # 2 OOM + 1 hard
    open(os.path.join(d, "done", t.id + ".rc"), "a").write("1 d 25\n")
    open(os.path.join(d, "log", t.id + ".log"), "a").write("== HERMES_X_N0130 start 4\nTraceback ValueError\n")
    assert cs9.given_up(d, t)                              # 2 hard tries: given up


def test_pricing_only():
    import cs_report5c as R
    assert R.pricing_only({"rc": 6, "kind": "completed", "cost_problems": [
        "cost_status 'refused: axpy_slope: non-positive slope -1.2e-09'", "cost_head None not finite"]})
    assert not R.pricing_only({"rc": 1, "kind": "completed", "cost_problems": []})
    assert not R.pricing_only({"rc": 6, "kind": "broke", "cost_problems": ["cost_head None not finite"]})


if __name__ == "__main__":
    for f in (test_packing, test_oom_tries, test_pricing_only):
        f()
        print("ok", f.__name__)
    print("3 tests passed")
