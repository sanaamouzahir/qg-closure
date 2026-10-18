"""The add-on registry: every switch OFF by default, bit-identical to the production step when off, laptop CPU.

    python -B -I integrators/tests/test_addons.py

  test_all_off_is_reference     addons.build(prob) (no switch) vs x4_rhem2_v2.RHEM2(prob): bit-equal march, same records
  test_kwarg_switches           each registered ablation switch through addons.build vs the reference constructor flag
  test_run_addon_off_and_on     a run-folder add-on file (addon_*.py, class kind) loaded by load_run_addons: OFF ->
                                bit-equal to the reference; ON -> a different trajectory (the switch is live)
  test_unknown_refused          an unregistered switch name raises
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _refs  # noqa: E402

R2, R3, A2, A3, B1, BV = _refs.refs()
P, PM, PA = _refs.package()


def bitequal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _mk():
    return B1.Cond1D(M=16, kind="heater")


def _ref(kw, N=8, start="half2"):
    p = _mk()
    S, recs, info = R2.march(R2.RHEM2(p, **kw), p.u0(), 0.0, 0.3, N, start=start)
    return S["u"], recs


def _pkg(sw, N=8, start="half2", **extra):
    p = _mk()
    S, recs, info = P.march(PA.build(p, sw, **extra), p.u0(), 0.0, 0.3, N, start=start)
    return S["u"], recs


def _same_counters(ra, rb):
    a = [r for r in ra if "fail" not in r]
    b = [r for r in rb if r.get("status") not in P.FAILED_STATUSES and "fail" not in r]
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for k in ("n_f", "n_J", "n_H", "n_L", "n_S", "n_krylov", "n_corr", "n_corr_func", "n_corr_newton", "n_switch",
                  "e_est", "krylov_per_corr", "vcycles"):
            assert x.get(k) == y.get(k), (k, x.get(k), y.get(k))


def test_all_off_is_reference(report=None):
    ur, rr = _ref({})
    for sw in (None, {}, {k: PA.REGISTRY[k]["off"] for k in PA.REGISTRY}):
        up, rp = _pkg(sw)
        assert bitequal(ur, up), sw
        _same_counters(rr, rp)
    if report is not None:
        report.append({"all_off": "bit-equal to x4_rhem2_v2 (3 spellings of off)"})


def test_kwarg_switches(report=None):
    vals = {"nohess": True, "nopred": True, "embnd": True, "gstop": True, "newtonk": True, "polewise": True}
    for name, v in vals.items():
        ur, rr = _ref({PA.REGISTRY[name]["kwarg"]: v})
        up, rp = _pkg({name: v})
        assert bitequal(ur, up), name
        _same_counters(rr, rp)
    # tcyc needs the multigrid shifted solves
    p, _, _ = BV.make_prob("heater", mg=True)
    S, rr, _ = R2.march(R2.RHEM2(p, tcyc=4), p.u0(), 0.0, 0.3, 8, start="half2")
    q, _, _ = BV.make_prob("heater", mg=True)
    S2, rp, _ = P.march(PA.build(q, {"tcyc": 4}), q.u0(), 0.0, 0.3, 8, start="half2")
    assert bitequal(S["u"], S2["u"])
    _same_counters(rr, rp)
    assert sorted(PA.REGISTRY) == sorted(list(vals) + ["tcyc"])
    if report is not None:
        report.append({"switches": sorted(PA.REGISTRY), "each": "bit-equal to the reference flag"})


ADDON_SRC = '''
from integrators.scheme import addons as A


def _cls(base):
    class RHEM2_demo_theta(base):
        """demo add-on: stop tolerance theta 0.05 instead of 0.1 (ONE change)."""
        def __init__(self, prob, **kw):
            base.__init__(self, prob, **kw)
            self.theta = 0.05
    return RHEM2_demo_theta


A.register("demo_theta", cls=_cls, doc="theta 0.05 (test add-on)", source="tests/test_addons.py", status="candidate")
'''


def test_run_addon_off_and_on(report=None):
    d = tempfile.mkdtemp(prefix="integrators_addon_test_")
    p = os.path.join(d, "addon_demo.py")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(ADDON_SRC)
    try:
        if "demo_theta" not in PA.REGISTRY:
            names = PA.load_run_addons(d)
            assert names == ["demo_theta"], names
        ur, rr = _ref({})
        up, rp = _pkg({"demo_theta": False})
        assert bitequal(ur, up)
        _same_counters(rr, rp)
        uo, ro = _pkg({"demo_theta": True})
        assert not bitequal(ur, uo), "the ON switch changed nothing"
        assert PA.active({"demo_theta": True})["demo_theta"]["status"] == "candidate"
        assert PA.active({"demo_theta": False}) == {}
    finally:
        PA.REGISTRY.pop("demo_theta", None)
        os.remove(p)
        os.rmdir(d)
    if report is not None:
        report.append({"run_addon": "OFF bit-equal, ON differs"})


def test_unknown_refused(report=None):
    try:
        PA.build(_mk(), {"no_such_addon": True})
    except AssertionError:
        if report is not None:
            report.append({"unknown": "refused"})
        return
    raise AssertionError("an unknown add-on name was accepted")


if __name__ == "__main__":
    import json
    rep = {}
    for n, fn in sorted(globals().items()):
        if n.startswith("test_") and callable(fn):
            r = []
            fn(r)
            rep[n] = r
            print("PASS", n)
    print(json.dumps(rep, indent=1))
