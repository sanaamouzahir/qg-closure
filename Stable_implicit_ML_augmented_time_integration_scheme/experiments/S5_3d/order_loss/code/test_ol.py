"""test_ol.py -- laptop tests of the order-loss job (numpy, no jax, no JAX-Fluids; one process):
    python -B -I experiments/S5_3d/order_loss/code/test_ol.py
1. ls_slope / pair_slopes on exact power laws;
2. the H1 toy through the 3-D scheme (order arm, linear problem, N 8 / 16): order >= 4.5 (the job's H1 rule);
3. the report's pre-registered H3 / H4 rules on synthetic json: kinks-cause, not-reproduced, smooth-still-low,
   harness-invalid, H4 stall."""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ol  # noqa: E402
import ol_report as R  # noqa: E402


def test_slopes():
    xs = [1, 2, 4, 8]
    ys = [3.0 * x ** 4.0 for x in xs]
    assert abs(ol.ls_slope(xs, ys) - 4.0) < 1e-12
    assert all(abs(p - 4.0) < 1e-12 for p in ol.pair_slopes(xs, ys))
    assert ol.ls_slope([1, 2], [None, 1.0]) is None


def test_h1_toy_order():
    import numpy as np
    from integrators.scheme import rhem3 as R3, march3 as M3
    arms, _src = ol.toy_arms()
    es = []
    for N in (8, 16):
        pr = ol.ToyProb("lin", np)
        sch = R3.RHEM3(pr, **dict(arms["order"], start_exact="on"))
        sch.exact_start_fn = lambda t0, h, _p=pr: (_p.exact(t0 + h), _p.exact(t0 + 2 * h))
        res = M3.march(sch, pr.u0, 0.0, ol.TOY_T / N, ol.TOY_T, start="ramp1d")
        uT = pr.exact(ol.TOY_T)
        es.append(pr.norm(res["u"] - uT) / pr.norm(uT))
    p = ol.ls_slope([1.0 / 8, 1.0 / 16], es)
    print("H1 toy (lin, order arm): errors %s, order %.2f" % (es, p))
    assert p >= R.H1_FORMULA, (es, p)


def _p1(x):
    return None if x is None else x + 1


def _h3(out, case, flux, rk3, formula, member):
    s = {"rk3": {"rel_l2": rk3, "scheme": rk3}, "march_formula": dict({"rel_l2": formula, "scheme": formula},
                                                                     **{"rel_" + k: formula for k in R.FIELDS}),
         "march_member": {"rel_l2": member, "scheme": member}, "local_formula": {"rel_l2": _p1(formula), "scheme": _p1(formula)},
         "local_member": {"scheme": _p1(member)}}
    d = dict(complete=True, summary=s, ref={"self_err_rel_at_T": 1e-15}, marches=[], rk3=[], local=[])
    os.makedirs(os.path.join(out, "json"), exist_ok=True)
    json.dump(d, open(os.path.join(out, "json", "h3_%s_%s.json" % (case, flux)), "w"))


def _verdict(stock, smooth, member=4.0, rk3=3.0):
    out = tempfile.mkdtemp()
    try:
        for c in R.CASES:
            _h3(out, c, "stock", rk3, stock, 3.9)
            _h3(out, c, "smooth", rk3, smooth, member)
        L = []
        return R.h3_section(out, L)
    finally:
        shutil.rmtree(out)


def test_h3_rules():
    assert _verdict(2.0, 5.0).startswith("KINKS CAUSE IT")
    assert _verdict(2.0, 2.1).startswith("KINKS DO NOT CAUSE IT")
    assert _verdict(5.0, 5.0).startswith("NOT REPRODUCED")
    assert _verdict(2.0, 5.0, rk3=2.0).startswith("HARNESS INVALID")
    assert _verdict(2.0, 3.8).startswith("INCONCLUSIVE")
    assert _verdict(2.0, 5.0, member=3.0).startswith("INCONCLUSIVE")
    assert _verdict(None, 5.0).startswith("NO VERDICT")
    assert _verdict(2.0, 5.0, member=None).startswith("NO VERDICT")


def test_h4_rules():
    out = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(out, "json"))
        for c in R.CASES:
            fd = [{"v": "f(u)", "fwd_slope_1e-2_1e-5": 1.0, "fwd_min": 3e-4, "cen_slope_1e-2_1e-4": 2.0, "cen_min": 1e-9}]
            r = {"fd": fd, "tfd": {"rel": [1e-3]}, "tfd_slope": 2.0, "smooth_slopes": [3.0]}
            json.dump({"h2_bitwise": {}, "limiter_census": {}, "flux": {"stock": r, "smooth": r}},
                      open(os.path.join(out, "json", "h24_%s.json" % c), "w"))
        v2, v4 = R.h24_section(out, [])
        assert v4.startswith("J v NOT THE DERIVATIVE"), v4
    finally:
        shutil.rmtree(out)


if __name__ == "__main__":
    test_slopes()
    test_h1_toy_order()
    test_h3_rules()
    test_h4_rules()
    print("test_ol: 4 / 4 PASS")
