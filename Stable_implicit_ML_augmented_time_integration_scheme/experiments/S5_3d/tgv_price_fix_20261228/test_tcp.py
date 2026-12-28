"""test_tcp.py -- unit tests of the TGV pricing fix against the REAL modules (cost3d, wp_report, cmp20_price, tc_job,
plan.json); no jax.  Run from the tree root:  python -B experiments/S5_3d/tgv_price_fix_20261228/test_tcp.py"""
import hashlib
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "tgv_train_cmp_20261222"), os.path.join(S5, "cmp20"), os.path.join(S5, "nn2_inloop1", "wp16"),
           HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
if SI not in sys.path:
    sys.path.insert(0, SI)
from integrators.tools import cost3d as C3  # noqa: E402
import tcp_axpy as TA  # noqa: E402
import tcp_table as TT  # noqa: E402
import tcp_job as TJX  # noqa: E402
import wp_report as WR  # noqa: E402
import cmp20_price as CP  # noqa: E402

# job 34485223, TG2k3p5000em05r_64 state c0 failed with slope -6.88e-11; these are axpy-like flat points of that kind
NEG = {"axpy[n=12800]": 1.10e-4, "axpy[n=25600]": 1.02e-4, "axpy[n=51200]": 1.00e-4, "axpy[n=102400]": 0.99e-4, "f": 6e-4}
POS = {"axpy[n=12800]": 1.00e-4, "axpy[n=25600]": 1.01e-4, "axpy[n=51200]": 1.03e-4, "axpy[n=102400]": 1.08e-4}
FEW = {"axpy[n=12800]": 1.0e-4, "axpy[n=25600]": 1.1e-4}
N_OK = 0


def ok(name):
    global N_OK
    N_OK += 1
    print("ok", name)


def fresh():
    """a clean install on the real module (restores the original first)"""
    f = C3.axpy_slope
    while getattr(f, "_tcp_fallback", False):
        f = f._tcp_orig
    C3.axpy_slope = f
    log = []
    TA.install(C3, log)
    return log, f


def t_original_raises():
    _log, orig = fresh()
    try:
        orig(NEG)
    except C3.PricingError as ex:
        assert "non-positive slope" in str(ex)
    else:
        raise AssertionError("the real axpy_slope did not raise on a negative slope")
    ok("real cost3d.axpy_slope raises on the flat/negative points (the job 34485223 failure)")


def t_positive_unchanged():
    log, orig = fresh()
    assert C3.axpy_slope(POS) == orig(POS)
    assert log == [dict(call=0, fallback=False)]
    ok("positive slope: the wrapper returns exactly the original result")


def t_negative_fallback():
    log, _ = fresh()
    b, a, pts = C3.axpy_slope(NEG)
    assert math.isnan(b) and math.isfinite(a) and len(pts) == 4
    rb, ra, _ = TA.raw_slope(NEG)
    assert rb < 0 and log[0]["fallback"] and log[0]["raw_b_axpy_s"] == rb
    ok("negative slope: b = nan (no price substituted), raw slope recorded")


def t_other_errors_raise():
    fresh()
    try:
        C3.axpy_slope(FEW)
    except C3.PricingError as ex:
        assert "no slope" in str(ex)
    else:
        raise AssertionError("too-few-lengths error swallowed")
    try:
        TA.install(C3, [])
    except RuntimeError:
        pass
    else:
        raise AssertionError("double install allowed")
    ok("other PricingErrors still raise; no double install")


def fake_table(d, n_states):
    T = dict(complete=True, case="X", per_state=[], summary=dict(keys={"f": dict(feq=dict(mean=1.0))}, nn={}))
    for i in range(n_states):
        T["per_state"].append(dict(state="c%d" % i, nn=dict(b_axpy_s=float("nan"), arith_s=float("nan"),
                                                             feq_arith=float("nan"), feq_measured=0.4)))
    T["summary"]["nn"] = dict(feq_measured=dict(mean=0.4), feq_arith=dict(mean=None), measured_s=dict(mean=2e-4),
                              arith_s=dict(mean=None))
    T["nn_net"] = dict(key="nn[x]")
    p = os.path.join(d, "X__cmp20.json")
    with open(p, "w") as fh:
        json.dump(T, fh, indent=1, default=str)               # wp_table.wjson's dump: NaN written as NaN
    return p


def t_annotate():
    with tempfile.TemporaryDirectory() as d:
        p = fake_table(d, 3)
        log = [dict(call=0, fallback=False), dict(call=1, fallback=True, error="e", raw_b_axpy_s=-3e-11,
                                                  raw_a_axpy_s=1e-4, axpy_points=[(1, 1.0)]),
               dict(call=2, fallback=False)]
        rec = TA.annotate(p, log)
        T = json.load(open(p))
        assert T["complete"] and T["axpy_slope_fallback"]["n_fallback"] == 1 and rec["states"][0]["state"] == "c1"
        assert T["per_state"][1]["nn"]["feq_arith"] is None and "axpy_slope_fallback" in T["per_state"][1]["nn"]
        assert T["summary"]["nn"]["feq_arith"]["mean"] is None and T["convention_change"]
        pr, nnp = WR.price_keys({"main": T})                    # the REAL downstream reader
        assert pr["f"] == 1.0 and nnp["arith"] is None and nnp["measured"] == 0.4
        p2 = fake_table(d + "", 2)
        h = hashlib.sha256(open(p2, "rb").read()).hexdigest()
        assert TA.annotate(p2, [dict(call=0, fallback=False), dict(call=1, fallback=False)]) is None
        assert hashlib.sha256(open(p2, "rb").read()).hexdigest() == h
        try:
            TA.annotate(p2, [dict(call=0, fallback=True, error="e", raw_b_axpy_s=-1.0, raw_a_axpy_s=0.0,
                                  axpy_points=[])])
        except RuntimeError:
            pass
        else:
            raise AssertionError("state/call count mismatch accepted")
    ok("annotate: nulls + declared record, wp_report.price_keys reads it; no fallback -> file untouched")


def t_price_guard():
    calls = []
    orig = CP.price_new
    try:
        CP.price_new = lambda *a: calls.append(a) or dict(C_v2=1.0)
        TJX.guard_price_new(CP)
        c = CP.price_new({}, "ark3", "warm", 51, "/nonexistent", dict(main={}, cmp={}), "cs16")
        assert c["C_v2"] is None and c["missing"] and not calls
        c = CP.price_new({}, "ark3", "warm", 51, "/x", dict(main=dict(complete=True, summary={}), cmp={}), "cs16")
        assert c == dict(C_v2=1.0) and len(calls) == 1
        assert TJX.guard_price_new(CP) is CP.price_new           # idempotent
    finally:
        CP.price_new = orig
    ok("price guard: no table -> cost None + missing (no KeyError); a table -> the original price_new")


def t_cases_and_shas():
    plan = json.load(open(os.path.join(S5, "tgv_train_cmp_20261222", "plan.json")))
    L = TJX.sha12_list()
    done = sorted(set(os.path.basename(r).split("__")[0] for _h, r in L))
    assert len(L) == 24 and len(done) == 12
    assert not set(done) & set(TJX.FIX_CASES) and sorted(done + list(TJX.FIX_CASES)) == sorted(plan["order"])
    ok("TABLES12 = 12 finished cases x 2 files; + the 3 fix cases = the 15 plan cases")


def t_table_json():
    argv = ["--plan", "P", "--case", "C", "--", "table", "--case", "TG2k0p317_64", "--out", "/o", "--work", "/w",
            "--dts", "ark3:67", "--tag", "cmp20"]
    assert TT.table_json(argv) == os.path.join("/o", "tables", "TG2k0p317_64__cmp20.json")
    ok("tcp_table writes where wp_table writes (OUT/tables/<case>__cmp20.json)")


if __name__ == "__main__":
    for t in (t_original_raises, t_positive_unchanged, t_negative_fallback, t_other_errors_raise, t_annotate,
              t_price_guard, t_cases_and_shas, t_table_json):
        t()
    print("test_tcp: %d tests OK" % N_OK)
