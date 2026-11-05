"""laptop / login-node tests of wvu.py (no jax): import without jax, rel(), the report on synthetic records (the checks
pass on consistent records and STOP on an inconsistent one)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wvu  # noqa: E402

assert "jax" not in sys.modules, "wvu import pulled in jax"


def _rel_test():
    import numpy as np
    b = np.ones((5, 2, 2, 2))
    a = b.copy()
    a[4] *= 1.1
    r = wvu.rel(a, b)
    assert abs(r["E"] - 0.1) < 1e-12 and r["rho"] == 0.0 and abs(r["all"] - 0.1 / 5 ** 0.5) < 1e-12, r


def _write(d, case, flin, fr, xu0, du0=0.0):
    J = os.path.join(d, "json")
    rows = [{"c": c, "local_err": {"all": 1e-9}, "local_err_scheme_norm": wvu.AUDIT_RK3_C1.get(case, 1e-9)}
            for c in range(wvu.NC + 1)]
    base = dict(complete=True, status="ok", h_rk3=1e-4, t0=1.0, u0_sha="x", rows=rows)
    wvu.wjson(os.path.join(J, "run__%s__UPWIND5.json" % case),
              dict(base, recon_info={"f_lin_vs_stored_WZ_f_rel_l2": flin}))
    wvu.wjson(os.path.join(J, "run__%s__WENO5Z.json" % case), dict(base, recon_info={"f_vs_stored_f_C_lane": fr}))
    fld = lambda x: dict({"all": x}, **{k: x for k in wvu.FIELDS})  # noqa: E731
    cu = [{"c": c, "f_this_minus_f_other_on_other_traj": fld(xu0)} for c in range(wvu.NC + 1)]
    cw = [{"c": c, "f_this_minus_f_other_on_other_traj": fld(0.09), "u_W_minus_u_U": fld(du0 if c == 0 else 1e-4),
           "fW_uW_minus_fU_uU": fld(0.1)} for c in range(wvu.NC + 1)]
    wvu.wjson(os.path.join(J, "cross__%s__UPWIND5.json" % case), dict(complete=True, status="ok", rows=cu))
    wvu.wjson(os.path.join(J, "cross__%s__WENO5Z.json" % case), dict(complete=True, status="ok", rows=cw))


def _report_test():
    with tempfile.TemporaryDirectory() as d:
        for c in wvu.CASES:
            s = wvu.STORED_FLIN[c]
            _write(d, c, s, 0.0, s)
        class A:
            out = d
        assert wvu.report(A) == 0, open(os.path.join(d, "md", "WVU.md")).read()
        _write(d, "KHr_64", wvu.STORED_FLIN["KHr_64"], 0.0, 0.05)          # mismatch not reproduced -> STOP
        assert wvu.report(A) == 1
        txt = open(os.path.join(d, "md", "WVU.md")).read()
        assert "STOP" in txt and "| KHr_64 | f mismatch" in txt
        _write(d, "KHr_64", wvu.STORED_FLIN["KHr_64"], 0.0, wvu.STORED_FLIN["KHr_64"], du0=1e-3)   # u0 differs -> STOP
        assert wvu.report(A) == 1


if __name__ == "__main__":
    _rel_test()
    _report_test()
    assert "jax" not in sys.modules
    print("test_wvu: 3/3 PASS")
