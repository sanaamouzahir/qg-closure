"""test_lowq.py -- laptop toys for the low-q g10 driver (numpy only, no jax, no simulation; ONE process).
    S5_EXPERIMENTS=<main tree>/experiments python -B experiments/S5_3d/lowq_g10/code/test_lowq.py [old row json]
(1) plan = the spec's Delta t; (2) identity judge: self PASS, 1-ulp error / count / option / non-zero new key FAIL, zero new
key + halves-without-fallback allowed; (3) ref on a toy folder (T present -> record; T missing -> refused);
(4) RK3 matches never land under match*/ (bn_report.match_rows); (5) the report on a toy OUT runs (checks flagged, no
crash); (6) patch() swaps exactly the three hfa functions and widens the windows; (7) no jax imported."""
import copy
import json
import os
import sys
import tempfile
import shutil
import argparse

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import lowq as Q  # noqa: E402
import lowq_report as QR  # noqa: E402

OLD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.environ.get("S5_EXPERIMENTS", ""), "S5_3d", "fullT_group_meeting_plots_3d", "run_fullT3d", "json", "cells",
    "plain_picard", "H1_64_M400.json")
ok_all = True


def check(name, cond):
    global ok_all
    print("%-70s %s" % (name, "ok" if cond else "FAIL"))
    ok_all = ok_all and bool(cond)


check("(1) plan gives the spec dt", Q.check_plan() == [])
old = json.load(open(OLD))
new = copy.deepcopy(old)
new["err_T_scheme_norm"] = new["err_T"]
new["counters"]["n_est_bound"] = 0
new["scheme_options"]["fallback_schedule"] = "halves"
new["scheme_options"]["substep_net"] = "off"
v, r = Q.judge(old, new)
check("(2a) self (+ zero new counter, halves w/o fallback) PASS", v == "PASS" and r["allowed_option_differences"])
for what, f in (("1-ulp error", lambda n: n.__setitem__("err_T_rel_l2", __import__("math").nextafter(n["err_T_rel_l2"], 1))),
                ("count", lambda n: n["ledger"].__setitem__("f", n["ledger"]["f"] + 1)),
                ("non-zero new counter", lambda n: n["counters"].__setitem__("n_est_bound", 2)),
                ("option", lambda n: n["scheme_options"].__setitem__("theta", 0.2)),
                ("new option off default", lambda n: n["scheme_options"].__setitem__("jf", "fd")),
                ("halves with a fallback", lambda n: n.__setitem__("nsubfb", 1))):
    n2 = copy.deepcopy(new)
    f(n2)
    check("(2b) %s -> FAIL" % what, Q.judge(old, n2)[0] == "FAIL")
tmp = tempfile.mkdtemp()
try:
    import numpy as np
    rb = os.path.join(tmp, "ref")
    os.makedirs(os.path.join(rb, "Q1a_64"))
    for c in (0, 100, 1010):
        np.save(os.path.join(rb, "Q1a_64", "h4_%06d.npy" % c), np.full((5, 2, 2, 2), 1.0 + c))
    np.save(os.path.join(rb, "Q1a_64", "h8_%06d.npy" % 1010), np.full((5, 2, 2, 2), 1012.0))
    out = os.path.join(tmp, "out")
    a = argparse.Namespace(out=out, case="Q1a_64", ref_base=rb)
    check("(3a) ref record written", Q.ref(a) == 0)
    rr = json.load(open(Q.H.ref_json(out, "Q1a_64")))
    check("(3b) grid / c_base / own error", rr["grid"] == [100, 1010] and rr["c_base"] == 1010 and
          abs(rr["own_error_at_T"]["rel_l2"] - 1.0 / 1012.0) < 1e-12)
    os.remove(os.path.join(rb, "Q1a_64", "h4_%06d.npy" % 1010))
    try:
        Q.ref(argparse.Namespace(out=os.path.join(tmp, "out2"), case="Q1a_64", ref_base=rb))
        check("(3c) T missing -> refused", False)
    except Q.Refused:
        check("(3c) T missing -> refused", True)
    mp = Q.rk3_match_path(out, "g10_plain__T1010", "Q1a_64", 10, "scheme")
    Q.H.wjson(mp, dict(arm_id="g10_plain__T1010", case="Q1a_64", N_arm=10, verdict="exact", N_star=3))
    check("(4) RK3 match not read as ARK3", QR.BR.match_rows(out) == {} and "match" not in
          os.path.relpath(mp, Q.jroot(out)).split(os.sep)[0].replace("rk3match", ""))
    rc = QR.report(argparse.Namespace(out=out, price_root=tmp, final=True))
    md = open(os.path.join(out, "md", "LOWQ_G10.md"), encoding="utf-8").read()
    check("(5) report runs, flags missing rows / identity", rc == 1 and "MISSING row" in md and "no identity record" in md)
    w0 = Q.H.WINDOWS_ALLOWED
    Q.patch()
    check("(6) patch", Q.H.wire_case is Q.wire_case_x and Q.H.watched is Q.watched_x and Q.H.one_run is Q.one_run_x
          and set((6200, 3393, 1010)) <= set(Q.H.WINDOWS_ALLOWED) and set(w0) <= set(Q.H.WINDOWS_ALLOWED))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
check("(7) no jax imported", "jax" not in sys.modules)
print("ALL OK" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
