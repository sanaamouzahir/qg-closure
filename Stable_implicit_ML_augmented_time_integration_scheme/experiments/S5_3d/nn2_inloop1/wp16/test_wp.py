"""test_wp.py -- pure-python checks of the work-precision job's bookkeeping (no jax):  python -B test_wp.py"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wp_plan as WP  # noqa: E402
import wp_report as WR  # noqa: E402
import wp_solvek as SK  # noqa: E402


def t_thin():
    ns = [20, 25, 80, 100, 101, 102, 115, 116, 140, 200, 201]
    k = WP.thin(ns, (20, 25, 80, 100))
    assert k == [20, 25, 80, 100, 115, 140, 200, 201], k
    assert WP.ext_ladder(347, 750)[-1] == 750 and all(b > a for a, b in zip(WP.ext_ladder(347, 750), WP.ext_ladder(347, 750)[1:]))


def t_interp():
    lad = [dict(N=n, completed=True, eps=1e-6 * (100.0 / n) ** 3, C=10.0 * n) for n in (100, 200, 400)]
    c, why, used = WR.interp(lad, 1e-6 * (100.0 / 150) ** 3, "eps", "C")
    assert abs(c - 1500.0) / 1500.0 < 1e-9, (c, why)            # exact on a power law
    assert WR.interp(lad, 1e-5, "eps", "C")[0] is None            # above the coarsest: not reached
    assert WR.interp(lad, 1e-12, "eps", "C")[0] is None           # below the finest: never extrapolated


def t_price():
    fits = {("ark3_r", 100): {"cold": dict(a=1.0, b=0.5, c2=0.01, w=None), "joint": dict(a=1.0, b=0.5, c2=0.01, w=0.3),
                              "setup": 2.0, "table": "main"}}
    ag = {"ark3": dict(one_fit=True, base_N=100)}
    pr = {"f": 1.0, "L_apply": 0.2}
    led = {"f": 40, "L_apply": 80, "solve_r": 30, "gmres_it_r": 30 * 7 + 5, "warm_resid_r": 5, "solve_setup_r": 3,
           "vcycle_r": 210}
    sol = [dict(g="r", k=7, nA_r0=(1 if i < 5 else 0), phase="run") for i in range(30)]
    c = WR.price_run("ark3", "warm", 100, led, None, sol, fits, ag, pr, {"measured": 0, "arith": 0})
    want_other = 40 + 80 * 0.2
    want_sol = 30 * (1.0 + 0.5 * 7 + 0.01 * 49) + 5 * 0.3 + 3 * 2.0
    assert abs(c["C_v2"] - (want_other + want_sol)) < 1e-9, c
    assert abs(c["C_v2_kbar"] - c["C_v2"]) < 1e-9, c              # constant k: exact == kbar
    sol2 = [dict(g="r", k=(4 if i % 2 else 10), nA_r0=(1 if i < 5 else 0), phase="run") for i in range(30)]
    c2 = WR.price_run("ark3", "warm", 100, led, None, sol2, fits, ag, pr, {"measured": 0, "arith": 0})
    assert c2["C_v2"] > c2["C_v2_kbar"]                          # spread of k: kbar is a lower bound (c2 > 0)


def t_check():
    rs = [dict(g="r", k=5, nA_r0=1, phase="start"), dict(g="r", k=6, nA_r0=0, phase="run"),
          dict(g="c", k=3, nA_r0=0, phase="run")]
    ok = SK.check(rs, {"solve_r": 2, "gmres_it_r": 12, "solve_c": 1, "gmres_it_c": 3}, {"solve_r": 1, "gmres_it_r": 6})
    assert ok["ok"], ok
    bad = SK.check(rs, {"solve_r": 3, "gmres_it_r": 12, "solve_c": 1, "gmres_it_c": 3}, None)
    assert not bad["ok"]


def t_agree():
    fits = {("ark4_r", n): {"cold": dict(a=1.0, b=2.0 * (1 + d), c2=0.1, w=None), "joint": dict(a=1.0, b=2.0, c2=0.1, w=0.5)}
            for n, d in ((100, 0.0), (200, 0.01), (300, 0.2))}
    ok, devs = WR.agree_of(fits, "ark4_r", "cold", [100, 200, 300], 200)
    assert not ok and math.isclose(devs["b@N200"], 0.0)
    ok2, _ = WR.agree_of(fits, "ark4_r", "joint", [100, 200, 300], 200)
    assert ok2


if __name__ == "__main__":
    for f in (t_thin, t_interp, t_price, t_check, t_agree):
        f()
        print("ok", f.__name__)
    print("ALL OK")
