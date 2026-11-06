"""test_lq.py -- laptop tests (numpy only, no jax): the candidate set-ups and the report / verdict logic of lq.py.
    python -m pytest -q test_lq.py      (or python test_lq.py)"""
import copy
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lq_cases as LC  # noqa: E402
import lq  # noqa: E402


def test_imports_without_jax():
    assert "jax" not in sys.modules


def test_setups_serialise_and_periodic():
    import numpy as np
    for nm in LC.CASES:
        cd = LC.case_dict(nm, 64)
        json.dumps(cd)
        json.dumps(LC.NUM)
        assert cd["domain"]["x"]["cells"] == 64
        assert LC.NUM["active_forcings"]["is_custom_forcing"] is False
        assert LC.NUM["conservatives"]["positivity"]["is_interpolation_limiter"] is True
        ic = cd["initial_condition"]
        xs = np.linspace(0.0, 1.0, 7)
        x, y, z = np.meshgrid(xs, xs + 0.13, xs + 0.29, indexing="ij")
        for k, v in ic.items():
            if isinstance(v, str):
                f = eval(v, {"jnp": np})
                a, b = f(x, y, z), f(x + 1.0, y + 1.0, z + 1.0)
                assert np.max(np.abs(a - b)) < 1e-12, (nm, k)
                # derivative periodic too: one-sided differences at 0 and 1 agree
                e = 1e-6
                d0 = (f(x + e, y, z) - f(x, y, z)) / e
                d1 = (f(x + 1.0 + e, y, z) - f(x + 1.0, y, z)) / e
                assert np.max(np.abs(d0 - d1)) < 1e-6, (nm, k)


def test_ic_ranges():
    for nm in LC.CASES:
        e = LC.estimates(nm, 64)
        assert e["p_min"] > 0.5 and e["rho_min"] > 0.5, (nm, e)       # O(1) pressure and density everywhere
        assert 0.7 < e["T_min"] <= 1.0 + 1e-6 and e["T_max"] < 1.6, (nm, e)
        assert e["mach_max"] < 0.12, (nm, e)
        assert e["stiff_ratio_est"] > 100, (nm, e)                        # conduction-limited h_RK3
        m0 = round(lq.NU0 * e["stiff_ratio_est"])
        assert m0 >= 8, (nm, m0)


def test_conserved_roundtrip():
    import numpy as np
    pr = LC.eval_ic("LQ3", 16)
    u = LC.conserved(pr)
    rho = u[0]
    vel = u[1:4] / rho
    p = (LC.GAMMA - 1.0) * (u[4] - 0.5 * rho * np.sum(vel * vel, axis=0))
    assert np.max(np.abs(p - pr["p"])) < 1e-14


def _row(case, flux, q=0.05, pf=5.0, pm=4.0, pr=3.0, lim=0, u0=1e-15):
    ms = [10, 20, 40]
    marches = []
    for kind, p in (("formula", pf), ("member", pm)):
        for m in ms:
            e = 1e-6 * (m / 10.0) ** p
            marches.append(dict(kind=kind, dt_over_h=m, status="ok", n_subfb=0, err={k: e for k in lq.ERR_KEYS},
                                q=lq.qstats([q] * 20)))
    rk3 = [dict(dt_over_h=fr, err={k: 1e-9 * (fr / 0.25) ** pr for k in lq.ERR_KEYS}) for fr in lq.RK3_FR]
    local = [dict(kind=k, dt_over_h=m, err={kk: 1e-8 * (m / 10.0) ** 6 for kk in lq.ERR_KEYS}) for k in
             ("formula", "member") for m in ms]
    out = dict(case=case, flux=flux, complete=True, u0_vs_numpy_ic={"max": u0}, ref=dict(finite=True,
               self_err_rel_at_T=1e-14, stats=[[0, 0.6, 0.8, 1.2, 0.8, 0.1, 0.0, 0.0]]), marches=marches, rk3=rk3,
               local=local, census_ref=dict(n=100, limited=lim), census_steps=dict(n=50, limited=0), flips={},
               smooth={"pair_slopes": [3.0, 3.0, 3.0]}, h_rk3=1e-5, m0=10, ladder_dt_over_h=ms)
    out["summary"] = lq.summarize(out)
    return out


def _write(rows, d):
    os.makedirs(os.path.join(d, "json"), exist_ok=True)
    for r in rows:
        with open(os.path.join(d, "json", "lq_%s_%s.json" % (r["case"], r["flux"])), "w") as fh:
            json.dump(r, fh)


def test_verdicts():
    ok = {fl: _row("LQ1", fl) for fl in lq.FLUXES}
    assert lq.verdict(ok)[0] == "PASS", lq.verdict(ok)
    bad_q = copy.deepcopy(ok)
    bad_q["stock"] = _row("LQ1", "stock", q=0.3)
    assert lq.verdict(bad_q)[0] == "FAIL"
    bad_lim = dict(ok, lf=_row("LQ1", "lf", lim=3))
    assert lq.verdict(bad_lim)[0] == "FAIL"
    low = dict(ok, lf=_row("LQ1", "lf", pf=4.0), lfsoft=_row("LQ1", "lfsoft", pm=3.0))
    assert lq.verdict(low)[0] == "FAIL"
    one = dict(ok, lf=_row("LQ1", "lf", pf=4.0))                       # one smooth flux passing suffices
    assert lq.verdict(one)[0] == "PASS"
    bad_rk3 = dict(ok, lf=_row("LQ1", "lf", pr=2.0), lfsoft=_row("LQ1", "lfsoft", pr=2.0))
    assert lq.verdict(bad_rk3)[0] == "NO VERDICT"                    # harness invalid: no verdict, not a pass
    stock_low = dict(ok, stock=_row("LQ1", "stock", pf=2.0, pm=2.0))  # production order is reported, not ruled
    assert lq.verdict(stock_low)[0] == "PASS"
    miss = {k: v for k, v in ok.items() if k != "lf"}
    assert lq.verdict(miss)[0] == "NO VERDICT"
    st = dict(ok, stock=_row("LQ1", "stock", u0=1e-6))
    assert lq.verdict(st)[0] == "STOP"
    floor = dict(ok, lf=_row("LQ1", "lf"))
    for m in floor["lf"]["marches"]:
        m["err"] = {k: 1e-12 for k in lq.ERR_KEYS}                    # under the floor: no slope
    floor["lf"]["summary"] = lq.summarize(floor["lf"])
    floor["lfsoft"] = copy.deepcopy(floor["lf"])
    assert lq.verdict(floor)[0] == "NO VERDICT"


def test_report_runs():
    d = tempfile.mkdtemp()
    _write([_row("LQ1", fl) for fl in lq.FLUXES] + [_row("LQ2", "stock")], d)
    assert lq.main(["report", "--out", d]) == 0
    md = open(os.path.join(d, "md", "LOWQ_SCREEN.md"), encoding="utf-8").read()
    assert "**LQ1: PASS**" in md and "**LQ2: NO VERDICT**" in md and "**LQ3: NO VERDICT**" in md, md[:800]
    e = tempfile.mkdtemp()
    assert lq.main(["report", "--out", e]) == 0


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
