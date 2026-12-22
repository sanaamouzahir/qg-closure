"""test_tc.py -- pure tests of the TGV training-case comparator job (no jax, no GPU, no simulation): the plan, the ARK
walk, the positivity-only guard wiring (through the REAL cmp20_cmp and ltj modules), the no-blow-up march (through the
REAL integrators.baseline.ark3 / ark4 march with a toy scheme), the price-key rule (the REAL wp_report).
    python -B test_tc.py            (TC_FX = the fetched build roots: also checks plan.json == build(TC_FX))
    python -B -m pytest -q test_tc.py"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
sys.path.insert(0, HERE)
import tc_plan as TP  # noqa: E402
import tc_cmp as TC  # noqa: E402  (imports the real cmp20_cmp -> wp_cmp: puts the tree first on sys.path; no jax)

FX = os.environ.get("TC_FX")
PLAN = json.load(open(TP.PLAN))


def test_no_jax_imported():
    assert "jax" not in sys.modules


def test_plan_equals_build():
    if not FX:
        return
    P = TP.build(FX)
    assert json.loads(json.dumps(P, sort_keys=True)) == PLAN


def test_plan_cases_and_order():
    P = PLAN
    assert len(P["cases"]) == 15 and len(P["tasks"]) == 45
    assert sorted(c["yaml"] for c in P["cases"].values()) == sorted(y for y, *_ in TP.CASES)
    S = [P["cases"][l]["S"] for l in P["order"]]
    assert S == sorted(S, reverse=True)
    assert [P["cases"][l]["order"] for l in P["order"]] == list(range(1, 16))
    for lab, c in P["cases"].items():
        assert abs(c["S"] - c["lam_max"] / c["lam_ac"]) < 1e-12 * c["S"]
        assert abs(c["h_ac"] - TP.H_FAC / c["lam_ac"]) < 1e-15
        assert c["group"] == "cs16" and c["chain"] in ("tg2", "sp_v2")
        assert c["stop_err"] >= 1e-9 and c["stop_err"] >= TP.FLOOR_X * c["floor_rel_l2"] * (1 - 1e-12)
        assert c["floor_limited"] == (c["stop_err"] > 1e-9)
        assert c["ref_verdict"] == "PASS"
        assert c["dim"] in (2, 3) and c["flow"] == ("TG2" if c["dim"] == 2 else "TGV")
        assert lab.startswith(c["flow"] + "k") and lab.endswith("_%d" % c["grid"])
        assert c["n_state"] == 5 * c["grid"] ** c["dim"] * (5 if c["dim"] == 2 else 1)
        if c["chain"] == "sp_v2":
            assert P["registry"][lab] == c["registry"] and int(c["registry"]["dim"]) == c["dim"]
        else:
            assert lab not in P["registry"]
        for s in ("ark3", "ark4"):
            assert 3 <= c["ark"][s]["N_start"] <= TP.NCAP[s]
    assert set(P["registry"]) == {l for l, c in P["cases"].items() if c["chain"] == "sp_v2"}


def test_plan_tasks():
    P = PLAN
    ids = [t["id"] for t in P["tasks"]]
    assert len(set(ids)) == 45
    for lab in P["cases"]:
        ts = [t for t in P["tasks"] if t["case"] == lab]
        assert sorted(t["scheme"] for t in ts) == ["ark3", "ark4", "rk3"]
        for t in ts:
            if t["scheme"] == "rk3":
                assert t["kind"] == "explicit" and t["variant"] == "cold" and t["N_first"] == P["cases"][lab]["W"]
            else:
                assert t["kind"] == "arkladder" and t["variant"] == "warm" and t["stop_err"] == P["cases"][lab]["stop_err"]
    # the pool starts by priority: every task of a stiffer case before every task of a milder one
    pri = {}
    for t in P["tasks"]:
        pri.setdefault(t["order"], []).append(t["priority"])
    for o in range(1, 15):
        assert min(pri[o]) > max(pri[o + 1])
    # cmp20_cmp.run_task's fields
    assert P["floor_stop"] == 5e-10 and P["targets"] == [1e-6, 1e-7, 1e-8, 1e-9]
    assert P["estimate"]["wall_with_margin_h"] <= 11.5


def test_positivity_why():
    assert TC.positivity_why([0.0, 1.0, 1.0, 0.5, 0.2, 0, 0]) == []
    assert TC.positivity_why([0.0, 1.0, 1.0, 0.0, 0.2, 0, 0]) == ["min density 0 <= 0"]
    assert len(TC.positivity_why([0.0, 1.0, 1.0, -1.0, -2.0, 0, 0])) == 2
    assert TC.positivity_why(None) == []
    # growth is NOT a stop: a field 1e6 x its start value with rho, p > 0 passes
    assert TC.positivity_why([0.0, 1.0, 1.0, 1e-3, 1e6, 0, 0]) == []


def _model(edge, C, p, W=1000):
    """toy runner: stable (completed, rel <= 0.1) for N >= edge, rel l2 = C (W / N)^p"""
    calls = []

    def E(N):
        calls.append(N)
        if N < edge:
            return dict(completed=True, err_T_rel_l2=0.5, err_T_scheme_norm=0.5)
        e = C * (W / float(N)) ** p
        return dict(completed=True, err_T_rel_l2=e, err_T_scheme_norm=e)
    return E, calls


def test_fine_next():
    rows = [dict(N=100, completed=True, err_T_rel_l2=1e-5), dict(N=200, completed=True, err_T_rel_l2=1.25e-6)]
    N, why = TC.fine_next(rows, 1e-9, 1.3, 3.0, 1.0, 5.0)
    assert N == 600 and "order 3.00" in why                       # (1.25e-6 / 5e-10)^(1/3) = 13.6 -> clamped x 3
    rows = [dict(N=100, completed=True, err_T_rel_l2=8e-9), dict(N=200, completed=True, err_T_rel_l2=1e-9 * 1.5)]
    N, why = TC.fine_next(rows, 1e-9, 1.3, 3.0, 1.0, 5.0)
    assert N == int(math.ceil(200 * max(1.3, (1.5e-9 / 5e-10) ** (1 / math.log2(8 / 1.5)))))
    assert TC.fine_next([dict(N=5, completed=True, err_T_rel_l2=5e-10)], 1e-9, 1.3, 3, 1, 5)[0] is None
    assert TC.fine_next([dict(N=5, completed=False)], 1e-9, 1.3, 3, 1, 5)[0] is None


def test_ark_walk_start_stable():
    E, calls = _model(edge=40, C=1e-9, p=3.0)
    w = TC.ark_walk(E, 100, 6000, 1e-9, PLAN["rules"])
    assert "stable" in w["edge"] and w["coarse"][-1]["stable"] is False
    st = [c["N"] for c in w["coarse"] if c["stable"]]
    assert min(st) / 1.3 < 40 <= min(st)                           # the edge bracketed to one x1.3 step
    assert w["reached_stop"] and w["finest_rel_l2"] <= 1e-9
    assert len(calls) == len(set(calls)) and max(calls) <= 6000


def test_ark_walk_start_unstable_and_cap():
    E, calls = _model(edge=400, C=1e-9, p=3.0)
    w = TC.ark_walk(E, 50, 6000, 1e-9, PLAN["rules"])
    st = [c["N"] for c in w["coarse"] if c["stable"]]
    assert len(st) == 1 and st[0] >= 400 and st[0] / 1.3 < 400 + 1
    assert w["reached_stop"]
    E, calls = _model(edge=10, C=1e-3, p=2.0)
    w = TC.ark_walk(E, 20, 300, 1e-9, PLAN["rules"])               # 1e-9 needs N = 1e6: the cap stops the walk
    assert not w["reached_stop"] and max(calls) == 300 and "cap" in w["stop"]
    E, calls = _model(edge=10 ** 9, C=1e-6, p=3.0)
    w = TC.ark_walk(E, 50, 6000, 1e-9, PLAN["rules"])              # never stable
    assert w["stop"] == "no stable rung" and not w["fine"]


def test_guard_replaced_in_real_cmp20():
    import cmp20_cmp as CM
    assert CM is TC.CM
    g0 = CM.install_abs_guard
    TC.wire_guard()
    assert CM.install_abs_guard is TC.install_positivity_guard
    assert TC.STATE["replaced"].endswith("install_abs_guard")
    TC.wire_guard()                                                 # idempotent
    assert CM.install_abs_guard is TC.install_positivity_guard
    CM.install_abs_guard = g0                                       # restore for the other tests
    TC.STATE["replaced"] = None


class _NP(object):
    """numpy stand-in for ltj.Monitor (its probe returns a list)"""
    @staticmethod
    def asarray(x):
        class A(list):
            def ravel(self):
                return self
        return A(x)


class _GA(FloatingPointError):
    pass


def _fake_monitor_cls():
    """ltj.Monitor's observe, statement for statement (the probe row + the finiteness guard), for the laptop: the real
    ltj imports the S5 experiment tree (S5_EXPERIMENTS), absent here; the job's smoke checks the guard on the real one"""
    import array

    class Mon(object):
        def __init__(self, probe, tag):
            self.probe, self.tag, self.buf, self.ncol, self.fired = probe, tag, array.array("d"), None, None

        def observe(self, t, u, extra=None):
            v = [float(x) for x in self.probe(u)[:6]]
            r = [float(t)] + v + ([float(e) for e in extra] if extra else [])
            if self.ncol is None:
                self.ncol = len(r)
            self.buf.extend(r)
            if not (v[0] == 1.0 and v[1] == 1.0):
                n = len(self.buf) // self.ncol
                self.fired = dict(step_index=n - 1, t=float(t))
                raise _GA("finiteness guard (%s): non-finite at observed step %d" % (self.tag, n - 1))
    return Mon


def _monitor_cases(Mon, GA, make):
    state = {"v": [1.0, 1.0, 0.5, 0.2, 0.0, 0.0]}                 # finite_u, finite_f, rho_min, p_min, ...
    M = make(Mon, lambda u: state["v"], "t")
    M.observe(0.0, None)
    state["v"] = [1.0, 1.0, 0.5, 1e9, 0.0, 0.0]                   # huge growth, rho, p > 0: no stop
    M.observe(0.1, None)
    state["v"] = [1.0, 1.0, 0.5, -1e-3, 0.0, 0.0]                 # p <= 0: stop
    try:
        M.observe(0.2, None)
        raise AssertionError("no stop on p <= 0")
    except GA as ex:
        assert "min pressure" in str(ex) and M.fired["step_index"] == 2
    M2 = make(Mon, lambda u: [1.0, 0.0, 0.5, 0.2, 0.0, 0.0], "t2")    # non-finite f: the original guard
    try:
        M2.observe(0.0, None)
        raise AssertionError("no finiteness stop")
    except GA as ex:
        assert "finiteness guard" in str(ex)


def test_positivity_wrap_monitor():
    Mon = _fake_monitor_cls()
    assert TC.wrap_monitor(Mon, _GA) is True and TC.wrap_monitor(Mon, _GA) is False
    _monitor_cases(Mon, _GA, lambda C, pr, tag: C(pr, tag))


def test_positivity_on_real_ltj_monitor_if_importable():
    try:
        import ltj
    except Exception:                                               # noqa: BLE001  (laptop: no S5 experiment tree)
        return
    o0, had = ltj.Monitor.observe, getattr(ltj.Monitor, "_tc_pos", False)
    try:
        TC.wrap_monitor(ltj.Monitor, ltj.GuardAbort)
        _monitor_cases(ltj.Monitor, ltj.GuardAbort, lambda C, pr, tag: C(pr, _NP, tag))
    finally:
        ltj.Monitor.observe = o0
        ltj.Monitor._tc_pos = had


class _P(object):
    def __init__(self, bad=None):
        self.bad = bad

    def norm(self, u):
        return abs(u)

    def admissible(self, u):
        return self.bad is None or u < self.bad


class _S(object):
    def __init__(self, g, bad=None):
        self.p, self.g = _P(bad), g

    def step(self, u, t, h):
        return u * self.g


def test_march_without_blowup_guard_real_ark3_ark4():
    import integrators.baseline.ark3 as A3m
    import integrators.baseline.ark4 as A4m
    m0 = A3m.march
    try:
        assert m0(_S(100.0), 1.0, 0.0, 0.1, 5)["status"] == "blowup"          # the stock guard fires at 1e6 x
        assert TC.patch_march(A3m, A4m) is True and TC.patch_march(A3m, A4m) is False
        assert A4m.march is A3m.march and A3m.march._tc_noblowup
        r = A3m.march(_S(100.0), 1.0, 0.0, 0.1, 5)
        assert r["status"] == "ok" and r["steps"] == 5                        # growth is not a stop
        assert A3m.march(_S(float("inf")), 1.0, 0.0, 0.1, 5)["status"] == "nonfinite"
        assert A3m.march(_S(10.0, bad=50.0), 1.0, 0.0, 0.1, 5)["status"] == "inadmissible"
        assert A3m.march(_S(100.0), 1.0, 0.0, 0.1, 5, guard=1e6)["status"] == "ok"   # a caller's guard is overridden
    finally:
        A3m.march = getattr(A3m.march, "_tc_base", m0)
        A4m.march = A3m.march


def test_price_state_len_keys_real_wp_report():
    sys.path.insert(1, os.path.join(S5, "nn2_inloop1", "wp16"))
    import wp_report as WR
    import tc_job as TJ
    a0, b0 = dict(WR.ALIAS), tuple(WR.BOOKKEEPING)
    try:
        rec = TJ.state_len_keys(PLAN)
        assert sorted(rec["added"]) == sorted({5 * 64 * 64 * 5, 5 * 128 * 128 * 5, 5 * 256 * 256 * 5})
        for n in rec["added"]:
            assert WR.ALIAS["fdnorm[n=%d]" % n] == "norm[n=%d]" % n and "norm[n=%d]" % n in WR.BOOKKEEPING
        assert "norm[n=1310720]" in WR.BOOKKEEPING
    finally:
        WR.ALIAS, WR.BOOKKEEPING = a0, b0


def test_stage_file_rule(tmp_path=None):
    import tempfile
    import tc_job as TJ
    d = tempfile.mkdtemp(prefix="tc_stage_")
    lab = "TGVk2p5000em02_64"
    for rel in ("cases/%s/setup.json" % lab, "cases/%s/spinup/x.npy" % lab, "ref_work/reference/%s/h4_000589.npy" % lab,
                "ref_work/reference_start/%s/h4_000000.npy" % lab, "ref_out/json/h/reference/%s.json" % lab,
                "ref_out/json/h/provenance/sfc_ref__%s.json" % lab, "ref_out/json/h/reference/TGVk2p5000em04_64.json",
                "cases/TGVk2p5000em04_64/setup.json"):
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write("x")
    got = sorted(r.replace(os.sep, "/") for _s, r in TJ.stage_files(d, lab))
    assert got == sorted(["cases/%s/setup.json" % lab, "cases/%s/spinup/x.npy" % lab,
                          "ref_work/reference/%s/h4_000589.npy" % lab, "ref_work/reference_start/%s/h4_000000.npy" % lab,
                          "ref_out/json/h/reference/%s.json" % lab, "ref_out/json/h/provenance/sfc_ref__%s.json" % lab])
    for dp, dn, fn in os.walk(d, topdown=False):
        for f in fn:
            os.remove(os.path.join(dp, f))
        os.rmdir(dp)


def test_child_commands():
    import tc_job as TJ
    P = PLAN
    for lab, c in P["cases"].items():
        cmd = TJ.chain_cmd(P, lab, TJ.TC_CMP, "run", "--plan", "p", "--task", "x", "--case", lab, "--out", "o")
        assert cmd[2].endswith(("tg2_chain.py" if c["chain"] == "tg2" else "sp_v2_chain.py")) and cmd[3] == "entry"
        assert os.path.exists(cmd[2]) and cmd[cmd.index("--case") + 1] == lab
        e = TJ.case_env("/o", P, lab, "t")
        assert ("SP_V2_REG" in e) == (c["chain"] == "sp_v2") and e["JAX_ENABLE_X64"] == "1"


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
    print("test_tc: %d tests OK" % n)
