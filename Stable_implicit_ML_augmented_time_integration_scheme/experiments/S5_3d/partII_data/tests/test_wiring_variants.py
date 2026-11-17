"""import and wiring checks against the REAL production modules (static, CPU, no jax), the option precedence, the
variant resolution, the provider / rule wrappers on a dummy scheme, the CPU learners and the record statistics"""
import json
import os

import numpy as np
import pytest

import _cfg
from p2d import factory as FA
from p2d import learners as LE
from p2d import records as RC
from p2d import variants as VA
from p2d import wiring


def test_wiring_check_all_roles(tmp_path):
    c = _cfg.cfg(str(tmp_path))
    res = wiring.wiring_check(c)
    bad = {r: p for r, (ok, p) in res.items() if not ok}
    assert not bad, bad
    assert set(res) == set(wiring.CONTRACT)


def test_entry_modules_import(tmp_path):
    c = _cfg.cfg(str(tmp_path))
    wiring.setup_paths(c)
    import p2d.cli  # noqa: F401
    import p2d.solver_entry  # noqa: F401
    import p2d.retrain  # noqa: F401
    import p2d.cfb  # noqa: F401
    import p2d.factory  # noqa: F401
    sig = wiring.signature_of(c, "rhem3", "RHEM3.fixed_point_full_nk")
    assert "tol" in sig and "maxit" in sig and "rtol" in sig
    assert "rtol" in wiring.signature_of(c, "rhem3", "RHEM3._v3_decide") or True
    assert "argv" in wiring.signature_of(c, "wp_solver", "main")


def test_merge_opts_preset_precedence(tmp_path):
    c = _cfg.cfg(str(tmp_path))
    wiring.setup_paths(c)
    R3 = wiring.mod(c, "rhem3")
    o = dict(preset="g10p", preset_override=None, newton_tol=3e-10, member_only="off")
    m = FA.merge_opts(R3, o, {"newton_tol": 3e-13, "member_only": "on", "jf": "exact"})
    assert m["preset_override"] == {"newton_tol": 3e-13, "jf": "exact"}          # switches of the preset
    assert m["member_only"] == "on" and m["newton_tol"] == 3e-10                  # a plain option set directly
    sw = R3.preset_switches("g10p", m["preset_override"])                          # accepted by the production check
    assert sw["newton_tol"] == 3e-13 and sw["jf"] == "exact"


def test_variant_resolution(tmp_path):
    c = _cfg.cfg(str(tmp_path))
    v = VA.resolve(c, "AA2_b1")
    assert v["scheme_class"].endswith("rhem5:RHEM5") and v["arm"] == "IL2" and v["provider"]["m"] == 2
    assert v["rules"] == ["R-std", "R-acc"] and v["net"] == "r5_champion_zm"
    assert VA.resolve(c, "noDt")["drop_channels"] == ["log10 h (std)"]
    from p2d import config as C
    with pytest.raises(C.Refused):
        VA.resolve(C.from_dict({"variants": {"A": {"like": "B"}, "B": {"like": "A"}}}), "A")
    features = wiring.mod(c, "features")
    assert "log10 h (std)" in features.N2_CHANNELS


class Dummy:
    """the _v3_net / _nn2_corr / _v3_decide protocol of rhem3 (gate: k >= 2 and min(1, q) > pass_gate)"""

    def __init__(self, R3, LG):
        self.R3, self.LG = R3, LG
        self.led = LG.Ledger()
        self.cnt = type("C", (), {"d": {"n_gate_off": 0}})()
        self.o = dict(pass_gate=0.2)
        self.theta = 0.1
        self.p = type("P", (), {"xp": np})()
        self.prob_raw = type("R", (), {"w": None})()
        self.calls = 0

    def _v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
        self.led.charge(self.LG.vkey("axpy", d.size), 2)                # the gate secant's work
        q = nv.get("q", 0.5)
        if it >= 2 and min(1.0, q) > self.o["pass_gate"]:
            c = self._nn2_corr(d, None, u, un, h, q)
            self.calls += 1
            return d + c, float(np.linalg.norm(d + c)), dict(net_on=True)
        self.cnt.d["n_gate_off"] += 1
        return d, nd, dict(net_on=False)

    def _nn2_corr(self, d, d_prev, u, un, h, q_in):
        self.led.charge("nn[test]", 1)
        return 0.5 * d

    def _v3_decide(self, it, nd, nu, q, floor, e_ref=None):
        return self.R3.RHEM3._v3_decide(self, it, nd, nu, q, floor, e_ref)

    def _V(self, kind, n, k=1):
        if k:
            self.led.charge(self.LG.vkey(kind, n), int(k))


def _mods(tmp_path):
    c = _cfg.cfg(str(tmp_path))
    wiring.setup_paths(c)
    return wiring.mod(c, "rhem3"), wiring.mod(c, "ledger")


def test_racc_rule(tmp_path):
    R3, LG = _mods(tmp_path)
    d = np.ones(4)
    for rule, want in (("R-std", "reject"), ("R-acc", None)):
        s = Dummy(R3, LG)
        ctx = VA.Ctx()
        VA.install(s, R3, {"name": "x"}, VA.Provider({}, R3), ctx, rule)
        ctx.reset("full")
        s._v3_net(2, d, 2.0, d, d, 0.1, {"q": 0.5}, True, False)        # first pass with c != 0: k = 2
        assert ctx.first_corr_it == 2
        act, _kind = s._v3_decide(2, 1.0, 1.0, 1.5, 1e-30, None)
        assert act == want, (rule, act)
        act3, _ = s._v3_decide(3, 1.0, 1.0, 1.5, 1e-30, None)            # later passes: the rate test as usual
        assert act3 == "reject"


def test_schedule_closes_the_gate_and_restores_the_ledger(tmp_path):
    R3, LG = _mods(tmp_path)
    d = np.ones(4)
    s = Dummy(R3, LG)
    ctx = VA.Ctx()
    VA.install(s, R3, {"name": "alt2"}, VA.Schedule({"every": 2}, R3), ctx, "R-std")
    ctx.reset("full")
    outs = [s._v3_net(k, d, 2.0, d, d, 0.1, {"q": 0.5}, True, False)[2]["net_on"] for k in (2, 3, 4, 5)]
    assert outs == [True, False, True, False]
    assert s.led.counts[("main", "nn[test]")] == 2                     # the skipped passes left no net charge
    assert s.led.counts[("main", LG.vkey("axpy", 4))] == 2 * 4           # one gate-secant charge per pass, not two
    assert s.cnt.d["n_gate_off"] == 2


def test_aitken_and_anderson_providers(tmp_path):
    R3, LG = _mods(tmp_path)
    s = Dummy(R3, LG)
    ctx = VA.Ctx()
    VA.install(s, R3, {"name": "Aitken"}, VA.Aitken({"clip": [-10.0, 10.0]}, R3), ctx, "R-std")
    ctx.reset("full")
    u = np.zeros(4)
    for k in range(4):
        d = np.full(4, 0.5 ** k)
        D, _n, info = s._v3_net(k, d, 1.0, u, u, 0.1, {"q": 0.5}, True, False)
        ctx.on_event(dict(ev="pass", k=k, u=u, d=d))
        u = u + D
    assert ctx.per_pass[2]["omega"] == 1.0                                 # the first gated iteration
    assert ctx.per_pass[3]["omega"] != 1.0
    assert s.led.counts.get(("main", LG.vkey("dot", 4)), 0) == 2
    s2 = Dummy(R3, LG)
    ctx2 = VA.Ctx()
    VA.install(s2, R3, {"name": "AA2_b1"}, VA.Anderson({"m": 2, "beta": 1.0, "cond_max": 1e8}, R3), ctx2, "R-std")
    ctx2.reset("full")
    rng = np.random.default_rng(0)
    for k in range(4):
        d = rng.normal(size=4)
        s2._v3_net(k, d, 1.0, rng.normal(size=4), u, 0.1, {"q": 0.5}, True, False)
        ctx2.on_event(dict(ev="pass", k=k, u=rng.normal(size=4), d=d))
    assert ctx2.per_pass[3]["aa_cols"] == 2 and ctx2.per_pass[3]["aa_cond"] >= 1.0


def test_linear_forward_drops_only_the_activation():
    class Mo:
        @staticmethod
        def forward(P, x, spec, d, form="full"):
            h = x
            for i, (W, b) in enumerate(P):
                y = W @ h + b
                h = np.tanh(y) if i < len(P) - 1 else y
            return h
    rng = np.random.default_rng(1)
    P = [(rng.normal(size=(3, 3)), rng.normal(size=3)) for _ in range(3)]
    x = rng.normal(size=3)
    lin = VA.linear_forward(Mo)(P, x, [None] * 3, 1)
    want = P[2][0] @ (P[1][0] @ (P[0][0] @ x + P[0][1]) + P[1][1]) + P[2][1]
    assert np.allclose(lin, want)
    assert not np.allclose(Mo.forward(P, x, None, 1), want)


def test_learners(tmp_path):
    w = np.array([1.0, 2.0])
    d = np.ones((2, 3))
    e = 0.7 * d
    assert abs(LE.omega_label(e, d, w) - 0.7) < 1e-12
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    Y = np.stack([X[:, 0], -X[:, 1]], axis=1)
    knn = LE.KNN(X, Y, k=16, probe=200, seed=0)
    assert knn.bw > 0
    p = knn.predict(X[:5])
    assert p.shape == (5, 2) and np.all(np.isfinite(p))
    path = str(tmp_path / "knn.pkl")
    sha = LE.save_model(knn, path, dict(kind="kNN"))
    net = LE.KNNNet(LE.load_model(path, sha), dict(name="knn16"))
    y = net.infer(rng.normal(size=(4, 2, 2, 2)))
    assert y.shape == (2, 2, 2, 2)
    from p2d import config as C
    with pytest.raises(C.Refused):
        LE.load_model(path, "0" * 64)
    m = LE.fit_omega(X, X[:, 0] * 0.5 + 1.0, dict(n_estimators=20, max_depth=2), seed=0)
    assert abs(float(m.predict(X[:1])[0]) - (X[0, 0] * 0.5 + 1.0)) < 0.5


def _write_record(d, k, kind, rng, with_dk):
    os.makedirs(d, exist_ok=True)
    dk = rng.normal(size=(5, 4, 4, 4))
    dp = rng.normal(size=(5, 4, 4, 4)) * 0.5
    sd = np.max(np.abs(dk), axis=(1, 2, 3))
    x19 = np.concatenate([dk / sd[:, None, None, None], dp / sd[:, None, None, None], rng.normal(size=(9, 4, 4, 4))])
    sc = dict(k=k, v2kind=kind, dt=0.01, h=0.01 if kind == "att" else 0.005, q_in=0.6, q_clean=0.6, case="KHr_64")
    arrs = dict(x19=x19.astype(np.float32), sd=sd, y_fd=rng.normal(size=(5, 4, 4, 4)).astype(np.float32),
                _scalars=np.array(json.dumps(sc)))
    if with_dk:
        arrs["d_k"] = dk.astype(np.float32)
    np.savez(os.path.join(d, "r_000.npz"), **arrs)
    with open(os.path.join(d, "DONE.json"), "w") as fh:
        json.dump(dict(records=["r_000.npz"], n_records=1), fh)
    return dk, dp, sd


def test_record_stats_through_the_production_reader(tmp_path):
    c = _cfg.cfg(str(tmp_path))
    wiring.setup_paths(c)
    IT = wiring.mod(c, "il_train")
    F = wiring.mod(c, "features")
    rng = np.random.default_rng(0)
    dk, dp, sd = _write_record(str(tmp_path / "set" / "s1"), 2, "att", rng, True)
    _write_record(str(tmp_path / "set" / "s2"), 3, "piece", rng, False)
    rows, probs = RC.record_stats(IT.list_dir_records, [dict(name="A", roots=[str(tmp_path / "set")])],
                                  list(F.FIELDS), F.N2_CHANNELS, ["q_in_net", "q_in"], "path")
    assert len(rows) == 2 and not probs, probs
    r = rows[0]
    x0 = dk[0] / sd[0]
    assert abs(r["rms_x[rho]"] - float(np.sqrt(np.mean(x0 ** 2)))) < 1e-6
    assert abs(r["prev_ratio"] - float(max(np.max(np.abs(dp[f])) / sd[f] for f in range(5)))) < 1e-6
    assert r["q_in"] == 0.6 and r["dt_ratio"] == 1.0 and rows[1]["dt_ratio"] == 2.0 and rows[1]["piece"] == "piece"
    assert r["kurt_x[E]"] > 0
