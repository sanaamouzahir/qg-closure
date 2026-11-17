"""the same-state hook (hooks.P2Hook) on CPU with a small FAKE scheme that speaks the production pass_hook protocol
(begin / pass / end events, a carried warm-start store, a halves fallback through _onestep_1d) and the REAL
nof_core.PassRecorder, rhem3 constants and ledger3d ledger: the 20-step bit identity with / without shadow
attempts, the same-state replay identity (and that it FAILS without the state transfer), the attempt / SVD / shell
rows, the Newton e_k columns (CPU, no jax)"""
import os

import numpy as np

import _cfg
from p2d import hooks as HK
from p2d import variants as VA
from p2d import wiring
from p2d import config as C

C0 = C.from_dict({"code": {"tree_root": _cfg.SI, "module_dirs": ["experiments/S5_3d/nn2_netonoff/code"],
                           "modules": {"rhem3": "integrators.scheme.rhem3", "nof_core": "nof_core",
                                       "ledger": "integrators.tools.ledger3d"}}})
wiring.setup_paths(C0)
R3 = wiring.mod(C0, "rhem3")
K = wiring.mod(C0, "nof_core")
LG = wiring.mod(C0, "ledger")
W = np.array([1.0, 0.5, 0.5, 0.5, 0.25])
SHAPE = (5, 4, 4, 4)


class _P:
    def __init__(self, led):
        self.xp = np
        self._led = led
        self._p = self

    def norm(self, a):
        wb = W.reshape((5, 1, 1, 1))
        return float(np.sqrt(np.sum((wb * a) ** 2)))


class _Raw:
    def __init__(self):
        self.w = W.reshape((5, 1, 1, 1))
        self.solves = []


class _Fields:
    dx = (0.1, 0.1, 0.1)

    def speed(self, u):
        return np.abs(u[1])


class Fake:
    """u_{k+1} = u_k + d_k, d_k = G(u_k) - u_k, G(u) = a u + b + eps * warm; a from the step's difficulty; the warm store
    _ws (carried state) feeds a tiny term so the attempt depends on it; rejection at q > 1 for k >= 2; fallback = two
    half steps through _onestep_1d"""

    def __init__(self, prob_raw, member_only=False):
        self.led = LG.Ledger()
        self.p = _P(self.led)
        self.prob_raw = prob_raw
        self.fields = _Fields()
        self.o = dict(newton_tol=3e-10, pass_gate=0.2)
        self.floor_knobs = {}
        self.theta = 0.1
        self._v3_eref = {}
        self._ws = {}
        self.pass_hook = None
        self.cnt = type("Cnt", (), {"d": {}})()
        self.member_only = member_only

    def _a(self, t):
        return 1.3 if int(round(t * 10)) % 3 == 1 else 0.5          # every third step diverges -> rejected

    def _attempt(self, u0, t, h, kind):
        a = self._a(t)
        b = np.full(SHAPE, 0.1) * h
        warm = self._ws.get("x", 0.0)
        u = u0.copy()
        nu = 1.0 + self.p.norm(u)
        if self.pass_hook:
            self.pass_hook(dict(ev="begin", kind=kind, attempt="main", u0=u, h=h, t1=t + h, t0=t, nu=nu, depth=0))
        nd_prev = None
        for k in range(60):
            self.led.charge(LG.vkey("axpy", u.size), 2)
            self.led.charge("f", 1)
            d = (a * u + b + 1e-3 * warm) - u
            nd = self.p.norm(d)
            q = nd / nd_prev if nd_prev else None
            act, test = None, None
            if nd <= 1e-12 * nu:
                act, test = "stop", "floor"
            elif q is not None and k >= 2 and q > 1.0:
                act, test = "reject", "rate_gt1"
            if self.pass_hook:
                self.pass_hook(dict(ev="pass", kind=kind, k=k, u=u, d=d, nd=nd, nu=nu, q=q, act=act, test=test))
            u = u + d
            if act == "stop":
                self._ws["x"] = float(np.mean(u))
                if self.pass_hook:
                    self.pass_hook(dict(ev="end", kind=kind, ok=True, reason="floor", u=u))
                return u
            if act == "reject":
                if self.pass_hook:
                    self.pass_hook(dict(ev="end", kind=kind, ok=False, reason="rate_gt1", u=None))
                return None
            nd_prev = nd
        return None

    def _onestep_1d(self, u, t, h):
        a = 0.5
        return a * u + 0.1 * h

    def step(self, S, dt, tight=False):
        u = None if self.member_only else self._attempt(S["u"], S["t"], dt, "full")
        if u is None:
            u = S["u"]
            tt = S["t"]
            for frac in (0.5, 0.5):
                u = self._onestep_1d(u, tt, frac * dt)
                tt += frac * dt
            self._v3_eref.pop(float(dt), None)
        else:
            self._v3_eref[float(dt)] = 1e-6
        return dict(S, u=u, t=S["t"] + dt), {}

    def fixed_point_full_nk(self, S, h, u_start, tol=1e-12, maxit=12, rtol=1e-8):
        a = self._a(S["t"])
        b = np.full(SHAPE, 0.1) * h + 1e-3 * self._ws.get("x", 0.0)
        return b / (1.0 - a), dict(its=1, res=0.0, converged=True)

    # the methods variants.install wraps (never called by this plain fake)
    def _v3_net(self, *a, **k):
        raise AssertionError

    def _nn2_corr(self, *a, **k):
        raise AssertionError

    def _v3_decide(self, *a, **k):
        raise AssertionError


class FakeFactory:
    def __init__(self, transfer=True):
        self.transfer = transfer

    def shadow_scheme(self, live, var, rule, mode):
        s = Fake(live.prob_raw)
        return VA.install(s, R3, {"name": var}, None, VA.Ctx(), rule)

    def newton_scheme(self, live):
        return Fake(live.prob_raw)

    def halves_scheme(self, live):
        return Fake(live.prob_raw, member_only=True)


def _run(tmp, hook_on, transfer=True, steps=12, shadows=True):
    raw = _Raw()
    live = Fake(raw)
    rec = K.PassRecorder(live, R3.g7_q_in, fac_fn=R3.fac_g7)
    live.pass_hook = rec
    hk = None
    if hook_on:
        task = dict(carried_state=(["_ws", "_v3_eref"] if transfer else []), norm_identity_tol=1e-10,
                    sdiag=dict(every=4, include_rejected=True, force_all=False), hash_states=True,
                    replay_variant="HERM", variant="HERM", _factory=FakeFactory(),
                    newton=dict(tol=1e-13, maxit=20, gmres_rtol=1e-8, flag_above=1e-12), halves=True,
                    svd=dict(m_max=8), shells=dict(rejected_every=1, accepted_steps=[0, 4], variants=["HERM"]),
                    shadows=([dict(variant="HERM", rule="R-std")] if shadows else []))
        hk = HK.P2Hook(task, live, rec, dict(nof_core=K, rhem3=R3), os.path.join(tmp, "p2raw"), lambda m: None)
    S = dict(u=np.zeros(SHAPE), t=0.0)
    us = []
    for i in range(steps):
        rec.step_i = i
        S, _r = live.step(S, 0.1)
        us.append(S["u"].copy())
    if hk is not None:
        hk.finish()
    return us, hk


def test_bit_identity_and_replay(tmp_path):
    a, hk = _run(str(tmp_path / "on"), True)
    b, _ = _run(str(tmp_path / "off"), False)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))                 # the reference is never changed
    sh = [r for r in hk.attempts if r["shadow"]]
    ref = [r for r in hk.attempts if not r["shadow"]]
    assert sh and len(sh) == len(ref)
    assert all(r["replay_identical"] for r in sh), [r["attempt_id"] for r in sh]
    rej = [r for r in ref if not r["accepted"]]
    acc = [r for r in ref if r["accepted"]]
    assert rej and acc
    assert all(r["q_ref_reject"] is not None and r["q_ref_reject"] > 1.0 for r in rej)
    assert all(r["q_ref_reject"] is None for r in acc)
    assert all(r["ustar_newton_it"] == 1 and r["eps0_2"] is not None for r in ref)
    assert all(r["efinal_2"] is not None and r["efinal_2"] < 1e-9 for r in acc)    # accepted state = u* (floor)
    assert all(r["du_halves_S"] is not None for r in acc)
    assert hk.svd_rows and all(r["m"] == min(8, r["k_reject"] + 1) for r in hk.svd_rows)
    assert hk.shell_rows and set(r["s"] for r in hk.shell_rows) == {0, 1, 2}
    assert not hk.problems, hk.problems
    for f in ("attempts.jsonl", "shadow_passes.csv", "ref_pass_extras.csv", "svd_raw.csv", "shells_raw.csv",
              "step_hash.csv", "HOOK_DONE.json"):
        assert os.path.exists(tmp_path / "on" / "p2raw" / f), f


def test_replay_fails_without_state_transfer(tmp_path):
    _a, hk = _run(str(tmp_path / "nt"), True, transfer=False)
    sh = [r for r in hk.attempts if r["shadow"]]
    assert any(r["replay_identical"] is False for r in sh)                  # the check is able to fail
