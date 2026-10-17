"""Tests for X4R2 v3 (x4_rhem2_v3.py, x4_re31_v3.py): every step attempt is recorded, no numerics change, c from
integer step counts.  INCIDENT_LOG 2026-10-17 (failed attempts unrecorded) and 2026-10-16 (c rounding).

No jax, laptop CPU:  python -I test_x4r2_v3_attempts.py   (or pytest).  Tiny 1-D grids (M = 16 / 32), numpy + scipy.
  bit-identity (core)     x4_rhem2_v2.march vs x4_rhem2_v3.march: heater / hot spot / Burgers (Newton fallback),
                          half2 / ramp4 / ramp4ts, natural halvings, forced failures (correction cap 2 / 3, GMRES cap
                          3): final states np.array_equal, every accepted record equal on every v2 key except wall_s.
  bit-identity (adapter)  x4_re31_v2.run vs x4_re31_v3.run with the 1-D problem in place of Prob3D and a fake runner:
                          every saved state and every error bit-identical, same halvings; the v3 rows carry the
                          failed attempts.
  c rounding              the H1_128 x450 arithmetic (h, t0 recovered from round 1): v2 stores c = 8999.999999999 and
                          loses the window-end error; v3 stores c = 9000 (int) and scores it with the same state.
  machine check           (static) every StepFail is built by RHEM2._fail; every newton / corrections call in step /
                          start sits in a try whose StepFail handler calls _attempt_record and re-raises; the adapter's
                          handler writes the records.  (runtime) a forced failure yields a 'failed_attempt' record
                          with every required field, in the core and in the adapter row / step files / log.
"""
import ast
import math
import os
import sys
import types
from contextlib import contextmanager

import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x4_rhem2_v2 as R2  # noqa: E402
import x4_rhem2_v3 as R3  # noqa: E402
import x4_rbench1d as B1  # noqa: E402   (1-D problem classes only)
import x4_rbench1d_v2 as BV  # noqa: E402   (Burgers1D)

REQUIRED = ("j", "attempt", "attempt_at_j", "dt", "modes", "rho", "G_per_corr", "n_switch", "krylov_per_corr",
            "gmres_rel_per_corr", "backtrack_per_corr", "predictor", "guard", "guard_detail", "fail", "loop",
            "fail_corr", "n_f", "wall_s", "status", "c", "tight")
H1 = {"h": 2.802058165838502e-06, "t0": 1.1000020124797114}          # recovered bit-exactly from round 1


# ------------------------------------------------------------------------------------------------ helpers
@contextmanager
def cap(n):
    """Correction cap n in BOTH modules (module global read at call time)."""
    o2, o3 = R2.NEWTON_MAX, R3.NEWTON_MAX
    R2.NEWTON_MAX = R3.NEWTON_MAX = n
    try:
        yield
    finally:
        R2.NEWTON_MAX, R3.NEWTON_MAX = o2, o3


def same(a, b, path="", skip=("wall_s",)):
    """a (v2 value) == b (v3 value) on every v2 key; arrays bitwise; floats exact (NaN == NaN)."""
    if isinstance(a, dict):
        assert isinstance(b, dict), path
        for k, v in a.items():
            if k in skip:
                continue
            assert k in b, (path, k)
            same(v, b[k], path + "." + str(k), skip)
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), (path, a, b)
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, "%s[%d]" % (path, i), skip)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b, equal_nan=True), path
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    else:
        assert a == b and type(a) is type(b), (path, a, b)


def _march(R, mk, T, N, start, kw):
    p = mk()
    s = R.RHEM2(p, **kw)
    try:
        S, recs, info = R.march(s, p.u0(), 0.0, T, N, start=start)
        return S["u"], recs, info, None
    except R.StepFail as ex:
        return None, getattr(ex, "records", None), None, str(ex)


CORE_CASES = [  # (label, problem, T, N, start, scheme kwargs, cap)
    ("heater N2 half2 (natural halving)", lambda: B1.Cond1D(M=16, kind="heater"), 0.3, 2, "half2", {}, 10),
    ("heater N2 ramp4 (natural halving)", lambda: B1.Cond1D(M=16, kind="heater"), 0.3, 2, "ramp4", {}, 10),
    ("heater N4 ramp4ts", lambda: B1.Cond1D(M=16, kind="heater"), 0.3, 4, "ramp4ts", {}, 10),
    ("hotspot N6 ramp4", lambda: B1.Cond1D(M=16, kind="hotspot"), 0.1, 6, "ramp4", {}, 10),
    ("hotspot N4 half2 nopred", lambda: B1.Cond1D(M=16, kind="hotspot"), 0.1, 4, "half2", {"nopred": True}, 10),
    ("Burgers N8 (Newton fallback fires)", lambda: BV.Burgers1D(M=32, k0=0.02, case="smooth"), 1.0, 8, "half2",
     {"gmres_max": 40}, 10),
    ("Burgers N8 cap 3 (functional fails after fallback)", lambda: BV.Burgers1D(M=32, k0=0.02, case="smooth"), 1.0, 8,
     "half2", {"gmres_max": 40}, 3),
    ("heater N4 cap 3 (start + tight fail)", lambda: B1.Cond1D(M=16, kind="heater"), 0.3, 4, "half2", {}, 3),
    ("heater N4 ramp4 cap 2 (4 halvings, failed ramp sub-steps)", lambda: B1.Cond1D(M=16, kind="heater"), 0.3, 4,
     "ramp4", {}, 2),
    ("hotspot N4 ramp4 cap 2 (failed_step)", lambda: B1.Cond1D(M=16, kind="hotspot"), 0.1, 4, "ramp4", {}, 2),
    ("heater N2 GMRES cap 3 (stagnation)", lambda: B1.Cond1D(M=16, kind="heater"), 0.3, 2, "half2", {"gmres_max": 3},
     10),
]


# ------------------------------------------------------------------------------------------------ core bit identity
def test_core_bit_identity():
    n_failed_total = 0
    for label, mk, T, N, start, kw, nc in CORE_CASES:
        with cap(nc):
            u2, rec2, info2, ex2 = _march(R2, mk, T, N, start, kw)
            u3, rec3, info3, ex3 = _march(R3, mk, T, N, start, kw)
        assert ex2 == ex3, (label, ex2, ex3)
        if u2 is None:
            assert u3 is None, label
        else:
            assert np.array_equal(u2, u3), label                       # final state, bit for bit
            assert info2 == info3, (label, info2, info3)
        if rec2 is None:                                               # v2 raised: no records on its side
            assert rec3 and rec3[-1]["status"] == "failed_attempt", label
            n_failed_total += 1
            continue
        a2 = [r for r in rec2 if "fail" not in r]                      # v2 keeps accepted + one 'fail' dict / halving
        a3 = [r for r in rec3 if r.get("status") not in R3.FAILED_STATUSES and "fail" not in r]
        assert len(a2) == len(a3), (label, len(a2), len(a3))
        for x, y in zip(a2, a3):
            same(x, y, label)
        f2 = [r for r in rec2 if "fail" in r and "status" not in r]
        f3 = [r for r in rec3 if "fail" in r and "status" not in r]
        assert f2 == f3, label                                         # the v2 fail markers, unchanged
        fa = [r for r in rec3 if r.get("status") == "failed_attempt"]
        assert len(fa) == len(f2), (label, len(fa), len(f2))         # one failed_attempt record per StepFail
        n_failed_total += len(fa)
    assert n_failed_total >= 10, n_failed_total


# ------------------------------------------------------------------------------------------------ machine check (runtime)
def test_failed_attempt_record_fields_core():
    mk = lambda: BV.Burgers1D(M=32, k0=0.02, case="smooth")            # noqa: E731
    with cap(3):
        u, recs, info, ex = _march(R3, mk, 1.0, 8, "half2", {"gmres_max": 40})
    fa = [r for r in recs if r.get("status") == "failed_attempt"]
    assert fa, "a forced failure must leave a failed_attempt record"
    for r in fa:
        for k in ("dt", "modes", "rho", "G_per_corr", "n_switch", "krylov_per_corr", "gmres_rel_per_corr",
                  "backtrack_per_corr", "predictor", "guard", "guard_detail", "fail", "loop", "fail_corr", "n_f",
                  "wall_s", "tight", "t"):
            assert k in r, (k, sorted(r))
        assert r["fail"].startswith("no convergence in 3 corrections")
        assert r["modes"][-1] == "cap_reached" and len(r["modes"]) == 4
        assert r["n_f"] > 0 and r["wall_s"] > 0.0
    # the record answers the round-1 question: did the Newton fallback fire on a failing functional step?
    fb = [r for r in fa if r["loop"] == "corrections" and "newton" in r["modes"]]
    assert fb and fb[0]["n_switch"] == 1 and fb[0]["switch_at"] == [3], fb[:1]
    k = fb[0]["modes"].index("newton")
    assert fb[0]["krylov_per_corr"][k] > 0 and fb[0]["gmres_rel_per_corr"][k] <= 1e-9
    assert fb[0]["rho"][k] > R3.PICARD_RATE
    # a tight-Newton failure carries the backtracking outcome and the guard numbers
    mk = lambda: B1.Cond1D(M=16, kind="heater")                          # noqa: E731
    u, recs, info, ex = _march(R3, mk, 0.3, 2, "half2", {})
    fa = [r for r in recs if r.get("status") == "failed_attempt"]
    assert len(fa) == 1 and fa[0]["loop"] == "newton(tight)" and fa[0]["tight"]
    assert fa[0]["predictor"] == "hermite" and fa[0]["guard_detail"]["hermite_dist"] is not None
    assert all(b in ("accepted_full", "accepted_lam", "converged_full_step") for b in fa[0]["backtrack_per_corr"][:-1])
    # GMRES stagnation: the failing correction keeps its Krylov count and final relative residual
    u, recs, info, ex = _march(R3, mk, 0.3, 2, "half2", {"gmres_max": 3})
    fa = [r for r in recs if r.get("status") == "failed_attempt"]
    st = [r for r in fa if r["fail"].startswith("gmres stagnation")]
    assert st and st[0]["fail_corr"]["gmres_its"] == 3 and st[0]["fail_corr"]["gmres_rel"] > R3.GMRES_STAG
    # a failing start keeps its converged sub-steps as discarded_substep, in order, before the failing solve
    with cap(2):
        u, recs, info, ex = _march(R3, lambda: B1.Cond1D(M=16, kind="hotspot"), 0.1, 4, "ramp4", {})
    assert ex == "no convergence in 2 corrections"                     # failed_step: 4 halvings, then raised
    assert recs[-1]["status"] == "failed_attempt" and recs[-1]["start_rule"] == "ramp4"
    assert recs[-1]["start_part"] == "one-step ramp step 5 of 5 (size dt/2)"
    assert [r["status"] for r in recs[-5:]] == ["discarded_substep"] * 4 + ["failed_attempt"]
    assert [r["dt"] for r in recs[-5:-1]] == [recs[-1]["dt"] / 8, recs[-1]["dt"] / 8, recs[-1]["dt"] / 4,
                                              recs[-1]["dt"] / 2]


# ------------------------------------------------------------------------------------------------ machine check (static)
def _calls(node, attr):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == attr]


def test_static_every_failure_path_records():
    src = open(os.path.join(HERE, "x4_rhem2_v3.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RHEM2"][0]
    meth = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    # 1. StepFail is constructed ONLY inside RHEM2._fail (and re-raised bare elsewhere)
    ctor = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "StepFail"]
    in_fail = [n for n in ast.walk(meth["_fail"]) if n in ctor]
    assert len(ctor) == 1 and len(in_fail) == 1, "StepFail(...) outside RHEM2._fail: that path would leave no record"
    # 2. every raise in the correction loops goes through self._fail
    for name in ("newton", "corrections"):
        for r in [n for n in ast.walk(meth[name]) if isinstance(n, ast.Raise)]:
            ok = (isinstance(r.exc, ast.Call) and isinstance(r.exc.func, ast.Attribute) and r.exc.func.attr == "_fail")
            assert ok, (name, r.lineno)
    # 3. every newton / corrections call in step / start is inside try / except StepFail -> _attempt_record + raise
    for name in ("step", "start"):
        m = meth[name]
        calls = _calls(m, "newton") + _calls(m, "corrections")
        assert calls, name
        tries = [n for n in ast.walk(m) if isinstance(n, ast.Try)]
        for c in calls:
            cov = None
            for t in tries:
                if any(c is x for s in t.body for x in ast.walk(s)):
                    cov = t
            assert cov is not None, (name, c.lineno, "correction call outside try")
            hs = [h for h in cov.handlers if isinstance(h.type, ast.Name) and h.type.id == "StepFail"]
            assert hs, (name, c.lineno)
            h = hs[0]
            assert _calls(h, "_attempt_record"), (name, "handler does not build the record")
            assert isinstance(h.body[-1], ast.Raise) and h.body[-1].exc is None, (name, "handler must re-raise")
    # 4. start_rule adds the discarded sub-steps and re-raises; march keeps ex.records
    sr = meth["start_rule"]
    hs = [h for t in ast.walk(sr) if isinstance(t, ast.Try) for h in t.handlers]
    assert hs and isinstance(hs[0].body[-1], ast.Raise) and "discarded_substep" in ast.unparse(hs[0])
    mr = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "march"][0]
    hs = [h for t in ast.walk(mr) if isinstance(t, ast.Try) for h in t.handlers]
    assert any("ex.records" in ast.unparse(h) for h in hs), "march drops the attempt records"
    # 5. the adapter's StepFail handler writes, keeps and logs every attempt record (v2: prob.take() and nothing else)
    asrc = open(os.path.join(HERE, "x4_re31_v3.py"), encoding="utf-8").read()
    atree = ast.parse(asrc)
    run = [n for n in atree.body if isinstance(n, ast.FunctionDef) and n.name == "run"][0]
    hs = [h for t in ast.walk(run) if isinstance(t, ast.Try) for h in t.handlers
          if "StepFail" in ast.unparse(h.type)]
    assert len(hs) == 1
    txt = ast.unparse(hs[0])
    for need in ("ex.records", "write_step", "steps.append", "failed_attempt", "FAILED ATTEMPT"):
        assert need in txt, need
    assert "round(" not in ast.unparse(run).replace("abs(c - round(c))", ""), "c must come from step counts"


# ------------------------------------------------------------------------------------------------ adapter harness
@contextmanager
def fake_jax():
    """`import jax.numpy as jnp` inside run() resolves to numpy (float64 assert only); removed afterwards."""
    old = {k: sys.modules.get(k) for k in ("jax", "jax.numpy")}
    jx = types.ModuleType("jax")
    jx.numpy = np
    sys.modules["jax"], sys.modules["jax.numpy"] = jx, np
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class FakeR31:
    """The runner surface run() uses.  ref_path mirrors e31_run_x4r2.ref_path (|c - round(c)| <= 1e-9, then a file per
    integer unit); a reference 'exists' at every integer unit that is a multiple of ref_every."""

    class Z:
        class S6:
            class Norm:
                def __init__(self, u):
                    self.w = np.ones_like(u)

    def __init__(self, mkprob, h, t0, nint, hot=(), ref_every=1):
        self.mkprob, self.h, self.t0, self.nint, self.HOT_CASES = mkprob, h, t0, nint, hot
        self.ref_every = ref_every
        self.writes, self.states, self.logs, self._ref = {}, {}, [], {}

    def make_smax(self, cx):
        return lambda u: 1.0

    def n_intervals(self, case, M, kind, mode):
        return self.nint

    def ref_path(self, case, c):
        if c is None or abs(c - round(c)) > 1e-9:
            return None
        k = int(round(c))
        return k if k % self.ref_every == 0 else None

    def _uref(self, k):
        if k not in self._ref:
            p = self.mkprob()
            sol = solve_ivp(lambda t, u: p.f(u, t), (self.t0, self.t0 + k * self.h), p.u0(), method="Radau",
                            rtol=1e-10, atol=1e-12, jac=lambda t, u: p.Jmat(u).toarray())
            self._ref[k] = sol.y[:, -1].copy()
        return self._ref[k]

    def err_at(self, case, c, u):
        k = self.ref_path(case, c)
        if k is None:
            return None
        ur = self._uref(k)
        return float(np.linalg.norm(u - ur) / np.linalg.norm(ur))

    def save_state(self, eid, c, u):
        key = ("%g" % c).replace(".", "p")
        self.states[key] = np.array(u, copy=True)
        return key

    def write_step(self, eid, tag, rec):
        self.writes[tag] = rec

    def log(self, s):
        self.logs.append(s)

    def load_ref(self, case, M, shape):
        return None


def _prob_factory(mk):
    def make(R31, cx, w):
        p = mk()
        p.solves, p.n_heat_jvp_in_solves, p.hess_mode, p.hess_err = [], 0, "complex_step_1d", None
        p.take = lambda _p=p: (_p.solves, setattr(_p, "solves", []))[0]
        return p
    return make


def _run_adapter(mod, mk, case, M, nint, h, t0, hot, ref_every=1, ncap=10):
    R31 = FakeR31(mk, h, t0, nint, hot, ref_every)
    u0 = mk().u0()
    cx = types.SimpleNamespace(S=types.SimpleNamespace(h_rk3=h, u=u0, t=t0),
                               ops=types.SimpleNamespace(sc=types.SimpleNamespace(dx=[1.0])))
    old = mod.Prob3D
    mod.Prob3D = _prob_factory(mk)
    try:
        with fake_jax(), cap(ncap):
            row = mod.run(R31, cx, case, M, "base", mod.parse_opts([]), "X|%s|x%g|base" % (case, M))
    finally:
        mod.Prob3D = old
    return row, R31


def _adapters():
    import x4_re31_v2 as A2
    import x4_re31_v3 as A3
    assert A2.R is R2 and A3.R is R3
    return A2, A3


def _compare_adapter_runs(r2, F2, r3, F3):
    """Accepted trajectory bit-identical: every saved state, every error, halvings; the v3 rows add the attempts."""
    assert r2["status"] == r3["status"], (r2["status"], r3["status"])
    assert len(r2["halvings"]) == len(r3["halvings"])
    for a, b in zip(r2["halvings"], r3["halvings"]):
        for k in ("at_j", "t_last_accepted_over_unit", "reason", "dt_before"):
            assert a[k] == b[k], (k, a[k], b[k])
    assert sorted(F2.states) == sorted(F3.states)
    for k in F2.states:
        assert np.array_equal(F2.states[k], F3.states[k]), k
    acc3 = [s for s in r3["steps"] if s["status"] not in R3.FAILED_STATUSES]
    assert len(acc3) == len(r2["steps"])
    for s2, s3 in zip(r2["steps"], acc3):
        for k, v in s2.items():
            if k in ("wall_s", "solves_summary", "c", "err", "cost_C_measured"):
                continue
            same(v, s3[k], "step %s.%s" % (s2["j"], k))
        assert s2["j"] == s3["j"] and s2["t"] == s3["t"]
        if s2["err"] is not None:                                      # every v2 error, bit for bit
            assert s3["err"] == s2["err"], (s2["j"], s2["err"], s3["err"])
    for k in ("n_f", "n_J", "n_S", "n_krylov", "n_corr", "n_switch"):
        assert r2["totals"][k] == r3["totals"][k], k                   # totals stay accepted-only
    return acc3


def test_adapter_bit_identity_and_c_rounding():
    """H1_128-like: half2, M = 450, 20 intervals, h and t0 of round 1.  States and errors bit-identical; the
    window-end error that v2 drops (c = 8999.999999999) is scored by v3 (c = 9000) from the same state."""
    A2, A3 = _adapters()
    mk = lambda: B1.Cond1D(M=16, kind="heater")                          # noqa: E731
    r2, F2 = _run_adapter(A2, mk, "H1_128", 450, 20, H1["h"], H1["t0"], ())
    r3, F3 = _run_adapter(A3, mk, "H1_128", 450, 20, H1["h"], H1["t0"], ())
    acc3 = _compare_adapter_runs(r2, F2, r3, F3)
    assert r2["status"] == "ok" and not r2["halvings"]
    end2, end3 = r2["steps"][-1], acc3[-1]
    assert end2["c"] == 8999.999999999 and end2["err"] is None          # the v2 defect, reproduced
    assert r2["final_err"] is None and r2["final_err_label"] == "not reached"
    assert end3["c"] == 9000 and isinstance(end3["c"], int) and end3["err_status"] == "scored"
    assert r3["final_err"] == end3["err"] and r3["final_err_label"] == "at the window end"
    assert end3["err"] == F3.err_at("H1_128", 9000, F2.states["9000"])  # same state, now scored
    lost = [s3 for s2, s3 in zip(r2["steps"], acc3) if s2["err"] is None and s3["err"] is not None]
    assert [s["c"] for s in lost] == [9000], lost                       # the only change: the recovered checkpoint
    assert all(isinstance(s["c"], int) for s in acc3 if s["c_exact"].find("/") < 0)
    assert r3["n_failed_attempts"] == 0 and r3["totals_failed_attempts"]["n_f"] == 0


def test_adapter_halving_bit_identity_and_records():
    """Hot-bump path (ramp4) with a natural tight-step failure and a halving, then a forced-cap run with several:
    accepted trajectory bit-identical to v2; every failure has its failed_attempt record (row, step file, log)."""
    A2, A3 = _adapters()
    mk = lambda: B1.Cond1D(M=16, kind="heater")                          # noqa: E731
    for ncap, ref_every in ((10, 150), (3, 75)):
        r2, F2 = _run_adapter(A2, mk, "HOT_64", 150, 2, 1e-3, 0.0, ("HOT_64",), ref_every, ncap)
        r3, F3 = _run_adapter(A3, mk, "HOT_64", 150, 2, 1e-3, 0.0, ("HOT_64",), ref_every, ncap)
        _compare_adapter_runs(r2, F2, r3, F3)
        assert r2["halvings"], "the harness must exercise the failure path"
        fa = [s for s in r3["steps"] if s["status"] == "failed_attempt"]
        assert len(fa) == len(r3["halvings"]) == r3["n_failed_attempts"]
        for s, hv in zip(fa, r3["halvings"]):
            for k in REQUIRED:
                assert k in s, (k, sorted(s))
            assert s["fail"] == hv["reason"]
            assert hv["failed_attempt_records"][-1] in F3.writes
            assert F3.writes[hv["failed_attempt_records"][-1]]["status"] == "failed_attempt"
            assert s["err"] is None and s["err_status"] == "no_state"
            assert s["n_f"] > 0 and s["wall_s"] > 0.0
        assert sum("FAILED ATTEMPT" in ln for ln in F3.logs) == len(fa)
        tf, ta, tt = r3["totals_failed_attempts"], r3["totals_all_attempts"], r3["totals"]
        assert tf["n_f"] > 0 and ta["n_f"] == tt["n_f"] + tf["n_f"]
        assert r3["final_err_label"] in ("at the window end", "window end reached, no reference at this unit")


def test_c_from_step_counts_unit():
    import x4_re31_v3 as A3
    from fractions import Fraction
    assert A3.c_value(Fraction(9000)) == 9000 and isinstance(A3.c_value(Fraction(9000)), int)
    assert A3.c_value(Fraction(405, 2)) == 202.5                     # weak heater 540x last valid unit
    assert A3.c_value(Fraction(2450, 16)) == 153.125                 # ramp4 first sub-step at 2450x
    c = A3.c_value(Fraction(450) * 20)
    assert abs(c - round(c)) <= 1e-9                                  # the runner's ref_path test


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            f()
            print("PASS", n)
