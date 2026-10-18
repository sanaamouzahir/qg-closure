"""Bit-identity of OUR SCHEME (integrators/scheme) against the production code, laptop CPU, no jax.

    python -B -I integrators/tests/test_scheme_identity_1d.py        (or pytest)

References (imported read-only from experiments/X4_hem_novelty/scheme/code, sha256 asserted, tests/_refs.py):
  x4_rhem2_v2 (PRIMARY: the step of the production results), x4_rhem2_v3 (the spec's named runner's step),
  x4_re31_v2.run / x4_re31_v3.run (the 3-D production drivers, run with the 1-D problem and the fake runner of
  X4's own test_x4r2_v3_attempts.py, also imported read-only).
Problems: the X4 1-D benchmark problems (heater, hot spot: x4_rbench1d.Cond1D; Burgers: x4_rbench1d_v2.Burgers1D),
small grids (M = 16 / 32), float64.

  test_step_identity       package rhem2.march vs v2.march and v3.march: starts half2 / ramp4 / ramp4ts / onestep,
                           every ablation switch, natural halvings, Newton fallback, forced failures (correction cap,
                           GMRES cap), failed_step: final states bit-equal (np.array_equal AND equal bytes), every
                           accepted record equal on every key (v2: every v2 key) except wall_s, same fail markers;
                           package records == v3 records on every key (attempt records included) except wall_s
  test_driver_identity     package scheme.march.march vs x4_re31_v2.run and x4_re31_v3.run: every saved state
                           bit-equal, per-step counters (n_f, n_J, n_H, n_L, n_S, n_krylov, n_corr, functional /
                           Newton corrections, switches, rho, Krylov per correction, V-cycles per solve, e_est), same
                           halvings
  test_mutation_detected   a one-ulp change of one package weight must break the identity (the test is not vacuous)
  test_body_verbatim       the package step module below its coefficient loader is byte-identical to x4_rhem2_v3.py
"""
import math
import os
import sys
from contextlib import contextmanager

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _refs  # noqa: E402

R2, R3, A2, A3, B1, BV = _refs.refs()
P, PM, PA = _refs.package()
import test_x4r2_v3_attempts as XT  # noqa: E402  (X4's own test module: FakeR31, fake_jax, _prob_factory; read-only)

assert os.path.dirname(os.path.abspath(XT.__file__)) == _refs.X4C


@contextmanager
def cap(n):
    """Correction cap n in every module (module global read at call time)."""
    old = (R2.NEWTON_MAX, R3.NEWTON_MAX, P.NEWTON_MAX)
    R2.NEWTON_MAX = R3.NEWTON_MAX = P.NEWTON_MAX = n
    try:
        yield
    finally:
        R2.NEWTON_MAX, R3.NEWTON_MAX, P.NEWTON_MAX = old


def same(a, b, path="", skip=("wall_s",)):
    """a == b recursively; arrays bitwise (np.array_equal and identical bytes); floats exact; NaN == NaN."""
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
        assert bitequal(a, b), path
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    else:
        assert a == b and type(a) is type(b), (path, a, b)


def bitequal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b) and a.tobytes() == b.tobytes()


def _march(R, mk, T, N, start, kw):
    p = mk()
    s = R.RHEM2(p, **kw)
    try:
        S, recs, info = R.march(s, p.u0(), 0.0, T, N, start=start)
        return S["u"], recs, info, None
    except R.StepFail as ex:
        return None, getattr(ex, "records", None), None, str(ex)


heater = lambda: B1.Cond1D(M=16, kind="heater")                          # noqa: E731
hotspot = lambda: B1.Cond1D(M=16, kind="hotspot")                        # noqa: E731
burgers = lambda: BV.Burgers1D(M=32, k0=0.02, case="smooth")             # noqa: E731


def heater_mg():
    p, _, _ = BV.make_prob("heater", mg=True)
    return p


STEP_CASES = [  # (label, problem, T, N, start, scheme kwargs, correction cap)
    ("heater N2 half2 (natural halving)", heater, 0.3, 2, "half2", {}, 10),
    ("heater N4 ramp4", heater, 0.3, 4, "ramp4", {}, 10),
    ("heater N4 ramp4ts", heater, 0.3, 4, "ramp4ts", {}, 10),
    ("heater N8 onestep", heater, 0.3, 8, "onestep", {}, 10),
    ("heater N16 half2", heater, 0.3, 16, "half2", {}, 10),
    ("hotspot N6 ramp4", hotspot, 0.1, 6, "ramp4", {}, 10),
    ("hotspot N8 half2 nopred", hotspot, 0.1, 8, "half2", {"nopred": True}, 10),
    ("heater N8 nohess", heater, 0.3, 8, "half2", {"nohess": True}, 10),
    ("heater N8 embnd", heater, 0.3, 8, "half2", {"embnd": True}, 10),
    ("heater N8 gstop", heater, 0.3, 8, "half2", {"gstop": True}, 10),
    ("heater N8 newtonk", heater, 0.3, 8, "half2", {"newtonk": True}, 10),
    ("heater N8 polewise", heater, 0.3, 8, "half2", {"polewise": True}, 10),
    ("heater MG N8 tcyc4", heater_mg, 0.3, 8, "half2", {"tcyc": 4}, 10),
    ("heater MG N8 (multigrid solves, V-cycle counts)", heater_mg, 0.3, 8, "half2", {}, 10),
    ("Burgers N8 (Newton fallback fires)", burgers, 1.0, 8, "half2", {"gmres_max": 40}, 10),
    ("Burgers N8 cap 3 (functional fails after fallback)", burgers, 1.0, 8, "half2", {"gmres_max": 40}, 3),
    ("heater N4 cap 3 (start + tight fail)", heater, 0.3, 4, "half2", {}, 3),
    ("heater N4 ramp4 cap 2 (4 halvings, failed ramp sub-steps)", heater, 0.3, 4, "ramp4", {}, 2),
    ("hotspot N4 ramp4 cap 2 (failed_step)", hotspot, 0.1, 4, "ramp4", {}, 2),
    ("heater N2 GMRES cap 3 (stagnation)", heater, 0.3, 2, "half2", {"gmres_max": 3}, 10),
]


def _compare_step(label, mk, T, N, start, kw, nc):
    with cap(nc):
        u2, rec2, info2, ex2 = _march(R2, mk, T, N, start, kw)
        u3, rec3, info3, ex3 = _march(R3, mk, T, N, start, kw)
        up, recp, infop, exp_ = _march(P, mk, T, N, start, kw)
    assert ex2 == ex3 == exp_, (label, ex2, ex3, exp_)
    if u2 is None:
        assert u3 is None and up is None, label
    else:
        assert bitequal(u2, up) and bitequal(u3, up), label
        assert info2 == info3 == infop, (label, info2, infop)
    # package == v3 on every key of every record (attempt records included), wall_s excepted
    assert recp is not None and rec3 is not None and len(recp) == len(rec3), label
    for x, y in zip(rec3, recp):
        same(x, y, label + " [v3 vs package]")
    # package == v2 on every v2 key of every accepted record, and the same fail markers
    nfail = 0
    if rec2 is not None:
        a2 = [r for r in rec2 if "fail" not in r]
        ap = [r for r in recp if r.get("status") not in P.FAILED_STATUSES and "fail" not in r]
        assert len(a2) == len(ap), (label, len(a2), len(ap))
        for x, y in zip(a2, ap):
            same(x, y, label + " [v2 vs package]")
        f2 = [r for r in rec2 if "fail" in r and "status" not in r]
        fp = [r for r in recp if "fail" in r and "status" not in r]
        assert f2 == fp, label
        nfail = len(fp)
    return {"label": label, "final_equal": u2 is not None, "n_records": len(recp), "n_fail_markers": nfail,
            "raised": ex2,
            "n_f": sum(r.get("n_f", 0) for r in recp if r.get("status") not in P.FAILED_STATUSES and "fail" not in r),
            "n_steps": sum(1 for r in recp if r.get("kind") == "two_step" and r.get("status") == "accepted")}


def test_step_identity(report=None):
    out = [_compare_step(*c) for c in STEP_CASES]
    assert sum(o["n_fail_markers"] for o in out) >= 10, "the failure paths must be exercised"
    assert any(o["raised"] for o in out), "a failed_step must be exercised"
    if report is not None:
        report.extend(out)
    return out


# ------------------------------------------------------------------------------------------------ driver identity
SLIMK = ("j", "t", "dt", "start", "start_part", "guard", "tight", "e_est", "n_corr_step", "krylov_per_corr", "modes",
         "rho", "stop", "crate_p", "crate_n", "n_f", "n_J", "n_H", "n_L", "n_S", "n_S_real", "n_S_cplx", "n_actions",
         "n_krylov", "n_corr", "n_corr_func", "n_corr_newton", "n_switch", "n_rho", "cost_C", "vcycles",
         "vcycles_total", "vcycles_max", "status", "kind", "fail", "loop", "predictor", "G_per_corr",
         "gmres_rel_per_corr", "backtrack_per_corr", "switch_at")


def _run_ref(mod, mk, case, M, nint, h, t0, hot, opts, ncap):
    R31 = XT.FakeR31(mk, h, t0, nint, hot, 1)
    u0 = mk().u0()
    import types
    cx = types.SimpleNamespace(S=types.SimpleNamespace(h_rk3=h, u=u0, t=t0),
                               ops=types.SimpleNamespace(sc=types.SimpleNamespace(dx=[1.0])))
    old = mod.Prob3D
    mod.Prob3D = XT._prob_factory(mk)
    R31.err_at = lambda case_, c, u: None                 # errors are not numerics: not compared, no Radau runs
    R31.ref_path = lambda case_, c: None
    try:
        with XT.fake_jax(), cap(ncap):
            row = mod.run(R31, cx, case, M, "base", mod.parse_opts(list(opts)), "X|%s|x%g|base" % (case, M))
    finally:
        mod.Prob3D = old
    return row, R31


def _run_pkg(mk, case, M, nint, h, t0, hot, opts, ncap):
    cfg = A3.parse_opts(list(opts))                       # the production option parser (read-only reference)
    p = XT._prob_factory(mk)(None, None, None)
    switches = {k: cfg[k] for k in ("nohess", "polewise", "tcyc", "nopred", "embnd", "gstop", "newtonk")}
    sch = PA.build(p, switches)
    rule = cfg["start"] or ("ramp4" if case in hot else "half2")
    dt = M * h
    t_end = t0 + nint * M * h
    states, accepted = [], []

    def on_step(S, rec, u_prev):
        states.append(np.array(S["u"], copy=True))
    with cap(ncap):
        res = PM.march(sch, p.u0(), t0, dt, t_end, start=rule, on_step=on_step)
    for r in res["records"]:
        if "fail" in r and "status" not in r:
            continue
        accepted.append(r)
    return res, states, accepted


DRIVER_CASES = [  # (label, problem, case, M, nint, h, t0, hot cases, options, cap)
    ("H1_128-like half2 x450 n20", heater, "H1_128", 450, 20, XT.H1["h"], XT.H1["t0"], (), (), 10),
    ("HOT-like ramp4 x150 n2 (natural halving)", heater, "HOT_64", 150, 2, 1e-3, 0.0, ("HOT_64",), (), 10),
    ("HOT-like ramp4 x150 n2 cap 3 (several halvings)", heater, "HOT_64", 150, 2, 1e-3, 0.0, ("HOT_64",), (), 3),
    ("hot spot ramp4 x40 n5 +nohess", hotspot, "HOT_64", 40, 5, 5e-4, 0.0, ("HOT_64",), ("nohess",), 10),
    ("heater half2 x100 n6 +nopred+embnd+allst", heater, "Q1a_128", 100, 6, 1e-3, 0.0, (), ("nopred", "embnd", "allst"),
     10),
    ("H1_128-like half2 x450 n20 +allst (every state)", heater, "H1_128", 450, 20, XT.H1["h"], XT.H1["t0"], (),
     ("allst",), 10),
    ("heater ramp4ts x100 n4 +allst", heater, "Q1a_128", 100, 4, 1e-3, 0.0, (), ("ramp4ts", "allst"), 10),
]


def _compare_driver(label, mk, case, M, nint, h, t0, hot, opts, ncap):
    res, states, accp = _run_pkg(mk, case, M, nint, h, t0, hot, opts, ncap)
    out = {"label": label}
    for tag, mod in (("v2", A2), ("v3", A3)):
        row, F = _run_ref(mod, mk, case, M, nint, h, t0, hot, opts, ncap)
        ref_states = list(F.states.values())
        saved_every = bool(A3.parse_opts(list(opts))["allst"] or case in hot)
        mine = states if saved_every else states[-1:]
        assert len(ref_states) == len(mine), (label, tag, len(ref_states), len(mine))
        for i, (a, b) in enumerate(zip(ref_states, mine)):
            assert bitequal(a, b), (label, tag, "state", i)
        racc = [s for s in row["steps"] if s.get("status") not in P.FAILED_STATUSES]
        pacc = [r for r in accp if r.get("status") not in P.FAILED_STATUSES]
        assert len(racc) == len(pacc), (label, tag, len(racc), len(pacc))
        for a, b in zip(racc, pacc):
            for k in SLIMK:
                if k in ("j", "fail", "loop", "status", "kind", "predictor", "G_per_corr", "gmres_rel_per_corr",
                         "backtrack_per_corr", "switch_at") and tag == "v2":
                    continue                          # v2 slim records do not carry the v3 bookkeeping keys
                if k == "j":
                    continue                          # the step index is driver bookkeeping, not scheme output
                same(a.get(k), b.get(k), "%s %s %s" % (label, tag, k))
        if tag == "v3":                               # the failed attempts: same order, same counters
            rf = [s for s in row["steps"] if s.get("status") in P.FAILED_STATUSES]
            pf = [r for r in accp if r.get("status") in P.FAILED_STATUSES]
            assert len(rf) == len(pf), (label, len(rf), len(pf))
            for a, b in zip(rf, pf):
                for k in ("status", "kind", "dt", "t", "fail", "loop", "modes", "rho", "n_f", "n_J", "n_S",
                          "n_krylov", "n_switch", "G_per_corr", "krylov_per_corr"):
                    same(a.get(k), b.get(k), "%s failed %s" % (label, k))
        assert len(row["halvings"]) == len(res["halvings"]), (label, tag)
        for a, b in zip(row["halvings"], res["halvings"]):
            assert a["reason"] == b["reason"] and a["dt_before"] == b["dt_before"], (label, tag, a, b)
        st = {"ok": "ok", "ok_halved": "ok_halved", "failed_step": "failed_step"}[row["status"]]
        assert st == res["status"], (label, tag, row["status"], res["status"])
        for k in ("n_f", "n_J", "n_S", "n_krylov", "n_corr", "n_switch"):
            tot = sum((r.get(k) or 0) for r in pacc)
            assert row["totals"][k] == tot, (label, tag, k, row["totals"][k], tot)
        out[tag] = {"states": len(mine), "accepted": len(pacc), "halvings": len(row["halvings"]),
                    "status": row["status"], "n_f": row["totals"]["n_f"], "n_krylov": row["totals"]["n_krylov"]}
    return out


def test_driver_identity(report=None):
    out = [_compare_driver(*c) for c in DRIVER_CASES]
    assert any(o["v3"]["halvings"] for o in out), "the restart path must be exercised"
    if report is not None:
        report.extend(out)
    return out


# ------------------------------------------------------------------------------------------------ the test is not vacuous
def test_mutation_detected():
    old = P.C["EW0"][0]
    P.C["EW0"][0] = float(np.nextafter(old, 1.0))
    try:
        u2, _, _, _ = _march(R2, heater, 0.3, 8, "half2", {})
        up, _, _, _ = _march(P, heater, 0.3, 8, "half2", {})
        assert u2 is not None and up is not None
        assert not bitequal(u2, up), "a one-ulp weight change was NOT detected: the identity check is vacuous"
    finally:
        P.C["EW0"][0] = old
    up, _, _, _ = _march(P, heater, 0.3, 8, "half2", {})
    assert bitequal(u2, up)


def test_body_verbatim():
    src = open(os.path.join(_refs.X4C, "x4_rhem2_v3.py"), encoding="utf-8").read().split("\n")
    pkg = open(P.__file__, encoding="utf-8").read().split("\n")
    i = src.index("C = {k: [float(x) for x in v] for k, v in EX.items()}")
    j = pkg.index("C = {k: [float(x) for x in v] for k, v in EX.items()}")
    assert src[i:] == pkg[j:], "the package step differs from x4_rhem2_v3.py below the coefficient loader"
    assert P.EX == R2.EX == R3.EX


if __name__ == "__main__":
    import json
    rep = {}
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            r = []
            if f.__code__.co_argcount:
                f(r)
            else:
                f()
            rep[n] = r
            print("PASS", n)
    print(json.dumps(rep, indent=1, default=str)[:6000])
