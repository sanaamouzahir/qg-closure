"""Laptop tests of the Newton-Krylov option (integrators/scheme/rhem3_nk.py), numpy, no jax, through the 1-D HOI
equations of test_rhem3_id1d.Prob1D (the 3-D problem interface; dense L, exact shifted solves).

    python -B -I integrators/tests/test_rhem3_nk.py          (or pytest; HOI_ROOT as in test_rhem3_id1d)

  test_off_bit_identical   inner='picard' (the default) == rhem3.RHEM3 BIT FOR BIT under the 1-D rules with the ramp
                           start: every state (np.array_equal), the counters, the ledger, the step records -- on a plain
                           cell, a cell with slow-pass L refreshes and a cell with sub-step fallbacks
  test_nk_converges        inner='nk' on Burgers-conduction: every step accepted by the NK stop (no sub-step fallback);
                           chord (J at u_n) median per-pass residual contraction <= 0.5 x the Picard rate at h = 0.1;
                           full-Newton ablation <= 0.1 x Picard at h = 0.3 (Picard ~40 passes there)
  test_same_fixed_point    one step from the same history: the tight NK continuation (recorder) and the tight Picard
                           loop (pass_tight 1e-12) reach the same u* (one L at the predictor in both)
  test_recording_inert     the march with the recorder on == the march without it, bit for bit (the data never touch
                           the numerics); the recorder received iterates, Picard increments, u* and the shadow loop
  test_nkstop_clauses      the E1 / guard / stall2g / fail-safe clause order on scripted residual sequences
  test_gcro_kept_space     GCRO(10) solves a nonsymmetric system; a second right side starts from the kept space
"""
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SIROOT = os.path.dirname(os.path.dirname(HERE))
for _d in (SIROOT, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import test_rhem3_id1d as ID  # noqa: E402

SMOOTH = dict(M=32, case="smooth", mean=1.4, amp=0.45, kappa0=0.15, n_exp=3.0)
STEEP = dict(M=32, case="steep", mean=1.15, amp=0.85, steep=2.8, kappa0=0.25, n_exp=1.0)


def _eq(kw):
    H3, DE, FAM, as_dense = ID._hoi()
    return FAM["F3"](**kw), as_dense


def _march(cls, eq, as_dense, h, k, **kw):
    sch = cls(ID.Prob1D(eq, as_dense), rules="1d", **kw)
    S, _ = sch.start_ramp1d(np.array(eq.u0()), 0.0, h)
    us, recs = [], []
    for _ in range(k):
        S, rec = sch.step(S, h)
        us.append(np.array(S["u"]))
        recs.append(rec)
    return us, recs, sch


def _strip(rec):
    return {k: v for k, v in rec.items() if k not in ("wall_s",)}


def test_off_bit_identical():
    from integrators.scheme import rhem3 as R3, rhem3_nk as NK
    for kw, h, k in ((SMOOTH, 0.04, 6), (SMOOTH, 0.3, 6), (STEEP, 0.3, 6)):
        eq, ad = _eq(kw)
        ua, ra, sa = _march(R3.RHEM3, eq, ad, h, k)
        ub, rb, sb = _march(NK.RHEM3NK, eq, ad, h, k)
        assert all(np.array_equal(a, b) for a, b in zip(ua, ub)), ("states differ", kw, h)
        assert sa.cnt.d == sb.cnt.d, ("counters differ", kw, h)
        assert sa.led.counts == sb.led.counts, ("ledger differs", kw, h)
        assert repr([_strip(r) for r in ra]) == repr([_strip(r) for r in rb]), ("records differ", kw, h)
        print("off: h=%g %s  states/counters/ledger/records bit-identical over %d steps (subfb %d, refreshes %d)"
              % (h, kw["case"], k, sa.cnt.d["n_subfb"], sa.cnt.d["n_Lrefresh"]))


def _picard_rates(recs):
    out = []
    for r in recs:
        for x in r.get("rates") or []:
            if x is not None and x < 1.0:
                out.append(x)
    return out


def _nk_vs_picard(h, k, **kw):
    from integrators.scheme import rhem3 as R3, rhem3_nk as NK
    eq, ad = _eq(SMOOTH)
    _, rp, sp = _march(R3.RHEM3, eq, ad, h, k)
    _, rn, sn = _march(NK.RHEM3NK, eq, ad, h, k, inner="nk", nk_pc="exact", **kw)
    contr = [c for s in sn.nk_steps for c in s["contraction"][1:] if c is not None]
    pr = [x for r in rp[1:] for x in (r.get("rates") or [])[1:] if x is not None]
    mN, mP = float(np.median(contr)), float(np.median(pr))
    print("NK h=%g %s: passes/step %s, vectors/pass %s, clauses %s; median NK residual contraction %.2e vs median "
          "Picard rate %.2e (Picard passes/step %s)" % (h, kw or "chord at u_n", [s["npass"] for s in sn.nk_steps],
                                                        [s["vectors_per_pass"] for s in sn.nk_steps],
                                                        sorted(set(s["clause"] for s in sn.nk_steps)), mN, mP,
                                                        [r.get("npass") for r in rp]))
    assert sn.cnt.d["n_subfb"] == 0, ("NK steps fell back to sub-steps", sn.cnt.d["n_subfb"])
    assert all(s["status"] == "ok" for s in sn.nk_steps), [s["clause"] for s in sn.nk_steps]
    return mN, mP


def test_nk_converges():
    """the 1-D Burgers-conduction step changes u a lot (a chord at u_n is a rough Jacobian there; the 3-D flows' chord
    contracted 0.003-0.04 in the old runs): chord at h = 0.1 contracts < 0.5 x Picard; the full-Newton ablation
    (J at the iterate + Hessian) at h = 0.3, where Picard needs ~40 passes, contracts < 0.1 x Picard (quadratic)"""
    mN, mP = _nk_vs_picard(0.1, 5)
    assert mN <= 0.5 * mP, ("chord NK does not contract faster than Picard", mN, mP)
    mN, mP = _nk_vs_picard(0.3, 5, nk_J="iterate", nk_hess=True)
    assert mN <= 0.1 * mP, ("full Newton does not contract much faster than Picard", mN, mP)
    from integrators.scheme import rhem3_nk as NK                # the cheap-preconditioner path runs as well
    eq, ad = _eq(SMOOTH)
    _, _, sc = _march(NK.RHEM3NK, eq, ad, 0.1, 3, inner="nk")
    assert all(s["status"] == "ok" for s in sc.nk_steps)


class Rec:
    def __init__(self):
        self.it, self.tight, self.sh, self.acc = [], [], [], []

    def nk_iterate(self, k, u, d, g, dup):
        self.it.append((k, np.array(u), np.array(d), g, np.array(dup)))

    def nk_accepted(self, u, g, dup):
        self.acc.append((np.array(u), g, np.array(dup)))

    def nk_tight(self, u, res, hist):
        self.tight.append((np.array(u), res, hist))

    def shadow(self, k, u, dup, nd):
        self.sh.append((k, np.array(u), np.array(dup), nd))


def test_same_fixed_point(h=0.1):
    from integrators.scheme import rhem3 as R3, rhem3_nk as NK
    eq, ad = _eq(SMOOTH)
    hist = ID._history(eq, h)
    (t0, u0), (t1, u1), (t2, u2) = hist
    rec = Rec()
    sn = NK.RHEM3NK(ID.Prob1D(eq, ad), rules="1d", inner="nk", nk_pc="exact", nk_recorder=rec)
    S, _ = sn.exact_history(u0, u1, u2, t0, h)
    sn.step(S, h)
    pp = []
    sp = R3.RHEM3(ID.Prob1D(eq, ad), rules="1d", L_at="pred", pass_tight=1e-12, record_passes=pp)   # same L policy
    S, _ = sp.exact_history(u0, u1, u2, t0, h)
    S2, r2 = sp.step(S, h)
    ust_nk, res, th = rec.tight[0]
    d = float(np.linalg.norm(ust_nk - np.array(S2["u"])) / np.linalg.norm(ust_nk))
    print("same fixed point: |u*_NK - u*_Picard| / |u*| = %.2e (NK tight res %.1e in %d passes; Picard %d passes, "
          "tight res %.1e)" % (d, res, len(th), r2["npass"], pp[0]["ustar_res"] if pp else float("nan")))
    assert d <= 1e-10, d


def test_recording_inert(h=0.1, k=4):
    from integrators.scheme import rhem3_nk as NK
    eq, ad = _eq(SMOOTH)
    ua, _, sa = _march(NK.RHEM3NK, eq, ad, h, k, inner="nk", nk_pc="exact")
    rec = Rec()
    ub, _, sb = _march(NK.RHEM3NK, eq, ad, h, k, inner="nk", nk_pc="exact", nk_recorder=rec)
    assert all(np.array_equal(a, b) for a, b in zip(ua, ub)), "recording changed the march"
    assert sa.cnt.d == sb.cnt.d, "recording leaked into the scheme counters"
    assert len(rec.it) >= 2 * k and len(rec.tight) == k and len(rec.sh) >= k and len(rec.acc) == k
    # the Picard increment at an NK iterate equals G's own -G(u) at that state (u_0 = u^P: the first shadow pass)
    k0 = [x for x in rec.it if x[0] == 0][0]
    s0 = [x for x in rec.sh if x[0] == 0][0]
    assert np.allclose(k0[1], s0[1], rtol=0, atol=0) and np.allclose(k0[4], s0[2], rtol=1e-12, atol=1e-14)
    print("recording inert over %d steps; %d NK iterates, %d shadow Picard passes, u* res %s; record ledger keys %d"
          % (k, len(rec.it), len(rec.sh), ["%.1e" % t[1] for t in rec.tight],
             len(sb.led.totals_by_comp().get("record", {}))))


def test_nkstop_clauses():
    from integrators.scheme.rhem3_nk import NKStop
    s = NKStop(1.0, 1e-3, 1e-3)
    assert s.update(1e-2, 1e-2) == (False, None)                 # 1 pass: E1 undefined
    assert s.update(1e-4, 1e-4)[1] == "E1"                      # rho 0.01, s_hat 1e-6 <= 1e-4, |G| 1e-4 <= 1e-3
    s = NKStop(1.0, 1e-3, 1e-3)
    s.update(1e-2, 1e-2)
    done, kind = s.update(5e-3, 1e-7)                           # E1 passes, guard fails (|G| 5e-3 > 1e-3)
    assert not done and s.refusals == 1
    s = NKStop(1.0, None, 1e-3)
    s.update(1e-4, 1.0)
    assert s.update(0.95e-4, 1.0) == (False, None)              # first stall: deferred (stall2g)
    assert s.floor is None
    assert s.update(0.94e-4, 1.0)[1] == "S0_floor_passes"       # second stall: floor 0.94e-4 <= 1e-3, |G| <= 10 floor
    s = NKStop(1.0, None, 1e-3)
    s.update(0.5, 1.0)
    s.update(0.49, 1.0)
    assert s.update(0.48, 1.0)[1] == "FAIL_floor_gt_1e-3"
    assert NKStop(1.0, None, 1e-3).update(11.0, 1.0)[1] == "FAIL_divergence_guard"
    assert NKStop(1.0, None, 1e-3).update(float("nan"), 1.0)[1] == "FAIL_divergence_guard"
    assert NKStop(1.0, None, 1e-3).update(1e-7, 1.0)[1] == "S0_rel1e-6"
    print("NKStop clauses: E1 / guard refusal / stall2g deferral / floor accept / floor fail / divergence / 1e-6 ok")


def test_gcro_kept_space():
    from integrators.scheme import rhem3_nk as NK
    rng = np.random.default_rng(0)
    n = 60
    A = np.eye(n) + 0.3 * rng.standard_normal((n, n)) / math.sqrt(n)

    class P:
        xp = np

        def dot(self, a, b):
            return float(np.dot(a, b))

        def norm(self, a):
            return float(np.linalg.norm(a))

    class S:
        p = P()

        def _V(self, *a):
            pass
    g = NK.GCRO(S(), lambda z: A @ z, lambda v: v, 10, 1e-10, 100, 200)
    kept = NK.Kept()
    b = rng.standard_normal(n)
    x, r1 = g.solve(b, kept)
    assert np.linalg.norm(A @ x - b) <= 1e-9 * np.linalg.norm(b), r1
    b2 = b + 1e-3 * rng.standard_normal(n)
    x2, r2 = g.solve(b2, kept)
    assert np.linalg.norm(A @ x2 - b2) <= 1e-9 * np.linalg.norm(b2), r2
    assert r2["new"] < r1["new"] and r2["kept_at_start"] > 0, (r1["new"], r2["new"])
    print("GCRO(10): %d vectors, then %d with the kept space (%d pairs), proj ratio %.1e"
          % (r1["new"], r2["new"], r2["kept_at_start"], r2["proj_ratio"]))


if __name__ == "__main__":
    for name in ("test_nkstop_clauses", "test_gcro_kept_space", "test_off_bit_identical", "test_nk_converges",
                 "test_same_fixed_point", "test_recording_inert"):
        try:
            globals()[name]()
            print("PASS", name)
        except ID.SkipTest as ex:
            print("SKIP", name, ex)
