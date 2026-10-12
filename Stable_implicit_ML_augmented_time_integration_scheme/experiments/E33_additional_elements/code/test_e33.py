"""E33 laptop unit tests (CPU, numpy; no jax).  Run from this folder:  python -m unittest test_e33 -v
Every arm: (i) switch off -> the base bit for bit (same objects / same decisions and logs); (ii) the switch does its one
change; (iii) composition (T8) and the identity check.  The real E31 stop-rule classes (e15 E1Rule + E25 guard + E31
stall2g) are used for T2; the step-class arms run over a numpy fake of e10_reuse.StepR's control flow; verbatim copies
(E12 StepRB, E31 divergence guard) are checked against their sources."""
import copy
import math
import os
import types
import unittest

import numpy as np

import e33_run as R33
import e33_arms as A
import e33_ledger as LG

E31 = R33.E31
F = R33.F
GB = E31.GB
EXP = R33.EXP


def install_base_rule(state="H1"):
    """The production rule chain as setup_process + run_entry build it: e15 E1Rule -> E25 guard -> stall2g."""
    GB.install(F, state, band=False)
    E31.stall2g_install()
    return F.E1Rule


class FakeSt:
    def __init__(self, e):
        self._e = e
        self.e_hist = []
        self._e1_d = []
        self._e1_forced = set()

    def s2_eest(self):
        return self._e


def drive(cls, g0, seq, e):
    """seq: [(d_k, G_k), ...] -> list of (accepted, clause), the rule's log."""
    st = FakeSt(e)
    r = cls(g0, st)
    out = []
    for d, g in seq:
        st._e1_d.append(d)
        acc, kind, _ = r.update(g)
        out.append((acc, kind))
        if acc:
            break
    return out, r


def strip_e33(log):
    return [{k: v for k, v in x.items() if not k.startswith("e33_")} for x in log]


# sequences (g0 = 1): E1 accepts at pass 3; a stall at pass 2 (stall2g defers it); a quick first pass
SEQ_E1 = [(1e-3, 1e-1), (1e-5, 1e-2), (1e-7, 1e-4), (1e-9, 1e-6)]
SEQ_STALL = [(1e-3, 1e-1), (9e-4, 0.095), (1e-5, 1e-4), (1e-7, 1e-6), (1e-9, 1e-8)]
SEQ_QUICK = [(1e-3, 5e-3), (1e-6, 1e-5), (1e-9, 1e-8)]


class TestRegistry(unittest.TestCase):
    def test_switches_default_off_and_parse(self):
        rec = A.switch_record(frozenset())
        self.assertEqual(set(rec["switches"]), set(A.ARMS))
        self.assertFalse(any(rec["switches"].values()))
        self.assertEqual(A.parse_arms("base"), frozenset())
        self.assertEqual(A.parse_arms("T2c+T3a+T4a"), frozenset({"T2c", "T3a", "T4a"}))
        self.assertEqual(A.arms_token(A.parse_arms("T4a+T2c")), "T2c+T4a")
        for bad in ("T2b+T2c", "T3a+T3b", "T4a+T4b", "T1+T2b", "T9", "T2b+T2b"):
            with self.assertRaises(ValueError):
                A.parse_arms(bad)

    def test_noop_and_na(self):
        rs = A.ramp_sizes_h
        self.assertIn("T3a", A.noop_arms({"T3a"}, "B2_64", 5, "K", "ramp", rs)[0])
        self.assertIn("T3b", A.noop_arms({"T3b"}, "TGVL_128", 10, "S", "ramp", rs)[0])
        self.assertIn("T4b", A.noop_arms({"T4b"}, "HOT_64", 200, "H", "ramp", rs)[0])
        self.assertIn("T7", A.noop_arms({"T7"}, "TGVL_128", 10, "S", "ramp", rs)[0])
        self.assertNotIn("T7", A.noop_arms({"T7"}, "TGVL_128", 120, "S", "ramp", rs)[0])
        self.assertIsNotNone(A.noop_arms({"T2b"}, "TGVL_64", 2, "S", "ramp", rs, conv=True)[1])
        self.assertIsNotNone(A.noop_arms({"T7"}, "TGVL_64", 40, "S", "hermite", rs)[1])

    def test_ramp_sizes_match_runner(self):
        for M in (10, 17, 20, 120, 450, 1000, 3000):
            for h in (8.0, 32.0):
                old = E31.H_RAMP
                try:
                    E31.H_RAMP = h
                    _, s = E31.ramp_sizes(M, float(M))
                finally:
                    E31.H_RAMP = old
                self.assertEqual([round(x, 12) for x in s], [round(x, 12) for x in A.ramp_sizes_h(M, float(M), h)])

    def test_plan(self):
        ids, sk = R33.plan("T3b")
        self.assertTrue(ids and all(R33.parse33(e)["fam"] == "H" for e in ids))
        ids, sk = R33.plan("T2c")
        self.assertFalse(any("conv" in e for e in ids))
        self.assertTrue(any("conv" in e for e, _ in sk))


class TestDrift(unittest.TestCase):
    def test_runner_names_and_install_order(self):
        out = R33.drift_check()
        self.assertTrue(out["run_entry"].startswith("ok"))

    def test_divergence_guard_verbatim(self):
        import inspect
        a = inspect.getsource(E31.stall2g_install)
        b = inspect.getsource(A.make_t2a_rule)
        k0 = "            if not _m.isfinite(g) or g > 10.0 * self.g0:"
        k1 = '                return True, "FAIL_divergence_guard", thr\n'
        blk = lambda s: s[s.index(k0):s.index(k1) + len(k1)]
        self.assertEqual(blk(a), blk(b))

    def test_rebuild_verbatim_e12(self):
        with open(os.path.join(EXP, "E12_cheap_variant_decisive", "code", "e12_gpu.py")) as fh:
            src = fh.read()
        import inspect
        mine = inspect.getsource(A.make_rebuild_class)
        k0 = "        def jfd(self, v, cat, diag=False):"
        k1 = "                R.GCRO = base\n"
        blk = lambda s: s[s.index(k0):s.index(k1, s.index(k0)) + len(k1)]
        self.assertEqual(blk(src), blk(mine))
        k0 = "        n_clear = 0"
        self.assertIn(k0 + "\n        _last = None\n", src)
        self.assertIn(k0 + "\n        _last = None\n", mine)


class TestT2Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = install_base_rule("H1")
        GB.set_case("H1")

    def setUp(self):
        GB.set_case("H1")
        A.SHADOW["on"] = False

    def test_base_chain(self):
        self.assertTrue(self.base.__dict__.get("_c1_stall2g"))
        out, _ = drive(self.base, 1.0, SEQ_E1, 1e-6)
        self.assertEqual(out[-1], (True, "E1"))

    def test_t2a(self):
        T2a = A.make_t2a_rule(self.base, {})
        for seq in (SEQ_E1, SEQ_QUICK):                         # no would-be deferral -> base bit for bit
            o1, r1 = drive(self.base, 1.0, seq, 1e-6)
            o2, r2 = drive(T2a, 1.0, seq, 1e-6)
            self.assertEqual(o1, o2)
            self.assertEqual(strip_e33(r1.log), strip_e33(r2.log))
            self.assertEqual(r2.e33_would_defer, 0)
        o1, r1 = drive(self.base, 1.0, SEQ_STALL, 1e-6)         # stall at pass 2: base defers, T2a registers the floor
        o2, r2 = drive(T2a, 1.0, SEQ_STALL, 1e-6)
        self.assertTrue(r1.log[2].get("o2_stall_deferred"))
        self.assertEqual(o2[-1], (True, "FAIL_floor_gt_1e-3"))
        self.assertEqual(len(o2), 2)
        self.assertNotEqual(o1, o2)
        self.assertEqual(r2.e33_would_defer, 1)
        o3, _ = drive(T2a, 1.0, [(1e-3, 0.5), (1e-3, 20.0)], 1e-6)   # divergence guard kept
        self.assertEqual(o3[-1], (True, "FAIL_divergence_guard"))

    def test_onepass_no_fire_is_base(self):
        for arm in ("T2b", "T2c", "T2d"):
            C = A.make_onepass_rule(self.base, arm)
            for seq, e in ((SEQ_E1, 1e-6), (SEQ_STALL, 1e-6)):
                o1, r1 = drive(self.base, 1.0, seq, e)
                o2, r2 = drive(C, 1.0, seq, e)
                self.assertEqual(o1, o2, arm)
                self.assertEqual(strip_e33(r1.log), strip_e33(r2.log), arm)
                self.assertFalse(r2.e33_fired)

    def test_onepass_fire(self):
        o, r = drive(A.make_onepass_rule(self.base, "T2b"), 1.0, SEQ_QUICK, 1e-6)
        self.assertEqual(o, [(True, "T2b_onepass_G")])
        self.assertTrue(r.e33_fired and r.log[1]["clause"] == "T2b_onepass_G")
        seq = [(1e-3, 1e-3), (1e-6, 1e-6)]                       # d2_hat = 1e-6
        o, _ = drive(A.make_onepass_rule(self.base, "T2c"), 1.0, seq, 1.5e-5)
        self.assertEqual(o[0], (True, "T2c_onepass_dhat"))      # 1e-6 <= 0.1 * 1.5e-5
        o, r = drive(A.make_onepass_rule(self.base, "T2d"), 1.0, seq, 1.5e-5)
        self.assertNotEqual(o[0][1], "T2d_onepass_dhat")        # 1e-6 > 0.05 * 1.5e-5
        self.assertAlmostEqual(r.e33_stat["d2_hat"], 1e-6)
        o, _ = drive(A.make_onepass_rule(self.base, "T2d"), 1.0, seq, 4e-5)
        self.assertEqual(o[0], (True, "T2d_onepass_dhat"))

    def test_shadow(self):
        C = A.make_onepass_rule(self.base, "T2b")
        A.SHADOW["on"] = True
        try:
            o, r = drive(C, 1.0, [(1e-3, 5e-3), (9e-4, 4e-3), (1e-9, 1e-9)], 1e-6)   # base would go on at pass 2
            o2, _ = drive(C, 1.0, SEQ_QUICK, 1e-6)              # base itself accepts at pass 2 (E1): kept
        finally:
            A.SHADOW["on"] = False
        self.assertEqual(o, [(False, None), (True, A.SHADOW_CLAUSE)])
        self.assertEqual(o2, [(False, None), (True, "E1")])
        self.assertTrue(A.shadow_selected(1) and A.shadow_selected(11) and not A.shadow_selected(5))


# ------------------------------------------------------------------------------------------------ numpy fake step
class Kept:
    def __init__(self):
        self.U, self.C, self.H1, self.H2 = [], [], [], []


class FakeGCRO:
    def __init__(self, As, Ms):
        self.As, self.Ms = As, Ms

    def solve(self, b, kept):
        self.As(b)
        self.As(0.5 * b)
        d = -0.5 * b
        return d, b + d, None, None, {"final_rel": 0.5, "new": 2, "kept_at_start": len(kept.U), "status": "ok"}


FAKER = types.SimpleNamespace(GCRO=FakeGCRO)


class FakeStep:
    """Control flow of e10_reuse.StepR.run in miniature: pass-0 residual (true or item-5 form), passes = GCRO solve
    (products via As) + true residual (2 f)."""
    def __init__(self, cx, hist, dt, cfg, vcfg):
        self.nf, self.un, self.fn = 0, hist["un"], hist["fn"]
        self.Au, self.Af, self.Aul2 = self.un, self.fn, float(np.linalg.norm(self.un))
        self.n_refresh, self.t_diag, self.cat = 0, 0.0, {}
        self.norm = types.SimpleNamespace(w=1.0)
        self.items = set(vcfg["items"])
        self.points = []

    def f(self, u):
        self.nf += 1
        return u * u - 1.0

    def fcat(self, u, cat):
        self.cat[cat] = self.cat.get(cat, 0) + 1
        return self.f(u)

    def fdiag(self, u):
        return u * u - 1.0

    def refresh_A(self, u, fu):
        self.Au, self.Af, self.Aul2 = u, fu, float(np.linalg.norm(u))
        self.n_refresh += 1
        self.points.append(np.array(u))

    def jfd(self, v, cat, diag=False):
        e = 1e-7
        fp = self.fdiag(self.un + e * v) if diag else self.fcat(self.un + e * v, cat)
        return (fp - self.fn) / e

    def Aparts(self, v, refresh=False, diag=False):
        return self.jfd(v, "prod1", diag), None, None

    def geval_cat(self, u, F):
        fu = self.f(u)
        self.f(u + 1e-7 * fu)
        return F - u, {"fu": fu}

    def geval_extrap(self, u, F, q, fh):
        fu = self.fcat(u, "res_base")
        return F - u, {"fu": fu}

    def run(self, mem=None):
        mem = mem or {}
        Fv = np.full(4, 2.0)
        u = np.full(4, 0.5)
        G, Gd = self.geval_extrap(u, Fv, None, None) if mem.get("extrap") else self.geval_cat(u, Fv)
        kept = Kept()
        kept.n0 = 0
        solver = FAKER.GCRO(lambda z: self.Aparts(z)[0], None)      # resolved at call time, as e10_reuse's GCRO
        for _ in range(3):
            d, r, _, _, rec = solver.solve(G, kept)
            kept.U.append(1)
            u = u + d
            G, Gd = self.geval_cat(u, Fv)
        return u, Gd["fu"], None, {"status": "ok"}, {}


def fake_ns():
    S8 = types.SimpleNamespace(EPS_C=1e-7)
    return types.SimpleNamespace(R=FAKER, S8=S8, f_=float, _n2=lambda v: float(np.sum(v * v)) ** 0.5, jnp=np,
                                 isfin=lambda x: bool(np.all(np.isfinite(x))))


def fake_tools(fam="H", calls=None):
    calls = [] if calls is None else calls

    def lim(u):
        return {(0, 0, 0): (u < 0.3).astype(int), (0, 0, 1): (u > 0.9).astype(int),
                (0, 1, 0): (u < 0.0).astype(int), (0, 1, 1): (u > 5.0).astype(int)}

    def ritz(st, b, cap):
        calls.append(("ritz", np.array(b)))
        return {"m": 1, "status": "fake"}
    return types.SimpleNamespace(R=FAKER, lim=lim, mstats=lambda m, pm: [int(x) for x in A.mask_stats(m, pm, np)],
                                 hllc=(lambda u: np.stack([(u > 0.6).astype(int)])) if fam == "K" else (lambda u: None),
                                 hdiff=lambda c, pc: (None if c is None or pc is None else
                                                      [int(x) for x in A.hllc_changes(c, pc, np)]),
                                 ritz=ritz, true_rel=lambda st, b, out: 0.25)


HIST = {"un": np.full(4, 0.5), "fn": np.full(4, -0.75)}


class TestStepArms(unittest.TestCase):
    def S(self, items=(1, 3, 5)):
        return {"cls": FakeStep, "cap": {"mh": None}, "vcfg": {"items": items, "rec": None}, "table1": {"x": 1},
                "cfg": {}, "arm": "g", "fam": "H"}

    def test_off_returns_same_object(self):
        S = self.S()
        for fam in ("H", "S", "K"):
            self.assertIs(A.apply_class_arms(S, frozenset(), fam), S)
        self.assertIs(A.apply_class_arms(S, frozenset({"T3a"}), "K", fake_ns()), S)    # T3a on K = base
        self.assertIs(A.apply_class_arms(S, frozenset({"T3b"}), "S", fake_ns()), S)    # T3b on S = base

    def test_t3_items_and_rebuild(self):
        S = self.S()
        S3b = A.apply_class_arms(S, frozenset({"T3b"}), "H", fake_ns())
        self.assertEqual(S3b["vcfg"]["items"], (1, 5))
        self.assertIs(S3b["cls"], FakeStep)                       # chord stays frozen
        S3a = A.apply_class_arms(S, frozenset({"T3a"}), "H", fake_ns())
        self.assertEqual(S3a["vcfg"]["items"], (1, 5))
        st = S3a["cls"](None, HIST, 1.0, {}, S3a["vcfg"])
        st.run({"extrap": True})                                  # item-5 pass-0 residual -> chord point recorded
        self.assertEqual(st.n_refresh, 3)
        self.assertEqual(st.n_clear, 3)
        np.testing.assert_array_equal(st.points[0], np.full(4, 0.5))   # first rebuild at u^0
        self.assertIs(FAKER.GCRO, FakeGCRO)                       # restored after run
        base = FakeStep(None, HIST, 1.0, {}, S3a["vcfg"])
        base.run({"extrap": True})
        self.assertEqual(st.nf, base.nf)                          # rebuild reuses f(u^k): no extra f

    def test_fu0_capture(self):
        S4 = A.apply_class_arms(self.S(), frozenset({"T4a"}), "S", fake_ns())
        st = S4["cls"](None, HIST, 1.0, {}, S4["vcfg"])
        st.run({})
        self.assertTrue(st._e33_fu0_finite)

    def test_t1_instruments(self):
        calls = []
        ritz = {"armed": True}
        S1 = A.apply_class_arms(self.S(), frozenset({"T1"}), "K", fake_ns(), fake_tools("K", calls), ritz)
        st = S1["cls"](None, HIST, 1.0, {}, S1["vcfg"])
        st.run({})
        base = FakeStep(None, HIST, 1.0, {}, S1["vcfg"])
        base.run({})
        self.assertEqual(st.nf, base.nf)                          # instruments add no counted f
        t1 = st._e33_t1
        self.assertEqual(len(t1["fcalls"]), st.nf)                # one record per counted f call
        cats = [c[1] for c in t1["fcalls"]]
        self.assertEqual(cats[:2], ["res_base", "res_slope"])
        self.assertEqual(cats.count("prod1"), 6)
        self.assertEqual([c[0] for c in t1["fcalls"]][:4], [0, 0, 1, 1])
        self.assertEqual(len(t1["iterates"]), 4)
        self.assertIsNone(t1["iterates"][0]["new"])
        self.assertEqual([p["pass"] for p in t1["passes"]], [1, 2, 3])
        self.assertEqual(t1["passes"][0]["true_rel"], 0.25)
        self.assertEqual(len(calls), 1)                           # Ritz once, at the first pass
        self.assertFalse(ritz["armed"])
        self.assertEqual(t1["ritz"]["status"], "fake")
        self.assertIsNotNone(t1["fcalls"][1][6])                  # HLLC changes on K
        self.assertIs(FAKER.GCRO, FakeGCRO)

    def test_mask_stats(self):
        m = {(0, 0, 0): np.array([1, 0, 0, 0]), (0, 0, 1): np.array([0, 1, 0, 0])}
        pm = {(0, 0, 0): np.array([1, 0, 1, 0]), (0, 0, 1): np.array([0, 0, 0, 0])}
        self.assertEqual([int(x) for x in A.mask_stats(m, pm, np)], [2, 1, 1, 1])
        self.assertEqual([int(x) for x in A.mask_stats(m, None, np)][:2], [2, 1])

    def test_counters(self):
        o = types.SimpleNamespace(n_real=3, real_its=10, log=[1, 2], flag=True, name="x")
        s = A.snapshot_counters(o)
        o.n_real, o.real_its = 9, 99
        o.log += [3, 4]
        A.restore_counters(o, s)
        self.assertEqual((o.n_real, o.real_its, o.log, o.flag), (3, 10, [1, 2], True))

    def test_arnoldi(self):
        rng = np.random.default_rng(0)
        n = 30
        Mx = rng.standard_normal((n, n))
        r = A.arnoldi_ritz(lambda v: Mx @ v, rng.standard_normal(n), 40, lambda a, b: float(a @ b))
        ev = np.linalg.eigvals(Mx)
        self.assertEqual(r["m"], n)
        self.assertIn("invariant", r["status"])
        self.assertAlmostEqual(r["abs_max"], np.abs(ev).max(), places=8)
        self.assertAlmostEqual(r["abs_min"], np.abs(ev).min(), places=8)
        self.assertAlmostEqual(r["re_min"], ev.real.min(), places=8)
        d = np.concatenate([[1e-3], np.linspace(1, 2, 198), [50.0]])
        r = A.arnoldi_ritz(lambda v: d * v, np.ones(200), 40, lambda a, b: float(a @ b))
        self.assertEqual(r["m"], 40)
        self.assertAlmostEqual(r["abs_max"], 50.0, places=6)
        self.assertAlmostEqual(r["abs_min"], 1e-3, places=6)


# ------------------------------------------------------------------------------------------------ driver wrappers
class TestDriver(unittest.TestCase):
    def setUp(self):
        self.saved = {k: getattr(E31, k) for k in ("step_setup", "run_one_step", "post_step", "log", "H_RAMP", "CV",
                                                   "KEEP_RAMP")}
        self.rule = F.E1Rule
        self.R = getattr(F, "R", None)
        self.run_step = F.run_step
        self.logs = []
        E31.log = lambda m: self.logs.append(m)
        self.orig_pred = lambda *a: ("PRED", a)
        F.R = types.SimpleNamespace(S8=types.SimpleNamespace(pred_exactL_pc=self.orig_pred))

    def tearDown(self):
        R33.restore()
        for k, v in self.saved.items():
            setattr(E31, k, v)
        F.E1Rule = self.rule
        F.run_step = self.run_step
        if self.R is None:
            del F.R
        else:
            F.R = self.R
        A.PRED.update(force_un=False)

    def test_off_identity(self):
        S0 = {"cls": FakeStep, "cap": {}, "vcfg": {"items": (1, 3, 5)}, "table1": {}}
        out0 = (1, 2, 3, {}, {}, {"stop_fired": "E1"}, types.SimpleNamespace())
        E31.step_setup = lambda cx, case: S0
        E31.run_one_step = lambda *a: out0
        objs = (F.E1Rule, F.R.S8.pred_exactL_pc, E31.H_RAMP, E31.CV, F.CONVERGED)
        R33.install_arms(frozenset(), "H1_128")
        self.assertEqual(objs, (F.E1Rule, F.R.S8.pred_exactL_pc, E31.H_RAMP, E31.CV, F.CONVERGED))
        for a, b in zip(objs, (F.E1Rule, F.R.S8.pred_exactL_pc, E31.H_RAMP, E31.CV, F.CONVERGED)):
            self.assertIs(a, b)
        self.assertIs(E31.step_setup(None, "H1_128"), S0)
        out = E31.run_one_step({}, None, {}, 1.0, {}, [], 2, 10)
        self.assertIs(out, out0)
        self.assertEqual(out[5], {"stop_fired": "E1", "e33_fired": {}})
        R33.restore()
        self.assertIs(E31.step_setup, S0.get("_never", E31.step_setup))

    def test_switch_installs(self):
        R33.install_arms(frozenset({"T7"}), "TGVL_128")
        self.assertEqual(E31.H_RAMP, 32.0)
        self.assertEqual(E31.ramp_sizes(120, 120.0)[1], [30.0, 30.0, 60.0])
        R33.restore()
        self.assertEqual(E31.H_RAMP, 8.0)
        R33.install_arms(frozenset({"T3b"}), "H1_128")
        self.assertEqual(E31.CV["H"], 2)
        R33.restore()
        self.assertEqual(E31.CV["H"], 1)
        R33.install_arms(frozenset({"T4b"}), "TGVL_128")
        ops = types.SimpleNamespace()
        u, info, b = F.R.S8.pred_exactL_pc(ops, "UN", "UN1", 1, 2, 0.1, 1e-3, 1e-3)
        self.assertEqual((u, ops.un, info["n_A"], b), ("UN", "UN", 0, None))
        R33.restore()
        self.assertIs(F.R.S8.pred_exactL_pc, self.orig_pred)
        R33.install_arms(frozenset({"T4a"}), "TGVL_128")
        self.assertEqual(F.R.S8.pred_exactL_pc(None, 1, 2, 3, 4, 5, 6, 7)[0], "PRED")
        A.PRED["force_un"] = True
        self.assertEqual(F.R.S8.pred_exactL_pc(types.SimpleNamespace(), "UN", 2, 3, 4, 5, 6, 7)[0], "UN")

    def test_t4a_restart_and_flaw(self):
        calls = []

        def orig(S, cx, hist, dt, mem, e_hist, j, M):
            calls.append(A.PRED["force_un"])
            st = types.SimpleNamespace(_e33_fu0_finite=A.PRED["force_un"])
            if not A.PRED["force_un"]:
                rec = {"stop_fired": "nonfinite_before_solve", "n_f": 2, "wall_s": 0.5, "G0": float("nan"),
                       "passes": 0, "inner_its_per_pass": [], "failed": True}
            else:
                rec = {"stop_fired": "E1", "n_f": 20, "wall_s": 1.0, "G0": 1.0, "passes": 2,
                       "inner_its_per_pass": [3, 4], "item5_applied": False, "failed": False}
            return (None, None, None, {}, {}, rec, st)
        E31.run_one_step = orig
        R33.install_arms(frozenset({"T4a"}), "B2_64")
        cx = types.SimpleNamespace(S=types.SimpleNamespace(h_rk3=1.0))
        out = E31.run_one_step({}, cx, {}, 10.0, {}, [], 2, 10)
        rec = out[5]
        self.assertEqual(calls, [False, True])
        self.assertEqual((rec["n_f"], rec["wall_s"], rec["e33_fired"]["T4a"]), (22, 1.5, True))
        self.assertTrue(any("T4a" in m for m in self.logs))
        E31.post_step({"arm": "b", "cap": {}}, out[6], rec, "K")
        self.assertTrue(rec["f_law"]["ok"])
        self.assertEqual(rec["f_law"]["restart_overhead_f"], 2)

    def test_t2_shadow_sampling(self):
        n = [0]

        def orig(S, cx, hist, dt, mem, e_hist, j, M):
            n[0] += 1
            rec = {"stop_fired": "T2c_onepass_dhat", "G0": 1.0, "G_norms_true": [1.0, 1e-3], "e_raw_final": 1e-4,
                   "n_f": 9}
            return (None, None, None, {}, {}, rec, types.SimpleNamespace())

        def fake_run_step(cls, cap, cx, hist, dt, cfg, vcfg, mem, e_hist, j, M, arm):
            self.assertTrue(A.SHADOW["on"])
            cap["mh"] = "SHADOW_MH"
            return (None,) * 5 + ({"G0": 1.0, "G_norms_true": [1.0, 1e-3, 1e-6], "d_per_pass": [1e-3, 2e-6],
                                   "e1_log": [{}, {}, {"e_raw": 1e-4}], "stop_fired": A.SHADOW_CLAUSE,
                                   "passes": 2, "n_f": 99},) + (None,)
        E31.run_one_step = orig
        F.run_step = fake_run_step
        R33.install_arms(frozenset({"T2c"}), "TGVL_128")
        S = {"cls": None, "cap": {"mh": "MAIN_MH"}, "cfg": {}, "vcfg": {}, "arm": "gt"}
        recs = [E31.run_one_step(S, None, {}, 1.0, {}, [], j, 10)[5] for j in range(12)]
        sh = [i for i, r in enumerate(recs) if "e33_t2_shadow" in r]
        self.assertEqual(sh, [0, 10])
        s0 = recs[0]["e33_t2_shadow"]
        self.assertTrue(s0["pass1_identical"])
        self.assertAlmostEqual(s0["d2_over_e_est"], 2e-6 / 1e-4)
        self.assertEqual(S["cap"]["mh"], "MAIN_MH")              # shadow never leaks into the cell's counters
        self.assertFalse(A.SHADOW["on"])
        self.assertEqual(R33.ST.fired["T2c"], 12)
        self.assertEqual(LG.shadow_stats(recs)["n"], 2)


# ------------------------------------------------------------------------------------------------ ledger / T8
def step(j=2, stop="E1", G=(1.0, 1e-2, 1e-4), d=(1e-3, 1e-5), inner=(5, 6), failed=False, it=None, **kw):
    r = {"j": j, "stop_fired": stop, "G0": G[0], "G_norms_true": list(G), "d_per_pass": list(d),
         "inner_its_per_pass": list(inner), "passes": len(inner), "failed": failed, "n_f": 30, "e_raw_final": 1e-6,
         "e1_log": [{"pass": 0}] + [{"pass": k + 1} for k in range(len(inner))]}
    if it is not None:
        r["e33_t1"] = {"iterates": it, "passes": [{"claimed_rel": 1e-3, "status": "ok"} for _ in inner]}
    r.update(kw)
    return r


class TestLedger(unittest.TestCase):
    def test_classifier(self):
        c = LG.classify_failure
        self.assertIsNone(c(step(), "S"))
        self.assertEqual(c(step(stop="nonfinite_before_solve", G=(float("nan"),), d=(), inner=(), failed=True), "K")
                         ["mechanism"], "non-finite at predictor")
        self.assertEqual(c(step(stop="FAIL_divergence_guard", failed=True), "K")["mechanism"], "divergence")
        self.assertEqual(c(step(stop="cap_hit", inner=(100, 100, 100), d=(1, 1, 1), G=(1, .5, .4, .39),
                                failed=True), "S")["mechanism"], "inner cap")
        it_ch = [{"new": None, "released": None}, {"new": 3, "released": 0}, {"new": 0, "released": 3}]
        it_k = [{"new": None, "released": None}, {"new": 0, "released": 0}, {"new": 0, "released": 0}]
        self.assertEqual(c(step(stop="FAIL_floor_gt_1e-3", G=(1, 1e-2, 1.1e-2), failed=True, it=it_ch,
                                floor_over_G0=1e-2), "H")["mechanism"], "limiter")
        self.assertEqual(c(step(stop="FAIL_floor_gt_1e-3", G=(1, 1e-2, 1e-2), d=(1e-3, 1e-12), failed=True,
                                it=it_k, floor_over_G0=1e-2), "H")["mechanism"], "noise")
        self.assertEqual(c(step(stop="FAIL_floor_gt_1e-3", G=(1, 1e-2, 9.5e-3), d=(1e-3, 9e-4), failed=True,
                                it=it_k, floor_over_G0=9.5e-3), "H")["mechanism"], "chord")
        self.assertEqual(c(step(stop="FAIL_floor_gt_1e-3", G=(1, 1e-2, 9.5e-3), d=(1e-3, 9e-4), failed=True,
                                floor_over_G0=9.5e-3), "H")["mechanism"], "unclassified")

    def test_band_and_mask(self):
        s = step(stop="FAIL_floor_gt_1e-3", G=(1.0, 2e-3, 1.5e-3, 1.5e-3), inner=(3, 3, 3), d=(1, 1, 1), failed=True)
        s["e1_log"][3]["floor"] = 1.5e-3
        b = LG.band_records(s, "H")
        self.assertAlmostEqual(b["floor_over_G0"], 1.5e-3)
        self.assertAlmostEqual(b["rescue_reduction_needed"], 1.5)
        self.assertAlmostEqual(b["rescue_tau_in"], 3e-3)
        s["e1_log"][3]["floor"] = 3e-3
        self.assertIsNone(LG.band_records(s, "H"))
        it_k = [{"new": None}, {"new": 0, "released": 0}]
        self.assertTrue(LG.mask_constant_in_accepted([step(it=it_k)]))
        self.assertFalse(LG.mask_constant_in_accepted([step(it=[{}, {"new": 1, "released": 0}])]))
        self.assertIsNone(LG.mask_constant_in_accepted([step()]))

    def test_identity_and_fired(self):
        a = [step(j=2), step(j=3)]
        b = copy.deepcopy(a)
        self.assertEqual(LG.identity_check(a, b), (True, None))
        b[1]["G_norms_true"][2] = 1.0000000000000002e-4
        ok, diff = LG.identity_check(a, b)
        self.assertFalse(ok)
        self.assertEqual((diff["j"], diff["key"]), (3, "G_norms_true"))
        b = copy.deepcopy(a)
        b[0]["e33_u_sha"] = "x"                                  # sha compared only when both carry it
        self.assertTrue(LG.identity_check(a, b)[0])
        row = {"steps": [dict(step(), e33_fired={"T2c": False, "T4a": False})], "start": {"ramp_steps": []}}
        self.assertFalse(LG.fired_any(row))
        row["steps"][0]["e33_fired"]["T4a"] = True
        self.assertTrue(LG.fired_any(row))

    def test_tables_and_rows(self):
        it_k = [{"new": None}, {"new": 0, "released": 0}]
        s = step(it=it_k)
        s["e33_t1"]["ritz"] = {"abs_min": 0.5, "abs_max": 40.0, "re_min": 0.4, "m": 40, "status": "ok"}
        row = {"M": 10, "status": "failed_step", "completed": False, "start": {"ramp_steps": []},
               "steps": [s, step(j=3, stop="FAIL_divergence_guard", failed=True)], "totals": {}}
        L = LG.cell_ledger(row, "S")
        self.assertEqual(L["mechanism"]["mechanism"], "divergence")
        self.assertEqual(L["ritz"]["abs_max"], 40.0)
        txt = LG.t1_tables([("TGVL_128", "S", "UPWIND5", row)])
        self.assertIn("divergence@10", txt)
        self.assertEqual(len(LG.pass_rows(s)), 2)


if __name__ == "__main__":
    unittest.main()
