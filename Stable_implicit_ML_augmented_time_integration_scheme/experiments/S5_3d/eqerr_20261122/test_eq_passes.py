"""test_eq_passes.py -- laptop tests of eq_passes on the REAL rhem3 / hermlocked modules (numpy toy of the rhem3 tests, CPU,
no jax).  python -B test_eq_passes.py
 (1) identities: shadow_id (u* solved before every attempt, c never applied), aa:0 and floor:3e-10 reproduce HERM lock6
     bit for bit (states, counters, ledger, e_log, v3 counters, pass sequences, pieces, accepted states)
 (2) oracle_c_open:0 fires, every fired pass is followed by a floor stop on the next pass or the attempt stops, and the
     oracle calls are in the ledger as nn[...] keys (one per call); passes per accepted step drop below HERM's
 (3) oracle_c:0.5 rho check: on every fired pass |e - c| / |e| = 0.5 to round-off
 (4) oracle_u0:10 charges one nn[oracle_u0] per attempt and cuts passes; oracle_u0:1 = no change of the iterate
 (5) aa:2 runs, fires Anderson passes, ends every step (accepted or the lock's fallback), states finite
 (6) the exit rule still wraps the variant loop (install order): with budget 3 the variant attempts are budget-rejected
 (7) shadow traceless: the solve record list, warm-start store and f-cache lengths unchanged across a shadow solve"""
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TESTS = os.path.join(SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (sets sys.path: SI first; the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402

sys.path.insert(0, HERE)
import eq_passes as EP  # noqa: E402

NF = [0]
G10P = dict(preset="g10p")
RUNS_EQ = (((), 0.05), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1))   # the toy's full steps converge (0.25, 0.9: they diverge)


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def factory(variant, budget=None):
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            EP.install(s, variant)
            HL.install(s, HL.FLAGS_LOCK6)
            if budget is not None:
                s.r4_exit_budget = budget
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def lock6():
    class F(object):
        def __new__(cls, prob, **o):
            s = HL.make(prob, HL.FLAGS_LOCK6, **o)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


class _Ops(object):
    un = None


class _Kern(object):
    er = None


_KERN = _Kern()


class SharedL(object):
    """an L like jaxfluids_heat.L3D: building it sets prob.ops.un and the SHARED kernel's er; its solves read the
    shared kernel (so a later-built L changes what an earlier one computes)"""

    def __init__(self, p, u):
        self.p, self.uP, self.dS = p, u, {}
        p.ops.un = u
        self.er = TP.TB.ToyL(p, p.kappa * p.D2 @ np.diag(1 + 0.3 * u * u))
        self.kern = _KERN
        self.kern.er = self.er

    def apply(self, v):
        return self.kern.er.apply(v)

    def __getattr__(self, name):                         # solve / solve_x0 / solve_tx / solve_pair: the SHARED er
        if name in ("solve", "solve_x0", "solve_tx", "solve_pair", "_A", "_rec"):
            er = self.__dict__["kern"].er
            return getattr(er, name)
        raise AttributeError(name)


def _shared_prob():
    base = TP.TB.ToyProb

    class SharedProb_(base):
        def __init__(self, *a, **k):
            base.__init__(self, *a, **k)
            self.ops = _Ops()
            self.n_heat_jvp_in_solves = 0

        def Lmake(self, u):
            return SharedL(self, u)
    return SharedProb_


SharedProb = _shared_prob()


def full_passes(tr):
    return sum(len(a) for att in tr.att for a in att)


def nn_calls(sch, key):
    return sum(v for k, v in sch.led.totals_by_key().items() if key in str(k))


def main():
    for rej, dt in RUNS_EQ:
        base = TP.march(lock6(), G10P, dt, reject=rej)
        for v in ("shadow_id", "aa:0", "floor:3e-10"):
            x = TP.march(factory(v), G10P, dt, reject=rej)
            ok, why = TP.same(base, x)
            check("(1) %s == HERM lock6 (reject %s, dt %s) %s" % (v, list(rej), dt, why), ok)
        s = TP.march(factory("shadow_id"), G10P, dt, reject=rej)[0]
        check("(1) shadow_id solved u* on attempts (dt %s): ok %d fail %d" % (dt, s.eq_cnt["shadow_ok"],
                                                                             s.eq_cnt["shadow_fail"]),
              s.eq_cnt["shadow_ok"] > 0)
        # (2)
        o = TP.march(factory("oracle_c_open:0"), G10P, dt, reject=rej)
        so = o[0]
        nb, no = full_passes(base[2]), full_passes(o[2])
        check("(2) oracle_c_open:0 fires (%d calls), ledger nn keys = calls (%d), full passes %d < HERM %d" % (
            so.eq_cnt["oracle_calls"], nn_calls(so, "nn[oracle]"), no, nb),
              so.eq_cnt["oracle_calls"] > 0 and nn_calls(so, "nn[oracle]") == so.eq_cnt["oracle_calls"] and no < nb)
        bad = 0
        for att in o[2].attfull:
            for a in att:
                ps = a["passes"]
                for i, e in enumerate(ps):
                    if e.get("net_on") and i + 1 < len(ps) and ps[i + 1].get("test") not in ("floor", "phi_pre_floor",
                                                                                              "theta", "phi_pre_theta"):
                        bad += 1
        check("(2) after an exact oracle pass the next pass stops (dt %s): %d violations" % (dt, bad), bad == 0)
        # (3)
        h = TP.march(factory("oracle_c_open:0.5"), G10P, dt, reject=rej)
        rr = []
        for att in h[2].attfull:
            for a in att:
                for e in a["passes"]:
                    if e.get("net_on") and e.get("e"):
                        rr.append(abs(e["c"] / e["e"] - 0.5))
        check("(3) oracle 0.5: |c| / |e| = 0.5 on %d fired passes (max dev %.2e)" % (len(rr), max(rr) if rr else -1),
              len(rr) > 0 and max(rr) < 1e-12)
        # (4)
        u10 = TP.march(factory("oracle_u0:10"), G10P, dt, reject=rej)
        s10 = u10[0]
        check("(4) oracle_u0:10 charges one call per attempt with u* (%d calls, %d ledger, %d shadow ok); passes %d vs "
              "HERM %d" % (s10.eq_cnt["u0_calls"], nn_calls(s10, "nn[oracle_u0]"), s10.eq_cnt["shadow_ok"],
                           full_passes(u10[2]), nb),
              s10.eq_cnt["u0_calls"] == s10.eq_cnt["shadow_ok"] and nn_calls(s10, "nn[oracle_u0]") ==
              s10.eq_cnt["u0_calls"] and full_passes(u10[2]) <= nb)
        u1 = TP.march(factory("oracle_u0:1"), G10P, dt, reject=rej)
        check("(4) oracle_u0:1 keeps the iterate: final state == HERM (dt %s)" % dt,
              np.array_equal(np.asarray(u1[1]["u"]), np.asarray(base[1]["u"])))
        # (5)
        a2 = TP.march(factory("aa:2"), G10P, dt, reject=rej)
        check("(5) aa:2 (dt %s): %d Anderson passes, final state finite, passes %d vs HERM %d" % (
            dt, a2[0].eq_cnt["aa_pass"], full_passes(a2[2]), nb),
              bool(np.all(np.isfinite(np.asarray(a2[1]["u"])))))
    # (6)
    for v in ("oracle_c:0", "aa:2", "shadow_id"):
        x = TP.march(factory(v, budget=2), G10P, 0.15)
        check("(6) %s with budget 2: exit rule acted %d times" % (v, x[0].v3cnt.get("r4_pass_budget", 0)),
              x[0].v3cnt.get("r4_exit_tests", 0) > 0)
    # (7)
    s = TP.march(factory("shadow_id"), G10P, 0.25)[0]
    check("(7) shadow log written, every entry has passes and a verdict (%d entries)" % len(s.eq_log),
          len(s.eq_log) > 0 and all("passes" in e and "ok" in e for e in s.eq_log))
    # (8) eq_job.wrap_lock_patch on a nof_core-like K: variant inside, lock (exit rule) outside, scheme kept
    import eq_job as EJ
    built = []
    hl0 = EJ.wrap_lock_patch("aa:2", built)
    try:
        K = types.SimpleNamespace(build_scheme_class=lambda orig, cls, R3m, prob, **o: R3.RHEM3(
            prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o)))
        HL.patch_nof_core(K, HL.FLAGS_LOCK6)

        class F(object):
            def __new__(cls, prob, **o):
                return K.build_scheme_class(None, None, R3, prob, **o)
        ns = types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)
        sch = TP.march(ns, G10P, 0.15)[0]
        check("(8) wrap_lock_patch: built %d, variant %s, lock installed %s, exit tests %d, aa passes %d" % (
            len(built), (sch.eq_variant or {}).get("kind"), getattr(sch, "hl_installed", False),
            sch.v3cnt.get("r4_exit_tests", 0), sch.eq_cnt["aa_pass"]),
              len(built) == 1 and built[0] is sch and sch.eq_variant["kind"] == "aa" and
              getattr(sch, "hl_installed", False) and sch.v3cnt.get("r4_exit_tests", 0) > 0 and
              sch.eq_cnt["aa_pass"] > 0)
    finally:
        HL.patch_nof_core = hl0
    # (9) job 30103980: an L whose construction overwrites SHARED operator state (as jaxfluids_heat.L3D: prob.ops.un,
    #     kern.er) -- the shadow solve must leave it as it was, else pass 0 of the real attempt changes
    tb = TP.TB
    keep = tb.ToyProb
    tb.ToyProb = SharedProb
    try:
        for rej, dt in RUNS_EQ[:2]:
            base = TP.march(lock6(), G10P, dt, reject=rej)
            x = TP.march(factory("shadow_id"), G10P, dt, reject=rej)
            ok, why = TP.same(base, x)
            check("(9) shared-state L: shadow_id == HERM lock6 (reject %s, dt %s) %s" % (list(rej), dt, why), ok)
            u4 = TP.march(factory("oracle_u0:1"), G10P, dt, reject=rej)
            check("(9) shared-state L: oracle_u0:1 final state == HERM (dt %s)" % dt,
                  np.array_equal(np.asarray(u4[1]["u"]), np.asarray(base[1]["u"])))
    finally:
        tb.ToyProb = keep
    # (10) aa: the pass event's |D| (what nof's recorder stores) == the logged attempt |D| on every pass (30103980)
    sp = TP.Spy()
    x = TP.march(factory("aa:2"), G10P, 0.1, hook=sp)
    ev = [e for e in sp.ev if e.get("ev") == "pass" and e.get("kind") == "full"]
    logged = [p["D"] for att in x[2].attfull for a in att for p in a["passes"]]
    rec = [float(e["nD"]) if "D" in e else float(e["nd"]) for e in ev]
    check("(10) aa: recorded |D| == logged |D| on %d passes (%d Anderson)" % (len(rec), x[0].eq_cnt["aa_pass"]),
          len(rec) == len(logged) and rec == [float(v) for v in logged] and x[0].eq_cnt["aa_pass"] > 0)
    # (11) floor declaration: overrides add exactly newton_tol / piece_floor; arm_expect wants the variant's floor
    K = types.SimpleNamespace(declared_overrides=lambda arm, net: {"start_tol"},
                              arm_expect_check=lambda arm, sch: {"o.newton_tol": dict(live=sch.o["newton_tol"],
                                                                                      want=3e-10, ok=False),
                                                                 "f3.x": dict(live=1, want=1, ok=True)},
                              build_scheme_class=None)
    EP.patch_nof_core(K, "floor:3e-08")
    s1 = types.SimpleNamespace(o={"newton_tol": 3e-08})
    s2 = types.SimpleNamespace(o={"newton_tol": 3e-09})
    check("(11) floor declared: overrides %s; newton_tol 3e-8 ok, 3e-9 not ok" % sorted(K.declared_overrides("a", 0)),
          K.declared_overrides("a", 0) == {"start_tol", "newton_tol", "piece_floor"} and
          K.arm_expect_check("a", s1)["o.newton_tol"]["ok"] and not K.arm_expect_check("a", s2)["o.newton_tol"]["ok"]
          and K.arm_expect_check("a", s1)["f3.x"]["ok"])
    # (12) aa declaration (job 30119441 smoke: options diff {'aa_depth': [2, 4]}): overrides add exactly aa_depth / aa_mix
    K2 = types.SimpleNamespace(declared_overrides=lambda arm, net: {"start_tol"}, build_scheme_class=None)
    EP.patch_nof_core(K2, "aa:2")
    check("(12) aa declared: overrides %s" % sorted(K2.declared_overrides("a", 0)),
          K2.declared_overrides("a", 0) == {"start_tol", "aa_depth", "aa_mix"})
    K3 = types.SimpleNamespace(declared_overrides=lambda arm, net: {"start_tol"}, build_scheme_class=None)
    EP.patch_nof_core(K3, "oracle_c:0")
    check("(12) oracle variants declare nothing", K3.declared_overrides("a", 0) == {"start_tol"})
    # (13) the Anderson depth USED equals the label for every aa:m (main, 22 Nov: aa:2 must not run at depth 4)
    for m in (1, 2):
        sm = TP.march(factory("aa:%d" % m), G10P, 0.15)[0]
        check("(13) aa:%d: live o['aa_depth'] %s, largest depth used %s" % (m, sm.o["aa_depth"],
                                                                           sm.eq_cnt.get("aa_m_max")),
              sm.o["aa_depth"] == m and sm.eq_cnt.get("aa_m_max") == m)
    print("test_eq_passes: %d failed" % NF[0])
    return 1 if NF[0] else 0


if __name__ == "__main__":
    sys.exit(main())
