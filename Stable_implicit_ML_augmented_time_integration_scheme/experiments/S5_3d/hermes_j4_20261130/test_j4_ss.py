"""test_j4_ss.py -- laptop tests of S-stop (j4_ss.py) on the REAL rhem3 / hermlocked / eq_passes / hn_inloop / j4_sc modules
and the numpy toy problem of integrators/tests (no jax, CPU):
 (1) the rule, pure: decide_after_fire / rule_holds for T1, T2, T3, off (a variant only REMOVES a theta stop: every
     decision other than ("stop", "theta"), (None, None) included, unchanged; floor stop and rate reject kept;
     q_g >= 1; no e_ref; F = rhem3.fac_g7 with its cap; T3 = F 1)
 (2) VARIANT OFF CHANGES NOTHING: the locked toy scheme with eq_passes' 'corr' loop (ALT, gate 0.4, a firing
     correction) and the exit rule, marched without and with this file's wrappers (variant off): final state,
     counters, ledger, errors, pass sequences, pieces identical (test_rhem3_phi_pretest.same), with and without injected
     rejections; passes after a fire logged; the wrapper sits INSIDE the exit rule (hermlocked wraps it)
 (3) T1, T2, T3 on the toy with --check (the child's asserts on): no assertion, 0 violations, no gate open after a
     fire; every logged pass after a fire obeys the variant's rule on its numbers; the scheme's own attempt log agrees
     (a 'theta' stop on a pass after a fire <=> 'stop:theta' in the log); theta_added 0 and every change a removal;
     each variant changes at least one decision over the marches; the gate-after-fire assert fires when a gate is
     forced open; the theta_added assert fires when a rule that adds a stop is put in place
 (4) the file side: check_afterfire on synthetic passes.csv rows (ok; a wrong |d|, a wrong q_g, a T2 theta stop, a T1 /
     T3 stop that fails the test, a T3 removal although the test holds, a theta stop added, a count mismatch -> problems;
     no stop where rhem3 did not stop is no problem), stop_stats (stops, after-fire, after-accel, passes after
     the first fire, d_0, rate 1), afterfire_counts, the log csv round trip
 (5) stop_stats on the laptop copy of C2 KHk0p0336_64 N 192 == FROM_LANE_069 fact 5 (124 / 123 / 121, 0.551, 0.084),
     when present (record only otherwise)
 (6) plan and commands: 84 runs (A1 T1, A2 T2, A3 T3 x 28 rungs), this file as the script, S-cheap's stencil
     arguments, --child sc --variant, distinct run folders under NIGHT/sstop; smoke items (S-cheap's identity pairs with
     this child, C2 against this child off, T1 / T2 / T3 with --check, three steps on KHk0p0336_64 N 192); out_guard;
     ref_guard; the child's arguments parse
    python -B test_j4_ss.py"""
import argparse
import csv
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_ss as SS  # noqa: E402  (j4_sc -> j4_sx -> hn_inloop; no jax)

SC, SX, HI = SS.SC, SS.SX, SS.HI
TESTS = os.path.join(HI.SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (the toy)
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
import eq_passes as EP  # noqa: E402

G10P = dict(preset="g10p")
assert "jax" not in sys.modules, "the S-stop modules imported jax"
LANE = [p for p in ("/mnt/c/Users/mouza/Downloads/solver_job_results_20261130/lane_facts_20261201_passes",
                    r"C:\Users\mouza\Downloads\solver_job_results_20261130\lane_facts_20261201_passes") if os.path.isdir(p)]
FAC = R3.fac_g7
GAIN_ACT = 0.2                                           # c = 0.2 d: after-fire theta stops exist on the toy
MARCH_T1 = ((), 0.3, -0.2)                               # c = -0.2 d, dt 0.3: a theta stop that T1 removes on the toy
MARCHES = (((), 0.1), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1), ((), 0.9), ((1,), 0.9), ((), 0.5))


class ToyCorr(HI.LinCorr):
    """hn_inloop.LinCorr's gate and fire rule (inherited, unchanged) with a toy correction c = gain d"""
    gain = -0.45

    def __init__(self, mode, g, force_gate=False, gain=None):   # noqa: super().__init__ imports jax (as LazyLinCorr)
        self.mode, self.g, self.rec = mode, float(g), None
        self.gain = self.gain if gain is None else float(gain)
        self.fired, self.last_fire = False, None
        self.cnt = dict(fires=0, gate_open=0, no_dprev=0)
        self.force_gate = force_gate

    def gate_open(self, it, qg):
        if self.force_gate and it >= 2:
            return True
        return HI.LinCorr.gate_open(self, it, qg)

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        if nv.get("d_prev") is None:
            return None, dict(no_dprev=True)
        c = self.gain * d
        self.fired, self.last_fire = True, it
        self.cnt["fires"] += 1
        return c, dict(lin=True)

    def charge(self, sch, n):
        sch._V("axpy", n, 2)


def factory(variant=None, box=None, check=False, gate=0.0, force_gate=False, gain=None):
    """the locked toy scheme with the 'corr' loop (ALT); variant None = no wrapper (the reference); else this file's
    install_corr wrapper, installed as in the child (eq_passes.install_corr, then the wrapper, then hermlocked)"""
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            corr = ToyCorr("ALT", gate, force_gate, gain)
            if variant is None:
                EP.install_corr(s, corr)
            else:
                SS.make_install_ss(EP.install_corr, variant, box, check)(s, corr)
            HL.install(s, HL.FLAGS_LOCK6)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def march(variant=None, rej=(), dt=0.1, check=False, force_gate=False, gain=None):
    box = {}
    x = TP.march(factory(variant, box, check, force_gate=force_gate, gain=gain), G10P, dt, reject=rej)
    return x, box


# ------------------------------------------------------------------------------------------------ (1) the rule
def test_rule():
    D = SS.decide_after_fire
    th, e = 0.1, 1.0                                     # threshold 0.1
    N, S, FL, RJ = (None, None), ("stop", "theta"), ("stop", "floor"), ("reject", "rate_gt1")
    for v in ("T1", "T2", "T3", "off"):
        assert D(v, FL, 3, 0.05, 0.5, e, th, FAC)[0] == FL          # floor stop kept
        assert D(v, RJ, 3, 0.05, 0.5, e, th, FAC)[0] == RJ          # rate reject kept
        assert D(v, S, 3, 0.05, 0.5, None, th, FAC)[0] == S         # no e_ref: no theta test to change
    assert D("off", S, 3, 0.2, 0.9, e, th, FAC)[0] == S and D("off", N, 3, 0.01, 0.1, e, th, FAC)[0] == N
    assert D("T2", S, 3, 0.01, 0.1, e, th, FAC)[0] == N and D("T2", N, 3, 0.01, 0.1, e, th, FAC)[0] == N
    # T1: F(0.5) = 1: |d| 0.09 -> 0.09 <= 0.1 stop; 0.11 -> no; q_g 0.9: F 9 -> 0.081 * ... ; q_g >= 1: never
    assert D("T1", S, 3, 0.09, 0.5, e, th, FAC) == (S, FAC(0.5) * 0.09, 0.1)
    assert D("T1", S, 3, 0.11, 0.5, e, th, FAC)[0] == N
    assert D("T1", S, 3, 0.011, 0.9, e, th, FAC)[0] == S            # F(0.9) = 9: 0.099 <= 0.1: the stop kept
    assert D("T1", N, 3, 0.011, 0.9, e, th, FAC) == (N, None, 0.1)  # the test holds, rhem3 did not stop: none added
    assert D("T1", S, 3, 0.012, 0.9, e, th, FAC)[0] == N and D("T1", N, 3, 0.012, 0.9, e, th, FAC)[0] == N
    assert D("T1", S, 3, 1e-9, 1.0, e, th, FAC) == (N, None, 0.1) and D("T1", S, 3, 1e-9, 2.0, e, th, FAC)[0] == N
    assert D("T1", S, 3, 0.002, 0.99, e, th, FAC)[0] == S           # the solver's cap: F(0.99) = F(0.98) = 49
    # T3: F = 1
    assert D("T3", S, 3, 0.1, 0.01, e, th, FAC) == (S, 0.1, 0.1) and D("T3", S, 3, 0.1000001, 0.01, e, th, FAC)[0] == N
    assert D("T3", S, 3, 0.05, 0.9, e, th, FAC)[0] == S and D("T3", N, 3, 0.05, 0.9, e, th, FAC) == (N, None, 0.1)
    n_case = 0
    for v in ("T1", "T2", "T3", "off"):
        for res in (N, S, FL, RJ):
            for nd, qg in ((0.05, 0.5), (0.2, 0.3), (0.011, 0.9), (1e-9, 1.2), (0.09, 0.05)):
                new, val, _ = D(v, res, 4, nd, qg, e, th, FAC)
                assert SS.rule_holds(v, res, new, 4, nd, qg, e, th, FAC, val), (v, res, nd, qg)
                assert new == res or (res == S and new == N), (v, res, new)     # only a removal
                n_case += 1
    assert n_case == 80
    assert not SS.rule_holds("T2", S, S, 4, 0.01, 0.5, e, th, FAC, None)
    assert not SS.rule_holds("T1", N, S, 4, 0.2, 0.5, e, th, FAC, FAC(0.5) * 0.2)
    assert not SS.rule_holds("T1", N, S, 4, 0.011, 0.9, e, th, FAC, FAC(0.9) * 0.011)   # an added stop (test holds)
    assert not SS.rule_holds("T3", N, S, 4, 0.05, 0.5, e, th, FAC, 0.05)                # an added stop (test holds)
    assert not SS.rule_holds("T3", S, N, 4, 0.05, 0.5, e, th, FAC, 0.05)                # removed although it holds
    assert not SS.rule_holds("off", S, N, 4, 0.05, 0.5, e, th, FAC, None)
    try:
        D("T9", S, 4, 0.1, 0.5, e, th, FAC)          # (a variant acts on a theta stop only)
        raise RuntimeError("unknown variant accepted")
    except ValueError:
        pass
    print("ok (1) the rule: only a theta stop is acted on, never one added: T1 (F(q_g), solver cap, removed at "
          "q_g >= 1), T2 (removed), T3 (F 1), off; (None, None), floor stop and rate reject unchanged; rule_holds agrees "
          "on the 4 x 4 x 5 = 80 cases, each a removal or unchanged, and catches 6 wrong decisions")


# ------------------------------------------------------------------------------------------------ (2) off == reference
def test_off():
    n_af, n_fire = 0, 0
    for (rej, dt), gain in [(m, g) for g in (None, GAIN_ACT) for m in MARCHES]:
        base, _ = march(None, rej, dt, gain=gain)
        x, box = march("off", rej, dt, check=True, gain=gain)
        ok, why = TP.same(base, x)
        assert ok, (rej, dt, why)
        s = x[0]
        assert s.r4_exit_installed and getattr(s, "_ss", None) is not None
        inner = [c.cell_contents for c in (s._v3_decide.__closure__ or ())]
        assert any(getattr(f, "_ss_inner", False) for f in inner if callable(f)), "the wrapper is not inside the exit rule"
        cnt = s._ss["cnt"]
        assert cnt["violations"] == 0 and cnt["changed"] == 0 and cnt["gate_open_after_fire"] == 0
        n_af += len(box["log"])
        n_fire += cnt["fires"]
    assert n_af > 0 and n_fire > 0, (n_af, n_fire)
    print("ok (2) variant off == no wrapper, bit for bit (%d toy marches, c = -0.45 d and 0.2 d, ALT, exit rule on, rejections injected); %d fires, "
          "%d passes after a fire logged; the wrapper is inside the exit rule" % (2 * len(MARCHES), n_fire, n_af))


def _attempt_after_fire(tr):
    """the scheme's own attempt logs (the loop's entries): passes after a fire -> their 'test'"""
    out = []
    for step in tr.attfull:
        for at in step:
            P = at["passes"]
            for i in range(1, len(P)):
                if P[i - 1].get("net_on") and P[i].get("k") == P[i - 1].get("k") + 1:
                    out.append(P[i].get("test"))
    return out


# ------------------------------------------------------------------------------------------------ (3) T1, T2, T3
def test_variants():
    summ = {}
    for v in ("T1", "T2", "T3"):
        ch, n, stops = 0, 0, 0
        for rej, dt, gain in [m + (GAIN_ACT,) for m in MARCHES] + [MARCH_T1]:
            x, box = march(v, rej, dt, check=True, gain=gain)
            s, tr = x[0], x[2]
            cnt = s._ss["cnt"]
            assert cnt["violations"] == 0 and cnt["gate_open_after_fire"] == 0 and cnt["theta_added"] == 0, cnt
            assert cnt["changed"] == cnt["theta_removed"], cnt
            L = box["log"]
            for r in L:
                res = tuple(None if y == "None" else y for y in r["before"].split(":"))
                new = tuple(None if y == "None" else y for y in r["after"].split(":"))
                assert SS.rule_holds(v, res, new, r["k"], r["nd"], r["q_g"], r["e_ref"], r["theta"], FAC,
                                     r["value_used"]), r
                assert r["F1_nd"] == r["nd"]
                assert r["after"] == r["before"] or (r["before"] == "stop:theta" and r["after"] == "None:None"), r
                if v == "T2":
                    assert r["after"] != "stop:theta"
            tests = _attempt_after_fire(tr)
            assert len(tests) == len(L), (v, rej, dt, len(tests), len(L))
            for t, r in zip(tests, L):
                assert (t == "theta") == (r["after"] == "stop:theta"), (v, t, r)
            ch += cnt["changed"]
            n += len(L)
            stops += sum(1 for r in L if r["after"] == "stop:theta")
        assert n > 0 and ch > 0, (v, n, ch)
        summ[v] = (n, ch, stops)
    try:
        march("T1", (), 0.1, check=True, force_gate=True)
        raise RuntimeError("a gate open after a fire was not caught")
    except AssertionError as ex:
        assert "gate opened" in str(ex), ex
    x, _ = march("T1", (), 0.1, check=False, force_gate=True)    # without --check: counted, not raised
    assert x[0]._ss["cnt"]["gate_open_after_fire"] > 0
    D0, R0 = SS.decide_after_fire, SS.rule_holds                 # a rule that ADDS a stop: the theta_added assert
    try:
        SS.decide_after_fire = lambda v, res, it, *z: ((("stop", "theta") if res == (None, None) and it >= 2 else res),
                                                       None, None)
        SS.rule_holds = lambda *z: True
        try:
            for rej, dt in MARCHES:
                march("T1", rej, dt, check=True, gain=GAIN_ACT)
            raise RuntimeError("an added theta stop was not caught")
        except AssertionError as ex:
            assert "theta_added" in str(ex), ex
    finally:
        SS.decide_after_fire, SS.rule_holds = D0, R0
    print("ok (3) T1 / T2 / T3 with the child's asserts on: 0 violations, no gate open after a fire, theta_added 0, "
          "every change a removal; every logged pass obeys the rule; the scheme's attempt log agrees pass for pass; "
          "(passes after a fire, decisions changed, theta stops there) = %s; a forced gate after a fire and an added "
          "theta stop raise under --check" % summ)


# ------------------------------------------------------------------------------------------------ (4) the file side
PC = ("step", "solve", "kind", "k", "net_on", "d", "D", "nd_stop", "q_stop", "q_D", "q_phi", "e_ref", "theta", "stop",
      "reject")


def prow(step, solve, k, net=0, d=1.0, D=None, nd=None, qs=None, qD=None, qphi=None, e=1.0, stop="", reject="",
         kind="full"):
    D = d if D is None else D
    return dict(step=str(step), solve=str(solve), kind=kind, k=str(k), net_on=str(net), d=repr(d), D=repr(D),
                nd_stop=repr(D if nd is None else nd), q_stop=("" if qs is None else repr(qs)),
                q_D=("" if qD is None else repr(qD)), q_phi=("" if qphi is None else repr(qphi)), e_ref=repr(e),
                theta="0.1", stop=stop, reject=reject)


def synth():
    rows = [prow(0, 0, 0, d=2.0), prow(0, 0, 1, d=1.0, qD=0.5), prow(0, 0, 2, d=0.5, qD=0.5),
            prow(0, 0, 3, net=1, d=0.3, D=0.2, qphi=0.6), prow(0, 0, 4, d=0.05, nd=0.05, qs=0.1, stop="theta"),
            prow(1, 1, 0, d=1.0), prow(1, 1, 1, d=2.0, qD=2.0), prow(1, 1, 2, d=0.6), prow(1, 1, 3, net=1, d=0.5, D=0.3,
                                                                                                qphi=0.83),
            prow(1, 1, 4, d=0.2, nd=0.2, qs=0.4), prow(1, 1, 5, d=1e-11, stop="floor"),
            prow(1, 2, 0, kind="piece", d=1.0), prow(2, 3, 0, d=1.0), prow(2, 3, 1, d=0.5, D=0.4, qD=0.4),
            prow(2, 3, 2, d=0.04, D=0.04, qs=0.1, stop="theta")]
    log = [dict(scheme="1", attempt="1", k="4", nd=repr(0.05), q_g=repr(0.6), before="stop:theta", after="stop:theta",
                changed="0"),
           dict(scheme="1", attempt="2", k="4", nd=repr(0.2), q_g=repr(0.83), before="None:None", after="None:None",
                changed="0")]
    return rows, log


def test_files(root):
    rows, log = synth()
    p = os.path.join(root, "passes.csv")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PC)
        w.writeheader()
        w.writerows(rows)
    C = SS.check_afterfire
    assert C(rows, log, "off", FAC)["ok"] and C(rows, log, "T1", FAC)["ok"], C(rows, log, "T1", FAC)
    assert C(rows, log, "T3", FAC)["ok"]                 # 0.05 <= 0.1: stop (T3 holds); 0.2 > 0.1: no stop
    assert not C(rows, log, "T2", FAC)["ok"]             # a theta stop after a fire under T2
    bad = [dict(log[0], nd=repr(0.051)), log[1]]
    assert not C(rows, bad, "off", FAC)["ok"]
    bad = [dict(log[0], q_g=repr(0.61)), log[1]]
    assert not C(rows, bad, "off", FAC)["ok"]
    assert not C(rows, log[:1], "off", FAC)["ok"]        # count mismatch
    r2 = [dict(r) for r in rows]
    r2[4]["nd_stop"] = repr(0.09)                        # F(0.6) 0.09 = 0.135 > 0.1: T1 fails; 0.09 <= 0.1: T3 holds
    l2 = [dict(log[0], nd=repr(0.09)), log[1]]
    assert not C(r2, l2, "T1", FAC)["ok"] and C(r2, l2, "T3", FAC)["ok"]
    r3 = [dict(r) for r in rows]
    r3[9]["nd_stop"] = repr(0.03)                        # rhem3 did not stop: no stop is right for T1 and T3 alike
    l3 = [log[0], dict(log[1], nd=repr(0.03))]          # (T3's 0.03 <= 0.1 holds; a variant never adds a stop)
    assert C(r3, l3, "T1", FAC)["ok"] and C(r3, l3, "T3", FAC)["ok"]
    l3r = [log[0], dict(log[1], nd=repr(0.03), before="stop:theta", changed="1")]   # rhem3 stopped, the stop removed:
    assert C(r3, l3r, "T1", FAC)["ok"] and not C(r3, l3r, "T3", FAC)["ok"]          # F(0.83) 0.03 = 0.146 > 0.1: T1 ok;
                                                                                    # T3 0.03 <= 0.1 holds -> a problem
    r4 = [dict(r) for r in rows]
    r4[9].update(nd_stop=repr(0.01), stop="theta")       # a theta stop where rhem3 did not stop: added
    l4 = [log[0], dict(log[1], nd=repr(0.01), after="stop:theta", changed="1")]
    for v in ("off", "T1", "T3"):                        # (F(0.83) 0.01 = 0.049 <= 0.1: the T1 / T3 tests hold)
        x = C(r4, l4, v, FAC)
        assert not x["ok"] and any("theta stop added" in q for q in x["problems"]), (v, x)
    s = SS.stop_stats(p)
    assert (s["full_accepted_rows"], s["stop_theta"], s["stop_floor"], s["theta_after_fire"], s["theta_after_accel"]) == \
        (3, 2, 1, 1, 1), s
    assert s["redone_in_pieces_steps"] == 1 and s["accepted_full_fired"] == 2
    assert s["ppafs_after_first_fire"] == (1 + 2) / 2.0, s
    assert s["med_q_stop_after_fire"] == 0.1 and s["med_q_g_after_fire"] == 0.6
    assert s["med_d0"] == 1.0 and s["share_rate1_gt1"] == 1 / 3.0 and s["n_rate1"] == 3, s
    assert abs(s["med_last_d_over_eref"] - 0.04) < 1e-15, s
    lg = [dict(scheme=1, attempt=1, k=4, after="stop:theta", before="None:None", changed=1),
          dict(scheme=1, attempt=2, k=4, after="None:None", before="stop:theta", changed=1),
          dict(scheme=1, attempt=2, k=6, after="stop:theta", before="stop:theta", changed=0),
          dict(scheme=1, attempt=3, k=5, after="None:None", before="None:None", changed=0)]
    fc = SS.afterfire_counts(lg)
    assert (fc["af_attempts"], fc["af_attempts_stopped"], fc["af_attempts_not_stopped"], fc["af_passes_stopped"],
            fc["af_theta_removed"], fc["af_theta_added"]) == (3, 2, 1, 2, 1, 1), fc
    lp = os.path.join(root, "log.csv")
    SS.write_log(lp, [dict(k=3, nd=0.1, q_g=None, after="stop:theta")])
    back = SS.read_log(lp)
    assert back[0]["k"] == "3" and back[0]["q_g"] == "" and back[0]["after"] == "stop:theta" and list(back[0]) == list(SS.AF_COLS)
    print("ok (4) check_afterfire (ok, wrong |d|, wrong q_g, count, T2 stop, T1 / T3 test failures, T3 removal although "
          "the test holds, an added theta stop; no stop where rhem3 did not stop is ok), stop_stats, afterfire_counts, "
          "the log csv")


# ------------------------------------------------------------------------------------------------ (5) the laptop copy
def test_real():
    if not LANE:
        print("ok (5) SKIPPED: the laptop copy of the C2 passes.csv is not here (record only)")
        return
    p = os.path.join(LANE[0], "C2_AL1_ALT_g0p4_exiton_KHk0p0336_64_N0192_passes.csv")
    s = SS.stop_stats(p)
    assert (s["full_accepted_rows"], s["stop_theta"], s["theta_after_fire"]) == (124, 123, 121), s
    assert abs(s["med_last_d_over_eref_after_fire"] - 0.5507) < 5e-4 and abs(s["med_q_stop_after_fire"] - 0.08427) < 5e-5, s
    assert s["redone_in_pieces_steps"] == 65
    print("ok (5) stop_stats on C2 KHk0p0336_64 N 192 == FROM_LANE_069 fact 5: 124 accepted, 123 theta, 121 after a fire, "
          "last |d| / e_ref %.3f, q_stop %.3f; passes after the first fire %.2f per accepted fired attempt (%d)" % (
              s["med_last_d_over_eref_after_fire"], s["med_q_stop_after_fire"], s["ppafs_after_first_fire"],
              s["accepted_full_fired"]))


# ------------------------------------------------------------------------------------------------ (6) plan
def test_plan(root):
    night = os.path.join(root, "night")
    a = argparse.Namespace(night=night, sc="sc", j2="j2r2", cf=None, cpus=16, sub="sstop")
    H = SS.job_dir(a)
    P = SS.plan(a, H)
    assert len(P) == 84 and len({x[0] for x in P}) == 84
    assert [x[1] for x in P].count("A1") == [x[1] for x in P].count("A2") == [x[1] for x in P].count("A3") == 28
    bases = {x[1]: x[6] for x in P}
    assert len(set(bases.values())) == 3 and all(b.startswith(os.path.join(H, "runs")) for b in bases.values())
    for tid, aid, c, N, cmd, env, base in P:
        assert cmd[2] == os.path.join(SS.CODE, "j4_ss.py") and cmd[3] == "run"
        i = cmd.index
        assert cmd[i("--arm") + 1] == "LIN_ALT_g0.4" and cmd[i("--exit") + 1] == "on"
        assert cmd[i("--stencil") + 1] == "A-L1" and cmd[i("--cf") + 1] == os.path.join(night, "j4a", "cf")
        assert cmd[i("--child") + 1] == "sc" and cmd[i("--variant") + 1] == SS.ARM_SS[aid][3]
        assert "--check" not in cmd and "--max-steps" not in cmd
        assert cmd[i("--out-root") + 1].startswith(base)
        x = SS.parser().parse_args(cmd[3:])
        assert x.variant in ("T1", "T2", "T3") and x.N == N and x.case == c and x.lin.endswith("lin_W.npz")
    W = SS.smoke_items(a, H)
    keys = [k for w in W for k, *_ in w]
    assert keys == ["hn_ONE_g0.5", "ssoff_ONE_g0.5", "hn_ONE_g0.4", "ssoff_ONE_g0.4", "sc_C2", "ssoff_C2", "A1", "A2",
                    "A3"], keys
    for w in W:
        for key, cmd, env, c, N, role in w:
            assert "--max-steps" in cmd and cmd[cmd.index("--max-steps") + 1] == "3"
            assert cmd[cmd.index("--out-root") + 1].startswith(os.path.join(H, "smoke"))
            if role in ("off", "arm"):
                assert cmd[2].endswith("j4_ss.py") and "--check" in cmd
            if key.startswith("ssoff_ONE"):
                assert cmd[cmd.index("--stencil") + 1] == SC.LADDER and cmd[cmd.index("--variant") + 1] == "off"
                assert (c, N) == SC.SMOKE_C0
            if key in ("sc_C2", "ssoff_C2", "A1", "A2", "A3"):
                assert (c, N) == SS.SMOKE_RUNG
            if key == "sc_C2":
                assert cmd[2].endswith("j4_sc.py") and "--variant" not in cmd
            if key.startswith("hn_"):
                assert cmd[2].endswith("hn_inloop.py")
    for r in SS.reads(a):
        b = argparse.Namespace(**dict(vars(a)))
        try:
            SS.out_guard(b, r)
            raise RuntimeError("out_guard let %s through" % r)
        except SystemExit as ex:
            assert ex.code == 2
    try:
        SS.out_guard(a, os.path.join(night, "sstop2"))
        raise RuntimeError("out_guard let a folder other than NIGHT/sstop through")
    except SystemExit as ex:
        assert ex.code == 2
    os.makedirs(H, exist_ok=True)
    SS.out_guard(a, H)
    try:
        SS.ref_guard(a)
        raise RuntimeError("ref_guard passed without S-cheap")
    except SystemExit as ex:
        assert ex.code == 2
    for d in (os.path.join(night, "sc", "done"), os.path.join(night, "sc", "report"), os.path.join(night, "j2r2", "runs")):
        os.makedirs(d, exist_ok=True)
    open(os.path.join(night, "sc", "done", "DONE"), "w").write("x")
    open(os.path.join(night, "sc", "report", "sc_table_A.csv"), "w").write("x")
    SS.ref_guard(a)
    for bad in (["run", "--variant", "T4"], ["run", "--stencil", "C-5"], ["run", "--child", "sc5"]):
        try:
            SS.parser().parse_args(bad)
            raise RuntimeError("parsed %s" % bad)
        except SystemExit:
            pass
    print("ok (6) plan: 84 runs (A1 T1, A2 T2, A3 T3 x 28), this file as the script with S-cheap's arguments + --child "
          "sc --variant, run folders under NIGHT/sstop; smoke items (two identity pairs, C2 vs off, T1 / T2 / T3 with "
          "--check, three steps); out_guard (every read folder, not NIGHT/sstop); ref_guard; arguments")


def main():
    root = tempfile.mkdtemp(prefix="j4ss_test_")
    try:
        test_rule()
        test_off()
        test_variants()
        test_files(root)
        test_real()
        test_plan(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("ALL OK")


if __name__ == "__main__":
    main()
