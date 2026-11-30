"""test_j4_sx.py -- laptop tests of the solver job's own parts (TO_LANE_012 Part B) on the REAL rhem3 / hermlocked /
eq_passes / hn_inloop modules, with the numpy toy problem of integrators/tests (no jax solver, CPU):
 (1) THE RECORDER DOES NOT CHANGE THE ITERATION: the locked scheme with eq_passes' 'corr' loop (the path of LIN and of
     the HERM-through-I1 run), marched with hn_inloop's own recorder (the J2-fast run) and with j4_sxrec.RecX in its
     pass hook plus the step wrapper (the recording run): final state,
     counters, ledger, error log, v3 counters, pass sequences, pieces, accepted states identical (the tests' own
     comparison, test_rhem3_phi_pretest.same), for a zero correction (I1) and for a firing correction
 (2) what the recorder wrote: one row per pass, its S norm == the solver's, lambda / cos == numpy on the kept fields,
     gate flags, exit-rule prediction, ledger increments, classes, the field sample, the HERM-side sample (same steps,
     same pass window), the size report and the trimming rule
 (3) S-X0 reader on synthetic rate trajectories (and on FROM_LANE_009's real table when it is at hand: 34 attempts)
 (4) S-X3 storage: pack -> npz -> load_after_fire gives back the iterates and the targets
 (5) the plan of S-record: 12 runs, HERM recording after its stencil sibling, the held-out rung, the fired-step choice
 (6) S-X4 (j4_hyb.py): its loop with both additions off == eq_passes' 'corr' loop, with Anderson from the start ==
     eq_passes' 'aa:1' arm, bit for bit; HYB and GRACE follow their rule
 (7) the plan of S-quick: 39 runs
    python -B test_j4_sx.py"""
import json
import math
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402
import j4_sx as SX  # noqa: E402  (imports hn_inloop: the tree root and the solver folders on sys.path, no jax)
import j4_sx0 as X0  # noqa: E402
import j4_sxrec as XR  # noqa: E402

HI = SX.HI
TESTS = os.path.join(HI.SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
import eq_passes as EP  # noqa: E402

G10P = dict(preset="g10p")
assert "jax" not in sys.modules, "the solver job's modules imported jax"


class ToyCorr(HI.LinCorr):
    """hn_inloop.LinCorr's gate and fire rule (inherited, unchanged) with a toy correction c = -0.45 d (numpy toy)"""

    gain = -0.45

    def __init__(self, mode, g, rec):                    # noqa: super().__init__ imports jax (as LazyLinCorr)
        self.mode, self.g, self.rec = mode, float(g), rec
        self.fired, self.last_fire = False, None
        self.cnt = dict(fires=0, gate_open=0, no_dprev=0)

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        if self.mode == "zero":
            return None, dict(identity_zero=True)
        c = self.gain * d
        self.fired, self.last_fire = True, it
        self.cnt["fires"] += 1
        if self.rec is not None:
            self.rec.note_fire(it, qg, nd, float(sch.p.norm(c)))
        return c, dict(lin=True)

    def charge(self, sch, n):
        sch._V("axpy", n, 2)


def factory(mode, rec_cls=None, box=None, g=0.0):
    """the locked toy scheme with the 'corr' loop; rec_cls: record with it exactly as hn_inloop.run_one hooks its Rec"""
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            rec = rec_cls(False, None, None) if rec_cls is not None else None
            EP.install_corr(s, ToyCorr(mode, g, rec))
            HL.install(s, HL.FLAGS_LOCK6)
            if rec is not None:
                n = [-1]
                rec.rec = types.SimpleNamespace(cur=None, step_i=-1)
                step0 = s.step

                def step(S, dt, tight=False):            # nof's step counter stand-in (record only)
                    n[0] += 1
                    rec.rec.step_i = n[0]
                    return step0(S, dt, tight=tight)
                s.step = step
                XR.wrap_step(s)
                box.update(rec=rec, sch=s)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def hook_of(box):
    def hook(ev):
        box["rec"].handle(box["sch"], ev)
    return hook


def test_recorder(root):
    RecX = XR.make_recx(HI.Rec)
    RecX.g = 0.0
    n_att, n_fire = 0, 0
    for mode in ("zero", "ONE"):
        for rej, dt in (((), 0.05), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1)):
            b0 = {}                                      # the J2-fast run: hn_inloop's own recorder in the hook
            base = TP.march(factory(mode, HI.Rec, b0), G10P, dt, reject=rej, hook=hook_of(b0))
            box = {}
            x = TP.march(factory(mode, RecX, box), G10P, dt, reject=rej, hook=hook_of(box))
            ok, why = TP.same(base, x)
            assert ok, (mode, dt, why)
            rec = box["rec"]
            assert not rec.x_err and not rec.err, (rec.x_err, rec.err)
            full = [r for r in rec.x_pass if r["kind"] == "full"]
            assert len(full) == sum(len(a_) for att in x[2].att for a_ in att) > 0
            assert rec.x_dev < 1e-12, rec.x_dev              # the recorder's S norm == the solver's own number
            assert len([a_ for a_ in rec.x_att if a_["kind"] == "full"]) == len(rec.rows)     # == hn_inloop's own rows
            fires = sum(1 for r in full if r["fire"])
            assert fires == box["sch"].eq_cnt.get("corr_calls", 0) and (fires == 0 or mode == "ONE")
            n_fire += fires
            for r in full:
                assert r["G1"] == (r["k"] >= 2) and r["floor_nu"] > 0 and "ledger" in r and "solves" in r
                if r["fire"]:
                    assert r["G1"] and r["G2"] and r["G3"] and r["G4"] and abs(r["cos_c_d"] + 1.0) < 1e-12
                    assert abs(r["nc"] - 0.45 * r["nd"]) < 1e-12 * r["nd"]
                if r["k"] >= 2 and r["q"] is not None and r["act"] is None:
                    assert "exit_passes_needed" in r and r["exit_budget"] == box["sch"].r4_exit_budget
            n_att += len(rec.x_att)
    assert n_fire > 0
    # ---- content, on one run with fires
    box = {}
    x = TP.march(factory("ONE", RecX, box), G10P, 0.1, reject=(1,), hook=hook_of(box))
    rec = box["rec"]
    led = {}
    for r in rec.x_pass:
        for k, v in json.loads(r["ledger"]).items():
            led[k] = led.get(k, 0) + v
    tot = {str(k): v for k, v in box["sch"].led.counts.items()}
    assert led and all(v <= tot.get(k, 0) + 1e-9 for k, v in led.items())
    att = [a_ for a_ in rec.x_att if a_["kind"] == "full"]
    assert all(a_["dt"] is not None and a_["n_u0_minus_un"] >= 0 for a_ in att if a_["step"] is not None)
    cl = {c: sum(1 for a_ in att if c in a_["classes"].split("|")) for c in XR.CLASSES}
    assert sum(cl.values()) > 0, cl
    for k in rec.x_keep:                                 # lambda / cos of the csv == numpy on the kept fields
        rows = [r for r in rec.x_pass if r["step"] == k["step"] and r["attempt"] == k["attempt"] and r["kind"] == "full"]
        assert len(rows) == len(k["d"]) and k["un"] is not None
        for j in range(1, len(rows)):
            d, dp = np.asarray(k["d"][j], np.float64), np.asarray(k["d"][j - 1], np.float64)
            assert abs(rows[j]["lam"] - float(d @ dp / (dp @ dp))) < 1e-5 * abs(rows[j]["lam"]) + 1e-12
            assert abs(rows[j]["cos"] - float(d @ dp / math.sqrt((dp @ dp) * (d @ d)))) < 1e-5
        if k["fire_k"] is not None:
            assert np.allclose(k["c"], -0.45 * k["d"][k["fire_k"]], rtol=1e-6) and k["u_fire"] is not None
    d1 = os.path.join(root, "lin")
    rec.dump(d1, dict(case="toy", N=1, arm="LIN_ONE_g0.0", exit="on"))
    for f in ("sx2_passes.csv", "sx2_attempts.csv", "sx2_size_report.json", "sx2_sample.json", "sx2_info.json",
              "rate_trajectories.csv"):
        assert os.path.exists(os.path.join(d1, f)), f
    sj = json.load(open(os.path.join(d1, "sx2_sample.json")))
    info = json.load(open(os.path.join(d1, "sx2_info.json")))
    assert sj["steps"] and len(os.listdir(os.path.join(d1, "sx2_fields"))) == len(rec.x_keep) and info["not_reachable"]
    # ---- the HERM side: same steps, the stencil run's pass window, never changes the iteration either
    RecH = XR.make_recx(HI.Rec)
    RecH.g, RecH.sample_from = 0.0, os.path.join(d1, "sx2_sample.json")
    b0 = {}
    base = TP.march(factory("zero", HI.Rec, b0), G10P, 0.1, reject=(1,), hook=hook_of(b0))
    box = {}
    y = TP.march(factory("zero", RecH, box), G10P, 0.1, reject=(1,), hook=hook_of(box))
    assert TP.same(base, y)[0]
    rh = box["rec"]
    assert not rh.x_err and {k["step"] for k in rh.x_keep} <= set(sj["steps"]) and rh.x_keep
    for k in rh.x_keep:
        fk = sj["fire_k"].get(str(k["step"]))
        assert len(k["d"]) <= ((fk + 2) if fk is not None else 3) + 1
    # ---- size rule: above the share -> 10 per class, then trimmed to fit
    RecX.budget_bytes = 1.0
    d2 = os.path.join(root, "tiny")
    rec.dump(d2, dict(case="toy", N=1, arm="x", exit="on"))
    rp = json.load(open(os.path.join(d2, "sx2_size_report.json")))
    assert rp["per_class_cap"] == XR.CAP_LOW and rp["attempts_written"] == 0 and rp["dropped_to_fit"] > 0
    RecX.budget_bytes = 20e9 / 6
    assert XR.classify(3, 5, False, 0.5) == ["R"] and XR.classify(3, 6, True, 1.2) == ["S2", "Q1"]
    assert XR.classify(3, 5, True, None) == ["S1"] and XR.classify(None, 9, True, 0.9) == [] and XR.classify(2, 3, True, 0.4) == []
    assert XR.gate_flags(2, 0.6, 0.5) == dict(G1=True, G2=True, G3=True, G4=True)
    assert XR.gate_flags(1, 3.0, 0.5) == dict(G1=False, G2=True, G3=True, G4=False)
    assert XR.gate_flags(4, None, 0.5) == dict(G1=True, G2=False, G3=False, G4=False)
    print("ok (1) the recorder does not change the iteration (8 marches x zero / firing correction + the HERM-side run): "
          "bit for bit; (2) %d attempts recorded: norms, rates, gate, fire, tests, ledger, classes %s, field sample, "
          "size rule" % (n_att, cl))


def hyb_factory(mode, variant, g=0.0, budget=None, gain=None):
    """the locked toy scheme with: 'corr' = eq_passes' own loop; 'aa' = eq_passes' Anderson arm; else j4_hyb's loop"""
    import j4_hyb as HY

    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            corr = ToyCorr(mode, g, None)
            if gain is not None:
                corr.gain = gain                         # a harmful correction (GRACE's test: rates above 1 after it)
            if variant == "corr":
                EP.install_corr(s, corr)
            elif variant == "aa":
                EP.install(s, "aa:1")
            elif variant == "aa_from_start":
                s._passes_v3 = HY.make_passes(s, corr, aa_from_start=True)
            elif variant == "PLAIN":
                s._passes_v3 = HY.make_passes(s, corr)
            elif variant == "PLAIN_install":
                HY.install(s, corr, "PLAIN")
            else:
                HY.install(s, corr, variant)
            HL.install(s, HL.FLAGS_LOCK6)
            if budget is not None:
                s.r4_exit_budget = budget
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def test_hyb():
    """S-X4's loop (j4_hyb.make_passes) against eq_passes on the toy: with both additions off it is the 'corr' loop, with
    Anderson from the start it is the 'aa:1' arm, bit for bit; HYB and GRACE do what their rule says"""
    import j4_hyb as HY
    runs_ = (((), 0.05), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1))
    na, nfire, ng = 0, 0, 0
    for rej, dt in runs_:
        for mode in ("zero", "ONE", "ALT"):
            a_ = TP.march(hyb_factory(mode, "corr"), G10P, dt, reject=rej)
            b_ = TP.march(hyb_factory(mode, "PLAIN"), G10P, dt, reject=rej)
            ok, why = TP.same(a_, b_)
            assert ok, ("PLAIN vs corr", mode, dt, why)
        a_ = TP.march(hyb_factory("zero", "aa"), G10P, dt, reject=rej)
        b_ = TP.march(hyb_factory("zero", "aa_from_start"), G10P, dt, reject=rej)
        ok, why = TP.same(a_, b_)
        assert ok, ("aa_from_start vs aa:1", dt, why)
        assert b_[0].eq_cnt["aa_pass"] == a_[0].eq_cnt["aa_pass"] > 0
        h = TP.march(hyb_factory("ONE", "HYB"), G10P, dt, reject=rej)
        one = TP.march(hyb_factory("ONE", "corr"), G10P, dt, reject=rej)
        assert bool(np.all(np.isfinite(np.asarray(h[1]["u"]))))
        assert h[0].hyb_cnt["fires"] <= one[0].eq_cnt.get("corr_calls", 0) + h[0].hyb_cnt["fires"]
        for att in h[2].attfull:
            for at in att:
                ps = at["passes"]
                fk = [e["k"] for e in ps if e.get("net_on")]
                assert len(fk) <= 1                                   # the stencil fires once
                for e in ps:
                    if e.get("aa"):
                        assert fk and e["k"] >= fk[0] + 2             # Anderson only from the second pass after the fire
                        na += 1
                    if fk and e["k"] == fk[0] + 1:
                        assert not e.get("aa") and not e.get("net_on")   # the pass after the fire is plain
                nfire += len(fk)
        assert h[0].hyb_cnt["aa_pass"] == h[0].eq_cnt["aa_pass"]
        # GRACE with a small budget: rejections for the budget / rate > 1 on the two passes after the fire are not applied
        for bud, gain in ((None, None), (3, None), (None, 0.9), (2, 0.9)):
            gr = TP.march(hyb_factory("ONE", "GRACE", budget=bud, gain=gain), G10P, dt, reject=rej)
            assert bool(np.all(np.isfinite(np.asarray(gr[1]["u"]))))
            for att in gr[2].attfull:
                for at in att:
                    ps = at["passes"]
                    fk = [e["k"] for e in ps if e.get("net_on")]
                    for e in ps:
                        if e.get("grace"):
                            assert fk and fk[0] < e["k"] <= fk[0] + 2 and e["grace"] in ("rate_gt1", "pass_budget")
                            assert e.get("reject") is None
                            ng += 1
                        if e.get("reject") in ("rate_gt1", "pass_budget") and fk:
                            assert not (fk[0] < e["k"] <= fk[0] + 2)
            assert gr[0].hyb_cnt["grace_rate_gt1"] + gr[0].hyb_cnt["grace_pass_budget"] == sum(
                1 for att in gr[2].attfull for at in att for e in at["passes"] if e.get("grace"))
    assert nfire > 0 and na > 0 and ng > 0, (nfire, na, ng)
    assert HY.ARMS == dict(HYB=dict(aa_after=2, grace=0), GRACE=dict(aa_after=None, grace=2),
                           PLAIN=dict(aa_after=None, grace=0))
    import j4_sq as SQ
    assert set(SQ.TAG) == set(HY.ARMS)                    # every arm the S-quick child can be asked for is installable
    a_ = TP.march(hyb_factory("ONE", "corr"), G10P, 0.1, reject=(1,))
    b_ = TP.march(hyb_factory("ONE", "PLAIN_install"), G10P, 0.1, reject=(1,))
    assert TP.same(a_, b_)[0]
    print("ok (6) S-X4 loop: additions off == eq_passes 'corr' loop (zero / ONE / ALT) and Anderson from the start == "
          "eq_passes 'aa:1', bit for bit; HYB: one fire, a plain pass, then Anderson (%d fires, %d Anderson passes); GRACE: "
          "%d rejections not applied, only on the two passes after the fire" % (nfire, na, ng))


def test_sq_plan(root):
    import j4_sq as SQ
    a = types.SimpleNamespace(night=os.path.join(root, "night"), j2="j2r2", cpus=16)
    P = SQ.plan(a, os.path.join(a.night, "sq"))
    assert len(P) == 12 + 27 and len({p[0] for p in P}) == 39
    for tid, arm, c, N, cmd, env, base in P:
        assert cmd[cmd.index("--exit") + 1] == "on" and os.path.abspath(base).startswith(os.path.abspath(a.night))
        if arm in ("HYB", "GRACE"):
            assert cmd[2].endswith("j4_sq.py") and cmd[cmd.index("--arm") + 1] == "LIN_ONE_g0.4" and cmd[cmd.index("--sx4") + 1] == arm
        else:
            assert cmd[2].endswith("hn_inloop.py") and cmd[cmd.index("--arm") + 1] == arm and "--sx4" not in cmd
    s4 = {(arm, c, N) for _, arm, c, N, _, _, _ in P if arm in SQ.SX4_ARMS}
    assert len(s4) == 27 and ("HYB", "KHk0p0336_64", 203) in s4 and ("LIN_ALT_g0.4", "TGVk0p252_64", 156) in s4
    assert {(arm, c) for _, arm, c, N, _, _, _ in P if arm.startswith("LIN_ONE_g0.")} == {
        (x, c) for x in ("LIN_ONE_g0.3", "LIN_ONE_g0.2") for c in ("TGVk0p2_64", "KHr_64")}
    row = dict(C=50.0, C_ops=60.0, C_without_fire=40.0, pps_with_start=5.0, ppafs=4.0, eps=1.1e-8)
    SX.ratios(row, dict(ok=True, C=100.0, pps_with_start=10.0, ppafs=16.0, eps=1.0e-8, q=0.8, steps_fell_back=3))
    assert (row["r_C"], row["r_C_ops"], row["r_C_without_fire"], row["r_N"], row["r_ppafs"]) == (0.5, 0.6, 0.4, 0.5, 0.25)
    assert abs(row["r_eps"] - 1.1) < 1e-12 and SX.ratios(dict(C=1.0), dict(ok=False))["ref_status"]
    r = SX.ref_row(a, os.path.join(a.night, "sq"), "HERM", "TGVk0p2_64", 156)
    assert r["ok"] is False and r["label"] == "ladder"
    print("ok (7) S-quick plan: 39 runs (12 S-X1, 27 S-X4: ALT 0.4, HYB, GRACE on nine rungs), exit rule on; ratios; a "
          "ladder run that is missing is named")


def _traj(case, N, arm, step, ok, reason, fires, q):
    return dict(case=case, N=str(N), arm=arm, exit="on", step=str(step), attempt="main", h="0.01", passes=str(len(q)),
                k_stop=str(len(q) - 1), ok=str(ok), reason=reason, q=json.dumps(q), nd=json.dumps([1e-8] * len(q)),
                fires=json.dumps([dict(k=k, q_gate=0.7, nd=1e-8, nc=5e-9) for k in fires]), n_fires=str(len(fires)))


def test_sx0():
    ref = [_traj("TGVk0p2_64", 156, "LIN_ONE_g0.5", 3, False, "rate_gt1", [3], [None, 0.4, 0.6, 0.7, 1.2]),
           _traj("TGVk0p2_64", 156, "LIN_ONE_g0.5", 4, True, "floor", [3], [None, 0.4, 0.6, 0.7, 0.1]),
           _traj("TGVk0p2_64", 156, "LIN_ONE_g0.5", 5, False, "pass_budget", [], [None, 0.9, 0.95]),
           _traj("KHr_64", 215, "LIN_ONE_g0.5", 9, False, "pass_budget", [2], [None, 0.5, 0.9, 0.98])]
    arms = {"LIN_ALT_g0.5": [_traj("TGVk0p2_64", 156, "LIN_ALT_g0.5", 3, True, "floor", [3, 5], [None, .4, .6, .7, .9, .5, .1])],
            "LIN_ONE_g0.4": [_traj("KHr_64", 215, "LIN_ONE_g0.4", 9, False, "rate_gt1", [2], [None, 0.5, 0.9, 1.1])]}
    costs = {"LIN_ALT_g0.5": {("TGVk0p2_64", 156, 3): dict(C_step="80.5", C_accepted_attempt="70", C_rejected_attempts="0",
                                                         C_fallback_pieces="0", outcome="full")}}
    out, summ, n = X0.table(ref, arms, costs)
    assert n == 2 and len(out) == 2 * 3
    a_ = [r for r in out if r["arm"] == "LIN_ALT_g0.5" and r["step"] == 3][0]
    assert a_["accepted"] and a_["passes"] == 7 and a_["fire_k"] == "3|5" and a_["C_step"] == 80.5
    b_ = [r for r in out if r["arm"] == "LIN_ALT_g0.5" and r["step"] == 9][0]
    assert b_["status"].startswith("no attempt") and b_["cost_status"].startswith("no step cost")
    s = [r for r in summ if r["arm"] == "LIN_ALT_g0.5" and r["case"] == "all"][0]
    assert (s["attempts"], s["found"], s["accepted"], s["steps_priced"], s["C_step_sum"]) == (2, 1, 1, 1, 80.5)
    s = [r for r in summ if r["arm"] == "LIN_ONE_g0.4" and r["case"] == "all"][0]
    assert s["rejected_rate_gt1"] == 1 and s["accepted"] == 0
    real = os.environ.get("J4_REAL_TRAJ") or os.path.join(os.path.expanduser("~"), "Downloads", "HERMES_overnight_20261129",
                                                          "FROM_LANE_009_rate_trajectories_j2fast.csv")
    msg = "the real table is not at hand here"
    if os.path.exists(real):
        rows = [r for r in JC.read_csv(real) if r["arm"] == "LIN_ONE_g0.5"]
        rej = X0.rejected_after_fire(rows)
        assert len(rej) == X0.N_EXPECT == 34 and sum(1 for r in rej if r["reason"] == "rate_gt1") == 26
        fs = SX.fire_stats([r for r in rows if r["case"] == "TGVk0p2_64" and r["N"] == "175"])
        assert fs["attempts_fired"] == 169 and fs["fire_k_median"] == 3.0 and abs(fs["rate_at_fire_median"] - 0.590) < 5e-4
        msg = "FROM_LANE_009's real table: 34 attempts (26 rate > 1, 8 budget); TGVk0p2_64 N 175: 169 fired, k = 3, rate 0.590"
    print("ok (3) S-X0 reader: fired-then-rejected attempts looked up per arm, missing runs / costs named; %s" % msg)


def test_sx3_storage(root):
    rng = np.random.default_rng(0)
    shp = (5, 6, 6, 6)
    us = rng.normal(size=shp)
    u = us + 1e-6 * rng.normal(size=shp)
    c = 3e-7 * rng.normal(size=shp)
    keep, ks, dts, truth = {}, [3, 4, 5], [], []
    dprev = 1e-6 * rng.normal(size=shp)
    Dprev = dprev
    for j, k in enumerate(ks):
        d = 1e-6 * rng.normal(size=shp) * 0.5 ** j
        dt = d * (1 + 1e-3 * rng.normal(size=shp))
        D = d + c if j == 0 else d
        keep[k] = dict(u=u.copy(), d=d, D=D, c=c if j == 0 else None, d_prev=dprev, D_prev=Dprev)
        truth.append(dict(u=u.copy(), e=us - u - dt, d_prev=dprev, D_prev=Dprev))
        dts.append(dt)
        u, dprev, Dprev = u + D, d, D
    p = os.path.join(root, "step00007.npz")
    np.savez(p, step=7, ks=np.array(ks), **SX.pack(us, us * 0.9, keep, ks, dts))
    got = SX.load_after_fire(p)
    assert [g["label"] for g in got] == list(SX.LABELS) and [g["k"] for g in got] == ks
    for g, t in zip(got, truth):
        assert np.max(np.abs(g["u"] - t["u"])) < 1e-12                       # iterates rebuilt from float32 updates
        assert np.max(np.abs(g["e"] - t["e"])) < 2e-7 * np.max(np.abs(t["e"]))
        assert np.allclose(g["d_prev"], t["d_prev"], rtol=1e-6, atol=0) and np.allclose(g["D_prev"], t["D_prev"], rtol=1e-6,
                                                                                    atol=1e-14)
    assert got[0]["c"] is not None and got[1]["c"] is None
    per = sum(v.nbytes for v in SX.pack(us, us, keep, ks, dts).values()) / float(np.prod(shp))
    assert per == 3 * 8 + 8 * 4                                              # 3 float64 + 8 float32 fields per attempt
    worst = 6 * SX.SX3_N * per * 5 * 64 ** 3 / 1e9
    assert worst < SX.SX3_GB, worst
    print("ok (4) S-X3 storage: iterates, targets, d_prev / D_prev rebuilt from the file; worst case %.1f GB for 360 "
          "records (limit %.0f GB)" % (worst, SX.SX3_GB))


def test_plan(root):
    import hl_driver as D
    night = os.path.join(root, "night")
    for c, N in SX.rungs():
        d = D.run_folder(os.path.join(night, "j2r2", "runs", HI.tag_of(SX.LIN5, "on"), "a1_0_1"), HI.ARM, c, N)
        os.makedirs(os.path.join(d, "hl_records"))
        open(os.path.join(d, "hl_records", "runs.csv"), "w").write("x\n")
        JC.write_csv(os.path.join(d, "rate_trajectories.csv"), [
            _traj(c, N, SX.LIN5, s, True, "floor", [3] if s % 2 else [], [None, 0.5, 0.6, 0.7, 0.1]) for s in range(100)])
    a = types.SimpleNamespace(night=night, j2="j2r2", cpus=16)
    H = os.path.join(night, "sx")
    P = SX.plan(a, H)
    ids = [p[0] for p in P]
    assert len(P) == 12 and len(set(ids)) == 12
    assert sum(1 for i in ids if i.startswith("rec_LIN_")) == 6 and sum(1 for i in ids if i.startswith("recH_")) == 3
    herm = [p for p in P if p[0].startswith("rec_HERM_")]
    assert len(herm) == 3 and all(p[3] == ("rec_LIN_" + p[0][len("rec_HERM_"):],) for p in herm)
    hh = [p for p in P if p[0].startswith("recH_")]
    assert [p[1][p[1].index("--arm") + 1] for p in hh] == ["LIN_ONE_g0.5", "LIN_ONE_g0.4", "I1"]
    assert hh[2][3] == (hh[0][0],) and all("--held-out" in p[1] and "--sx3-traj" not in p[1] and "--sx2" in p[1] for p in hh)
    assert all("_rec_H" in p[1][p[1].index("--out-root") + 1] for p in hh)
    for tid, cmd, env, deps, done in P:
        assert not done() and "--exit" in cmd and cmd[cmd.index("--exit") + 1] == "on" and cmd[2].endswith("j4_sx.py")
        key = (cmd[cmd.index("--case") + 1], int(cmd[cmd.index("--N") + 1]))
        assert ("--sx2" in cmd) == (key in SX.SX2_RUNGS or key == SX.H_RUNG)
        assert ("--sx3-traj" in cmd) == tid.startswith("rec_LIN_")
        assert ("--sample-base" in cmd) == (cmd[cmd.index("--arm") + 1] == "I1")
        assert ("--held-out" in cmd) == (key == SX.H_RUNG)
        assert os.path.abspath(cmd[cmd.index("--out-root") + 1]).startswith(os.path.abspath(H))
    st = XR.fired_steps(SX.j2_traj(a, "KHr_64", 215), 20)
    assert len(st) == 20 and all(s % 2 for s in st) and st[0] == 1 and st[-1] == 99 and st == sorted(set(st))
    assert XR.fired_steps(SX.j2_traj(a, "KHr_64", 215), 20, max_step=3) == [1]
    print("ok (5) S-record plan: 12 runs (6 stencil reruns with S-X3 capture, S-X2 recorder on 3, 3 HERM recordings "
          "after their stencil sibling, the held-out rung x 3 marked H), exit rule on everywhere, outputs under sx/; "
          "fired-step choice")


def main():
    root = tempfile.mkdtemp(prefix="j4sx_test_")
    try:
        test_recorder(root)
        test_sx0()
        test_sx3_storage(root)
        test_plan(root)
        test_hyb()
        test_sq_plan(root)
        assert "jax" not in sys.modules, "jax was imported by the solver job's own code"
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
