"""test_j4_sc.py -- laptop tests of S-cheap (TO_LANE_023 section 3) on the REAL rhem3 / hermlocked / eq_passes /
hn_inloop / j4_cf / j4_model / j4_taskp modules (numpy toy problem of integrators/tests for the loop; jax on CPU only
in the LAST tests, after every solver-side module is imported, as in the solver):
 (1) TOY IDENTITY: the child's wiring (eq_passes.install_corr wrapped by j4_sc.make_install, hn_inloop's correction
     object replaced by j4_sc.StencilCorr) with a 19-offset stencil == eq_passes' 'corr' loop with hn_inloop.LinCorr
     itself, bit for bit (state, counters, ledger, pass sequences), ONE and ALT, four marches; the counters and the
     recorder are hn_inloop's own objects; a 7-offset stencil changes the ledger by exactly the taps not charged
 (2) the plan: 121 runs (C1..C4 on the ladder's 28 rungs, C5 on S-X4's nine), exit rule on except C4, this file's
     child with the stencil name, outputs under NIGHT/sc
 (3) the stencil files: read through j4_model.load_w (the format j4_cf.save_fits writes), sha256, refusals
 (4) the price of a fire (arithmetic of j4_sx.fire_price with the stencil's own charge and ratio), the reference rows
     (S-quick's table, the ladder with the exit rule on / off: a missing run is named)
 (5) jax, CPU: the map of the new path on 19 offsets == hn_inloop.lin_c_fn bit for bit (the premise of the smoke
     identity)
 (6) jax, CPU: A-L1 applied by the new path (file -> load_stencil -> StencilCorr.correct) == j4_cf.apply_direct on one
     record to 1e-12 relative; LIN5's file by the new path == t1_geom.apply_full to 1e-12 relative
    python -B test_j4_sc.py"""
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_sc as SC  # noqa: E402  (imports j4_sx -> hn_inloop: the tree root and the solver folders on sys.path, no jax)
import j4_cf as CF  # noqa: E402

SX, HI, JC = SC.SX, SC.HI, SC.SX.JC
TG = JC.TG
TESTS = os.path.join(HI.SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (the toy)
import numpy as np  # noqa: E402
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
import eq_passes as EP  # noqa: E402

G10P = dict(preset="g10p")
assert "jax" not in sys.modules, "the S-cheap modules imported jax"
OFF7 = CF.offs_of((1,))
OFF19 = TG.offsets()


def toy_fn(W, sigma, d, dp):
    """a numpy stand-in of the stencil map on the toy's state vector: c = sigma (W0 d + W1 d_prev)"""
    return sigma * (W[0] * d + W[1] * dp)


TOY_W, TOY_SIG = np.array([-0.45, 0.05]), 1.0


class RefLin(HI.LinCorr):
    """hn_inloop.LinCorr itself (gate_open, correct, charge inherited, unchanged) with the toy map"""

    def __init__(self, mode, g, rec):                    # noqa: super().__init__ imports jax (as LazyLinCorr)
        self.W, self.sigma, self.fn = TOY_W, TOY_SIG, toy_fn
        self.mode, self.g, self.rec = mode, float(g), rec
        self.fired, self.last_fire = False, None
        self.cnt = dict(fires=0, gate_open=0, no_dprev=0)


class ToyStencil(SC.StencilCorr):
    """j4_sc.StencilCorr (constructor, from_lin, charge, correct inherited) with the toy map instead of the jax one"""

    def _ensure(self):
        if not self._ready:
            self.W, self.sigma, self.fn = TOY_W, TOY_SIG, toy_fn
            self._ready = True


def st_of(offs, name="toy"):
    return dict(name=name, W=np.zeros((5, 10 * len(offs))), sigma=np.ones(5), offs=list(offs), path="-", sha256="-")


def factory(mode, how, offs=OFF19, g=0.0, box=None):
    """the locked toy scheme with the 'corr' loop.  how 'ref': eq_passes.install_corr(hn_inloop.LinCorr) directly;
    'new': the S-cheap child's wiring (the wrapper of j4_sc.make_install around eq_passes.install_corr, called as
    hn_inloop.run_one calls it: with hn_inloop's own LazyLinCorr object)"""
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            if how == "ref":
                EP.install_corr(s, RefLin(mode, g, None))
            else:
                lin = HI.LazyLinCorr(np.zeros((5, 190)), np.ones(5), mode, g, None)      # what hn_inloop.run_one builds
                b = box if box is not None else {}
                inst = SC.make_install(EP.install_corr, lambda l_: ToyStencil.from_lin(l_, st_of(offs)), b)
                inst(s, lin)
                b["lin"] = lin
            HL.install(s, HL.FLAGS_LOCK6)
            F.last = s
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def test_toy_identity():
    nf, n7 = 0, 0
    for rej, dt in (((), 0.05), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1)):
        for mode in ("ONE", "ALT"):
            a_ = TP.march(factory(mode, "ref"), G10P, dt, reject=rej)
            box = {}
            b_ = TP.march(factory(mode, "new", box=box), G10P, dt, reject=rej)
            ok, why = TP.same(a_, b_)
            assert ok, ("new path (19 offsets) vs hn_inloop.LinCorr", mode, dt, why)
            c = box["corr"]
            assert isinstance(c, SC.StencilCorr) and c.cnt is box["lin"].cnt and c.mode == mode and box["schemes"] >= 1
            assert c.cnt["fires"] == b_[0].eq_cnt.get("corr_calls", 0) and b_[0].eq_variant["corr"] == "stencil:toy"
            nf += c.cnt["fires"]
            # 7 offsets: the same iteration (the toy map does not read the offsets), the ledger lighter by the taps
            b7 = {}
            c_ = TP.march(factory(mode, "new", offs=OFF7, box=b7), G10P, dt, reject=rej)
            assert np.array_equal(np.asarray(a_[1]["u"]), np.asarray(c_[1]["u"])) and dict(a_[0].cnt.d) == dict(c_[0].cnt.d)
            la, lc = a_[0].led.counts, c_[0].led.counts
            diff = {k: la.get(k, 0) - lc.get(k, 0) for k in set(la) | set(lc) if la.get(k, 0) != lc.get(k, 0)}
            f7 = b7["corr"].cnt["fires"]
            assert f7 == c.cnt["fires"]
            if f7:
                assert len(diff) == 1 and list(diff.values())[0] == f7 * (950 - 350), diff
                n7 += f7
            else:
                assert not diff
    assert nf > 0 and n7 > 0
    assert SC.charge_of(19) == dict(axpy_taps=950, scale=10, norm=1, axpy_update=1)      # hn_inloop.LinCorr.charge
    assert SC.charge_of(7) == dict(axpy_taps=350, scale=10, norm=1, axpy_update=1)
    calls = []
    sch = types.SimpleNamespace(_V=lambda *x: calls.append(x))
    HI.LinCorr.charge(RefLin("ONE", 0.5, None), sch, 11)
    ref = list(calls)
    del calls[:]
    SC.StencilCorr(st_of(OFF19), "ONE", 0.5, None).charge(sch, 11)
    assert calls == ref == [("axpy", 11, 950), ("scale", 11, 10), ("norm", 11, 1), ("axpy", 11, 1)]
    s = SC.StencilCorr(st_of(OFF7, "A-L1"), "ALT", 0.4, None)
    assert s.name == "stencil:A-L1" and s.g == 0.4 and s.fn is None and not s._ready       # no jax at construction
    assert not s.gate_open(1, 0.9) and s.gate_open(2, 0.45) and not s.gate_open(2, 0.39) and not s.gate_open(3, 2.6)
    assert "jax" not in sys.modules
    print("ok (1) toy identity: the S-cheap child's wiring with a 19-offset stencil == eq_passes 'corr' loop with "
          "hn_inloop.LinCorr, bit for bit (ONE / ALT, 8 marches, %d fires); 7 offsets: same iteration, ledger lighter by "
          "600 axpy per fire (%d fires); charge of 19 offsets == hn_inloop's" % (nf, n7))


def test_plan(root):
    a = types.SimpleNamespace(night=os.path.join(root, "night"), j2="j2r2", sq="sq", cf=None, cpus=16)
    H = os.path.join(a.night, "sc")
    P = SC.plan(a, H)
    assert len(P) == 121 and len({p[0] for p in P}) == 121
    n = {aid: sum(1 for p in P if p[1] == aid) for aid in SC.ARM}
    assert n == dict(C1=28, C2=28, C3=28, C4=28, C5=9), n
    assert len(SC.RUNGS28) == 28 and len({c for c, _ in SC.RUNGS28}) == 4 and set(SC.RUNGS9) <= set(SC.RUNGS28)
    want = dict(C1=("A-L1", "LIN_ALT_g0.5", "on"), C2=("A-L1", "LIN_ALT_g0.4", "on"), C3=("A-L1", "LIN_ONE_g0.4", "on"),
                C4=("A-L1", "LIN_ALT_g0.5", "off"), C5=("LIN5", "LIN_ALT_g0.5", "on"))
    for tid, aid, c, N, cmd, env, base in P:
        g = lambda k: cmd[cmd.index(k) + 1]              # noqa: E731
        assert cmd[2].endswith("j4_sc.py") and cmd[3] == "run"
        assert (g("--stencil"), g("--arm"), g("--exit")) == want[aid] and (g("--case"), int(g("--N"))) == (c, N)
        assert g("--cf") == os.path.join(a.night, "j4a", "cf") and g("--lin") == os.path.join(a.night, "lin", "lin_W.npz")
        assert os.path.abspath(g("--out-root")).startswith(os.path.abspath(os.path.join(H, "runs", SC.tag_of(aid))))
        assert "--max-steps" not in cmd and (c, N) in SC.ARM[aid][5]
    assert {(c, N) for _, aid, c, N, _, _, _ in P if aid == "C5"} == set(SC.SQ.SX4_RUNGS)
    assert [p[1] for p in P[:28]] == ["C1"] * 28 and P[28][1] == "C5"                    # the control early
    assert SC.tag_of("C4") == "C4_AL1_ALT_g0p5_exitoff" and SC.label_of("C4") == "C4 A-L1 ALT gate 0.5, exit rule off"
    keys = [k for w in SC.SMOKE_RUNS for k, _, _ in w]
    assert len(keys) == len(set(keys)) == 9 and all(ka in keys and kb in keys for _, ka, kb in SC.IDENTITIES)
    for wave in SC.SMOKE_RUNS:
        for key, kw, (c, N) in wave:
            cmd, env, base = SC.cmd_of(a, H, c, N, max_steps=3, **kw)
            assert cmd[cmd.index("--max-steps") + 1] == "3" and os.path.abspath(base).startswith(os.path.join(os.path.abspath(H), "smoke"))
            if kw.get("plain"):
                assert cmd[2].endswith("hn_inloop.py") and "--stencil" not in cmd and cmd[cmd.index("--arm") + 1] == kw["plain"]
            elif kw.get("ladder"):
                assert cmd[2].endswith("j4_sc.py") and cmd[cmd.index("--stencil") + 1] == "LADDER"
                assert cmd[cmd.index("--arm") + 1] == "LIN_%s_g%s" % kw["ladder"] and cmd[cmd.index("--exit") + 1] == "on"
    c_a = SC.cmd_of(a, H, "TGVk0p2_64", 156, max_steps=3, plain="LIN_ONE_g0.5")
    c_b = SC.cmd_of(a, H, "TGVk0p2_64", 156, max_steps=3, ladder=("ONE", "0.5"))
    strip = lambda cmd: [x for i, x in enumerate(cmd) if i != 2 and cmd[i - 1] != "--out-root" and x not in (  # noqa: E731
        "--stencil", "LADDER", "--cf") and cmd[i - 1] != "--cf"]
    assert strip(c_a[0]) == strip(c_b[0]) and c_a[2] != c_b[2]       # the identity pair: the same run, two paths
    print("ok (2) plan: 121 runs (C1, C2, C3, C4 on 28 rungs, C5 on S-X4's nine), exit rule on except C4, this file's "
          "child with the stencil name, outputs under sc/; smoke: 9 runs, two identity pairs")


def M_sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_w(cf, name, W, sig, offs, a_in="max", s_out="max"):
    """a stencil file exactly as j4_cf.save_fits writes it"""
    os.makedirs(os.path.join(cf, "W"), exist_ok=True)
    p = os.path.join(cf, "W", "%s.npz" % name)
    np.savez(p, W=W[None], sigma=sig[None], offs=np.array([[-1 if ax is None else ax, o] for ax, o in offs], np.int64),
             a_in=a_in, s_out=s_out)
    return p


def test_files(root):
    rng = np.random.default_rng(3)
    cf = os.path.join(root, "cf")
    W7, s7 = rng.normal(size=(5, 70)), rng.uniform(0.5, 2.0, 5)
    W19, s19 = rng.normal(size=(5, 190)), rng.uniform(0.5, 2.0, 5)
    p7 = write_w(cf, "A-L1", W7, s7, OFF7)
    write_w(cf, "LIN5", W19, s19, OFF19)
    st = SC.load_stencil("A-L1", cf)
    assert np.array_equal(st["W"], W7) and np.array_equal(st["sigma"], s7) and st["offs"] == OFF7
    assert st["sha256"] == SC.sha256(p7) == M_sha(p7)
    assert st["offs"][0] == (None, 0) and len(st["offs"]) == 7 and st["path"] == os.path.abspath(p7)
    assert SC.load_stencil("LIN5", cf)["offs"] == OFF19
    lin = os.path.join(root, "lin_W.npz")
    np.savez(lin, W_a=W19, W_b=2 * W19, sigma=s19)
    sl = SC.load_stencil("LADDER", None, lin, "a")
    assert np.array_equal(sl["W"], W19) and sl["offs"] == OFF19 == [(ax, o) for ax, o in TG.offsets()]
    for bad, kw in (("rms", dict(a_in="rms")), ("S", dict(s_out="S"))):
        cfb = os.path.join(root, "cf_" + bad)
        write_w(cfb, "A-L1", W7, s7, OFF7, **kw)
        try:
            SC.load_stencil("A-L1", cfb)
            raise AssertionError("a stencil in another scaling was accepted")
        except SystemExit:
            pass
    cfb = os.path.join(root, "cf_shape")
    write_w(cfb, "A-L1", W19, s19, OFF7)
    try:
        SC.load_stencil("A-L1", cfb)
        raise AssertionError("W of the wrong width was accepted")
    except SystemExit:
        pass
    a = types.SimpleNamespace(night=os.path.join(root, "night"), cf=cf)
    H = os.path.join(a.night, "sc")
    os.makedirs(os.path.join(H, "done"))
    os.makedirs(os.path.join(a.night, "lin"))
    shutil.copy(lin, os.path.join(a.night, "lin", "lin_W.npz"))
    rec = SC.stencils(a, H)
    assert rec["A-L1"]["n_off"] == 7 and rec["A-L1"]["features"] == 70 and rec["LIN5"]["charge_per_fire"]["axpy_taps"] == 950
    assert rec["A-L1"]["sha256"] == st["sha256"] and SC.stencils(a, H) == rec               # a second segment: same files
    write_w(cf, "A-L1", W7 * 1.0001, s7, OFF7)
    try:
        SC.stencils(a, H)
        raise AssertionError("a changed stencil file was accepted in a later segment")
    except SystemExit:
        pass
    write_w(cf, "A-L1", W7, s7, OFF7)
    print("ok (3) stencil files: read through j4_model.load_w in j4_cf.save_fits' format (A-L1 70 features, 7 offsets; "
          "LIN5 190, 19), sha256 recorded, another scaling / a wrong width / a file changed between segments refused")
    return cf, (W7, s7), (W19, s19)


def test_price_and_refs(root):
    row = dict(C_ops=1000.0)
    SC.apply_fire_price(row, 10, 4.0, 0.3, 0.01, 0.77)
    pt = 0.77 * 0.3 + 0.01
    assert row["C_without_fire"] == 960.0 and abs(row["C"] - (960.0 + 10 * pt)) < 1e-12 and row["price_fire_ops"] == 4.0
    assert abs(row["price_fire_measured"] - pt) < 1e-15 and abs(row["lin_share_of_C"] - 10 * pt / row["C"]) < 1e-15
    r0 = SC.apply_fire_price(dict(C_ops=500.0, price_fire_measured=9.9), 0, None, None, None, None)
    assert r0["C"] == r0["C_without_fire"] == 500.0 and "price_fire_measured" not in r0      # no fire: nothing to price
    r1 = SC.apply_fire_price(dict(C_ops=500.0), 5, 4.0, 0.3, 0.01, None)
    assert r1["C"] is None and r1["C_without_fire"] == 480.0 and r1["price_status"]            # no timing: said, not guessed
    # the same arithmetic as j4_sx.fire_price's for hn_inloop's LIN (951 axpy + 10 scale + 1 norm; ratio x N2 + 1 axpy)
    ch = SC.charge_of(19)
    assert ch["axpy_taps"] + ch["axpy_update"] == 951 and ch["scale"] == 10 and ch["norm"] == 1
    a = types.SimpleNamespace(night=os.path.join(root, "night2"), j2="j2r2", sq="sq")
    H = os.path.join(a.night, "sc")
    sq, src = SC.sq_rows(a)
    assert sq == {} and SC.sq_row(sq, src, "TGVk0p2_64", 156)["status"].startswith("no row in")
    assert SC.sq_row(sq, src, "TGVk0p2_64", 147)["status"].startswith("not run in S-quick")
    os.makedirs(os.path.join(a.night, "sq", "report"))
    JC.write_csv(os.path.join(a.night, "sq", "report", "sq_table_A.csv"), [
        dict(label="ladder", arm="HERM", case="TGVk0p2_64", N=156, C=100.0, ok=True, r_C=""),
        dict(label="S-X4", arm="LIN_ALT_g0.4", case="TGVk0p2_64", N=156, C=61.5, ok=True, r_C=0.615),
        dict(label="S-X4", arm="HYB", case="TGVk0p2_64", N=156, C=70.0, ok=True, r_C=0.7)])
    sq, src = SC.sq_rows(a)
    r = SC.sq_row(sq, src, "TGVk0p2_64", 156)
    assert len(sq) == 1 and r["label"] == "S-quick" and r["C"] == 61.5 and r["r_C"] == 0.615 and r["ok"] is True and r["N"] == 156
    j0 = SX.j2_run
    for ex, lab in (("on", "ladder"), ("off", "ladder, exit rule off")):
        x = SC.ladder_row(a, H, "HERM", ex, "KHr_64", 215)
        assert x["ok"] is False and x["status"].startswith("not in the ladder") and x["case"] == "KHr_64"
        assert x["label"] == lab and x["exit"] == ex
    assert SX.j2_run is j0                                # j4_sx's own function is back in place
    import hl_driver as D
    d = D.run_folder(os.path.join(a.night, "j2r2", "runs", HI.tag_of("HERM", "off"), "a1_0_1"), HI.ARM, "KHr_64", 215)
    os.makedirs(os.path.join(d, "hl_records"))
    os.makedirs(os.path.join(d, "hl_records_v2"))
    open(os.path.join(d, "hl_records", "runs.csv"), "w").write("x\n")
    JC.write_csv(os.path.join(d, "hl_records_v2", "runs.csv"), [dict(C=123.0, counted_steps=10, passes_total=80,
                 passes_accepted_full=60, full_steps_accepted=10, steps_fell_back=0, err_rel_l2=1e-8, q_k=0.8)])
    x = SC.ladder_row(a, H, "HERM", "off", "KHr_64", 215)
    assert x["ok"] is True and x["C"] == 123.0 and x["exit"] == "off" and x["ppafs"] == 6.0
    assert SC.ladder_row(a, H, "HERM", "on", "KHr_64", 215)["ok"] is False               # the exit-on run is another folder
    row = SC.own_row(a, H, "C4", "KHr_64", 215, dict(ok=False), x)
    assert row["ok"] is False and row["status"] == "no records" and row["arm_id"] == "C4" and row["exit"] == "off"
    assert row["arm"] == "C4 A-L1 ALT gate 0.5, exit rule off" and row["label"] == "S-cheap" and row["stencil"] == "A-L1"
    # the price check of the smoke stage: one fire of each stencil priced by the table's own function, else STOP
    os.makedirs(os.path.join(H, "done"), exist_ok=True)
    sm = dict(runs=[dict(run="hn_ONE_g0.5", case="TGVk0p2_64", N=156, C=50.0, sc=None, dir="x"),
                    dict(run="new_ONE_g0.5", case="TGVk0p2_64", N=156, C=50.0, sc=dict(stencil="LADDER"), dir="x"),
                    dict(run="C1", case="TGVk0p2_64", N=156, C=50.0, sc=dict(stencil="A-L1"), dir="x"),
                    dict(run="C5", case="TGVk0p2_64", N=156, C=51.0, sc=dict(stencil="LIN5"), dir="x")])
    fp0, seen = SC.fire_price, []

    def fake(row, H_, case, N, d, st):
        seen.append((st, row["fires"], row["C_ops"]))
        return SC.apply_fire_price(row, row["fires"], 4.0, 0.3, 0.01, {"A-L1": 0.77}.get(st) if fake.miss else 0.77)
    try:
        SC.fire_price, fake.miss = fake, False
        assert SC.price_check(a, H, sm) is True and seen == [("A-L1", 1, 50.0), ("LIN5", 1, 51.0)]
        pc = SC.J.rjson(os.path.join(H, "done", "sc_price_check.json"))
        assert pc["ok"] and [x["stencil"] for x in pc["rows"]] == ["A-L1", "LIN5"] and abs(pc["rows"][0]["price_fire_measured"] - pt) < 1e-15
        fake.miss = True                                 # no timing of LIN5: the job stops before the runs
        assert SC.price_check(a, H, sm) is False
        fake.miss = False
        assert SC.price_check(a, H, dict(runs=sm["runs"][:3])) is False                   # a stencil with no smoke run
    finally:
        SC.fire_price = fp0
    print("ok (4) price of a fire: C_without_fire = C_ops - fires x ops, C = C_without_fire + fires x (ratio x N2 price + "
          "1 axpy); no fire / no timing handled; reference rows: S-quick's LIN ALT 0.4 read from its table, the ladder "
          "with the exit rule on / off, a missing run named; the smoke-stage price check stops the job when a price "
          "cannot be formed")


class FakeSch(object):
    def __init__(self):
        self.p = types.SimpleNamespace(norm=lambda x: float(np.sqrt(np.sum(np.asarray(x) ** 2))))


def test_jax_maps(cf, f7, f19):
    """LAST: jax (CPU, x64) after every solver-side module, as in the solver"""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rng = np.random.default_rng(7)
    n = (12, 10, 9)                                       # +-8 wraps on every axis; three different lengths
    d, dp = rng.normal(size=(5,) + n) * rng.uniform(1e-7, 1e-5, 5)[:, None, None, None], rng.normal(size=(5,) + n) * 3e-6
    W19, s19 = f19
    # ---- (5) 19 offsets: the new path's map == hn_inloop.lin_c_fn, bit for bit
    ref = np.asarray(HI.lin_c_fn()(jnp.asarray(W19), jnp.asarray(s19), jnp.asarray(d), jnp.asarray(dp)))
    lin = HI.LazyLinCorr(W19, s19, "ONE", 0.5, None)
    lin._ensure()
    c_hn, _ = HI.LinCorr.correct(lin, FakeSch(), 3, None, jnp.asarray(d), 1.0, dict(d_prev=jnp.asarray(dp)), 0.7, None, 0.1, 0.0)
    new = SC.StencilCorr.from_lin(HI.LazyLinCorr(W19, s19, "ONE", 0.5, None), SC.load_stencil("LIN5", cf))
    assert new.fn is None and not new._ready
    c_new, info = new.correct(FakeSch(), 3, None, jnp.asarray(d), 1.0, dict(d_prev=jnp.asarray(dp)), 0.7, None, 0.1, 0.0)
    assert info == dict(lin=True) and new._ready and new.cnt["fires"] == 1 and new.last_fire == 3 and new.fired
    assert c_new.dtype == jnp.float64 and np.array_equal(np.asarray(c_new), ref) and np.array_equal(np.asarray(c_hn), ref)
    assert float(np.max(np.abs(ref))) > 0
    c0, i0 = new.correct(FakeSch(), 4, None, jnp.asarray(d), 1.0, dict(d_prev=None), 0.7, None, 0.1, 0.0)
    assert c0 is None and i0 == dict(no_dprev=True)      # hn_inloop's own rule, inherited
    print("ok (5) jax CPU: the new path's map on the 19 offsets (j4_taskp.roll_fn) == hn_inloop.lin_c_fn and == "
          "hn_inloop's LinCorr.correct, bit for bit (float64, grid %s)" % (n,))
    # ---- (6) A-L1 by the new path == j4_cf.apply_direct on one record
    sd = np.max(np.abs(d), axis=(1, 2, 3))
    F = np.concatenate([d / sd[:, None, None, None], dp / sd[:, None, None, None], rng.normal(size=(10,) + n)], axis=0)
    fake = [dict(rid="r%d" % i, set="fit", case=JC.FIT5[i % 5], iteration="first", c4=rng.normal(size=4)) for i in range(6)]
    T = {t["name"]: t for t in CF.tasks(fake, set())}
    r = dict(sd=sd, w=rng.uniform(0.5, 2.0, 5), nd=3.0, q_k=0.7)
    sc = CF.scales(r, sd)
    W7, s7 = f7
    st = SC.load_stencil("A-L1", cf)
    assert np.array_equal(T["A-L1"]["cols"], CF.cols(range(10), st["offs"])) and T["A-L1"]["feats"] == st["W"].shape[1] == 70
    direct = CF.apply_direct(T["A-L1"], CF.load_fits(cf, [T["A-L1"]])["A-L1"][0], sc, F)
    cor = SC.StencilCorr(st, "ALT", 0.5, None)
    c7, _ = cor.correct(FakeSch(), 2, None, jnp.asarray(d), 1.0, dict(d_prev=jnp.asarray(dp)), 0.7, None, 0.1, 0.0)
    c7 = np.asarray(c7)
    dev7 = float(np.max(np.abs(c7 - direct)) / np.max(np.abs(direct)))
    l2 = float(np.linalg.norm(c7 - direct) / np.linalg.norm(direct))
    assert dev7 < 1e-12 and l2 < 1e-12, (dev7, l2)
    hand = (s7 * sd)[:, None, None, None] * sum(
        W7[:, g * 7 + j][:, None, None, None] * (F[g] if ax is None else np.roll(F[g], -o, axis=ax))[None]
        for g in range(10) for j, (ax, o) in enumerate(OFF7))
    assert float(np.max(np.abs(c7 - hand)) / np.max(np.abs(hand))) < 1e-12
    full = TG.apply_full(F[:10], W19, s19 * sd)
    dev19 = float(np.max(np.abs(ref - full)) / np.max(np.abs(full)))
    assert dev19 < 1e-12, dev19
    d5 = CF.apply_direct(T["LIN5"], CF.load_fits(cf, [T["LIN5"]])["LIN5"][0], sc, F)
    assert float(np.max(np.abs(ref - d5)) / np.max(np.abs(d5))) < 1e-12
    assert float(np.max(np.abs(c7 - ref)) / np.max(np.abs(ref))) > 1e-3                 # the two stencils are different maps
    print("ok (6) jax CPU: A-L1 (file -> j4_sc.load_stencil -> StencilCorr.correct) == j4_cf.apply_direct on one record: "
          "max relative deviation %.2e (L2 %.2e), limit 1e-12; LIN5's file by the new path == t1_geom.apply_full: %.2e"
          % (dev7, l2, dev19))


def main():
    root = tempfile.mkdtemp(prefix="j4sc_test_")
    try:
        test_toy_identity()
        test_plan(root)
        cf, f7, f19 = test_files(root)
        test_price_and_refs(root)
        assert "jax" not in sys.modules, "jax was imported by S-cheap's own code before the solver-side tests ended"
        test_jax_maps(cf, f7, f19)
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
