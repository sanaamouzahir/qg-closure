"""test_j4_snet.py -- laptop tests of S-net (Sanaa's direct order, 2 Dec 2026) on the REAL modules (j4_sc, j4_ss, j4_sf,
j4_nn, hn_inloop, eq_passes, rhem3, hermlocked; the numpy toy problem of integrators/tests for the loop); jax on CPU only
in the LAST tests, after every solver-side module is imported (as in the solver):
 (1) plan: 56 runs (NET on the 28 rungs, then NETT3), LIN_ALT_g0.4, exit on, the entry file with the child named (sc /
     ss), --stencil NET-LS, --cf NIGHT/snet, NETT3 with --child sc --variant T3, no --check in the runs, run folders under
     NIGHT/snet/runs; the smoke: R1P (no --check), NETR1 / NET / NETT3 (--check), KHr_64 N 203, three steps; S-cheap's
     module names unchanged after (also after an exception); out_guard
 (2) the entry: the weights refused (exit 2) when absent or not the pinned file; a stencil / variant / child outside
     this job's refused; 'sc' reaches S-cheap's main with --check removed (check on), 'ss' reaches j4_ss.main ->
     run_child with --check, j4_ss.parser extended only for the call (restored, j4_ss.py unchanged on disk); the binding
     (load_stencil, StencilCorr, STENCILS) and R1P -> S-cheap's own StencilCorr
 (3) TOY WIRING: S-cheap's child wiring (j4_sc.make_install) with NetCorr in NET-R1 mode == the same wiring with
     j4_sc.StencilCorr, bit for bit (state, counters, ledger, pass sequences), ALT gate 0, four marches; NET-LS mode:
     the same iteration and the same ledger (the fire charged as sc_variant.json records it); under S-stop's T3 wrappers (as the ss
     child: make_install_ss inside make_install) NetCorr(NET-R1) == StencilCorr bit for bit, --check on: 0 violations,
     theta_added 0
 (4) near_identity: equal dirs ok (bitwise or not); numbers within 1e-6 ok; 1e-3 off, a label off, a row missing, the
     ledger off: refused.  LIST cells (2 Dec 2026, job 31350896, FROM_LANE_092: c_mean / net_c_mean_raw / D_share hold
     five numbers; the old gate failed any non-bit-identical list cell): the job's own R1P / NETR1 c_mean and D_share
     cells (max 3.3e-10 relative) ok; one element 1e-3 off, 1e-5 off, a length mismatch, a non-numeric list: refused; a
     near-zero element off by <= 1e-14 x the cell's max |element| ok (by the floor), beyond it refused; scalars: no floor
 (5) equal error: on the real S-stop table (laptop copy) with NET := C2 and NETT3 := A3, this job's equal_error gives the
     best-fit table's equal_error.csv (C_HERM, C_AA1, C_HERMES, C_HERMES_T3, targets, envelope rungs) to 1e-9; a
     method without rows is named; tables() on an empty night writes the files and names all 56 runs failed
 (6) the slurm: both partitions, requeue, USR1, 14-node exclude, one L40S, 2 h; the pinned sha256 read by sed == the
     entry's; the unit-test line holds this file
 (7) jax CPU: NET-R1's fire == j4_taskp.roll_fn (S-cheap's map) on W_R1 <= 1e-12; NET-LS's fire - NET-R1's == sd x the
     network (j4_nn.make_fns(False)) on float32 features; NET-LS vs j4_nn's LS y_of on float32 features <= 1e-4 (and
     the network term is not zero); NetCorr.correct with --check: c == the fire, counters, a wrong reference raises; the
     REAL weights (SNET_W, sha256 == PARAMS_SHA, W_R1 == R-1_nn.npz's W1 when that copy is found) when present
 (8) jax CPU: the memory gate at the real shapes passes on the L40S budget and refuses (rc 6, FAILED json) on a tiny one
 (9) the output sub-folder (2 Dec 2026, j4_nn's NN_SUB pattern): env SNET_SUB picks NIGHT/<SNET_SUB> in j4_snet.py
     (job_dir, out_guard) and in the slurm, default snet, non-plain names refused (exit 2); the slurm's fresh-output
     guard (bash, verbatim) refuses the failed NIGHT/snet layout and another job's folder, accepts a new folder and the
     same job's requeue.  (SNET_SUB is cleared for tests (1)-(8), so the slurm's exported SNET_SUB does not move them)
    python -B test_j4_snet.py            (SNET_W = the pinned weights file, optional)"""
import csv
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_snet as SN  # noqa: E402  (j4_snet_entry -> j4_sc, j4_nn -> j4_sf: no jax)
import numpy as np  # noqa: E402

E, SC, NN, SX, HI, J = SN.E, SN.SC, SN.NN, SN.SX, SN.HI, SN.J
JSS = SN.JSS
TESTS = os.path.join(HI.SI, "integrators", "tests")
sys.path.insert(0, TESTS)
import test_rhem3_phi_pretest as TP  # noqa: E402  (the toy)
from integrators.scheme import rhem3 as R3  # noqa: E402
from integrators.scheme import hermlocked as HL  # noqa: E402
import eq_passes as EP  # noqa: E402

G10P = dict(preset="g10p")
assert "jax" not in sys.modules, "the S-net modules imported jax"
DL = [p for p in ("/mnt/c/Users/mouza/Downloads", r"C:\Users\mouza\Downloads") if os.path.isdir(p)]
SAVED = dict(STENCILS=SC.STENCILS, load_stencil=SC.load_stencil, StencilCorr=SC.StencilCorr)


def restore():
    for k, v in SAVED.items():
        setattr(SC, k, v)


def ns(night, **kw):
    d = dict(night=night, j2="j2r2", sq="sq", sc="sc", sg="sg", cf=None, cpus=16, only=None, sub="snet", smoke_only=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


def expect_exit(fn, code, what):
    try:
        fn()
    except SystemExit as ex:
        assert ex.code == code, (what, ex.code)
        return
    raise AssertionError("%s: no exit %s" % (what, code))


def synth_params(path, seed=0, sha_ok=True):
    """an LS-shaped params file (j4_nn.train_one's format) -> (P, W_R1)"""
    rng = np.random.default_rng(seed)
    w = (70, 32, 32, 5)
    P = [((rng.normal(size=(w[i], w[i + 1])) / np.sqrt(w[i])).astype(np.float32),
          (0.01 * rng.normal(size=w[i + 1])).astype(np.float32)) for i in range(3)]
    W_R1 = 0.05 * rng.normal(size=(5, 70))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(dict(P=P, step=20000, skip=True, widths=[32, 32], W_R1=W_R1), open(path, "wb"))
    return P, W_R1


def with_sha(path):
    """E.PARAMS_SHA bound to this file's sha256 (a synthetic file); -> the old value"""
    old = E.PARAMS_SHA
    E.PARAMS_SHA = SC.sha256(path)
    return old


# ------------------------------------------------------------------------------------------------ (1) plan
def test_plan(root):
    night = os.path.join(root, "night")
    a = ns(night)
    H = SN.job_dir(a)
    names0 = {k: getattr(SC, k) for k in ("ARMS", "ARM", "cmd_of", "STENCILS", "fire_price", "SMOKE_RUNS")}
    P = SN.plan(a, H)
    assert len(P) == 56, len(P)
    assert [x[1] for x in P] == ["NET"] * 28 + ["NETT3"] * 28
    assert [(x[2], x[3]) for x in P[:28]] == SC.RUNGS28 == [(x[2], x[3]) for x in P[28:]]
    for tid, aid, c, N, cmd, env, base in P:
        assert cmd[2] == SN.ENTRY and cmd[3] == ("sc" if aid == "NET" else "ss"), cmd[:5]
        assert cmd[4] == "run" and cmd[cmd.index("--arm") + 1] == "LIN_ALT_g0.4" and cmd[cmd.index("--exit") + 1] == "on"
        assert cmd[cmd.index("--stencil") + 1] == SN.NET and cmd[cmd.index("--cf") + 1] == H
        assert "--check" not in cmd and "--max-steps" not in cmd
        if aid == "NETT3":
            assert cmd[cmd.index("--child") + 1] == "sc" and cmd[cmd.index("--variant") + 1] == "T3"
        else:
            assert "--variant" not in cmd and "--child" not in cmd
        assert base == os.path.join(H, "runs", SN.tag_sn(aid)) and tid.startswith(SN.tag_sn(aid))
    assert SN.tag_sn("NET") == "NET_NETLS_ALT_g0p4_exiton" and SN.tag_sn("NETT3") == "NETT3_NETLS_ALT_g0p4_exiton"
    assert {k: getattr(SC, k) for k in names0} == names0
    try:
        with SN.sn():
            raise ValueError("x")
    except ValueError:
        pass
    assert {k: getattr(SC, k) for k in names0} == names0
    it = SN.smoke_items(a, H)
    assert [x[0] for x in it] == ["R1P", "NETR1", "NET", "NETT3"]
    for key, cmd, env, c, N in it:
        assert (c, N) == ("KHr_64", 203) and cmd[cmd.index("--max-steps") + 1] == "3" and cmd[2] == SN.ENTRY
        assert ("--check" in cmd) == (key != "R1P"), key
        assert cmd[cmd.index("--stencil") + 1] == {"R1P": E.R1P, "NETR1": E.NET_R1}.get(key, E.NET)
        assert os.path.join(H, "smoke") in cmd[cmd.index("--out-root") + 1]
    assert it[3][1][3] == "ss" and it[3][1][it[3][1].index("--variant") + 1] == "T3"
    expect_exit(lambda: SN.out_guard(a, os.path.join(night, "sc")), 2, "out_guard on a read folder")
    expect_exit(lambda: SN.out_guard(a, os.path.join(night, "other")), 2, "out_guard elsewhere")
    SN.out_guard(a, H)
    print("ok (1) plan: 56 runs (NET x 28, then NETT3 x 28 with --child sc --variant T3), the entry file, NET-LS, --cf "
          "NIGHT/snet, no --check in the runs; smoke R1P / NETR1 / NET / NETT3 on KHr_64 N 203, three steps, --check on "
          "all but R1P; S-cheap's names restored (also after an exception); out_guard")


# ------------------------------------------------------------------------------------------------ (2) the entry
def test_entry(root):
    import j4_ss as SS
    cf = os.path.join(root, "cf")
    base = ["run", "--cf", cf, "--case", "KHr_64", "--N", "203", "--arm", "LIN_ALT_g0.4", "--exit", "on",
            "--out-root", os.path.join(root, "out"), "--lin", "x.npz", "--max-steps", "3"]
    expect_exit(lambda: E.main(["sc"] + base + ["--stencil", E.NET]), 2, "no weights")
    p = E.params_path(cf)
    synth_params(p)
    expect_exit(lambda: E.main(["sc"] + base + ["--stencil", E.NET]), 2, "weights not the pinned file")
    old = with_sha(p)
    sha_ss = SC.sha256(os.path.join(CODE, "j4_ss.py"))
    ic0, rc0, main0, orig_p = EP.install_corr, SS.run_child, SC.main, SS.parser
    try:
        for argv, what in ((["sc"] + base + ["--stencil", "A-L1"], "sc A-L1"),
                           (["ss"] + base + ["--stencil", E.NET_R1, "--child", "sc", "--variant", "T3"], "ss NET-R1"),
                           (["ss"] + base + ["--stencil", E.NET, "--child", "sc", "--variant", "T1"], "ss T1"),
                           (["ss"] + base + ["--stencil", E.NET, "--child", "x", "--variant", "T3"], "ss child x"),
                           (["xx"] + base, "kind xx")):
            try:
                E.main(argv)
            except SystemExit as ex:
                assert ex.code not in (0, None), what
            else:
                raise AssertionError("%s accepted" % what)
        got = {}
        SC.main = lambda argv: got.update(argv=list(argv), check=E.CHECK["on"], ls=SC.load_stencil, sc=SC.StencilCorr,
                                          st=SC.STENCILS) or 0
        assert E.main(["sc"] + base + ["--stencil", E.NET_R1, "--check"]) == 0
        assert "--check" not in got["argv"] and got["check"] is True and got["argv"][0] == "run"
        assert got["ls"] is E.load_st and got["sc"] is E.NetCorr and set(E.NAMES) <= set(got["st"])
        st = E.load_st(E.NET, cf)
        assert st["net"] == E.NET and st["W"].shape == (5, 70) and np.all(st["sigma"] == 1) and st["offs"] == E.OFF7
        r1 = E.load_st(E.R1P, cf)
        assert "net" not in r1 and np.array_equal(r1["W"], st["W"])
        lin = types.SimpleNamespace(mode="ALT", g=0.4, rec=None, cnt=dict(fires=0, gate_open=0, no_dprev=0))
        o = E.NetCorr.from_lin(lin, r1)
        assert type(o) is SAVED["StencilCorr"] and o.charge_n == SC.charge_of(7) and o.cnt is lin.cnt
        o = E.NetCorr.from_lin(lin, st)
        assert type(o) is E.NetCorr and o.cnt is lin.cnt and o.charge_n == SC.charge_of(7) and o.fn is None
        assert E.NetCorr.from_lin(lin, E.load_st(E.NET_R1, cf)).charge_n == SC.charge_of(7)
        got.clear()
        SS.run_child = lambda a: got.update(vars(a)) or 0
        E.CHECK["on"] = False
        assert E.main(["ss"] + base + ["--stencil", E.NET, "--child", "sc", "--variant", "T3", "--check"]) == 0
        assert (got["stencil"], got["variant"], got["child"], got["check"], got["cf"]) == (E.NET, "T3", "sc", True, cf)
        assert E.CHECK["on"] is True and SS.parser is orig_p
        ap = SS.parser()
        assert [x.choices for x in ap._actions if x.dest == "stencil"][0] == ("A-L1", SC.LADDER)
        assert SC.sha256(os.path.join(CODE, "j4_ss.py")) == sha_ss
    finally:
        E.PARAMS_SHA = old
        EP.install_corr, SS.run_child, SC.main, SS.parser = ic0, rc0, main0, orig_p
        E.CHECK["on"] = False
        restore()
    assert "jax" not in sys.modules
    print("ok (2) entry: weights absent / not pinned -> exit 2; other stencils, variants, children refused; sc -> S-cheap's "
          "main with --check removed (check on), S-cheap's names bound (load_stencil, StencilCorr, STENCILS); R1P -> "
          "S-cheap's own StencilCorr, NET-LS -> NetCorr, both charged as charge_of(7) (= sc_variant.json); ss -> j4_ss.main -> "
          "run_child with NET-LS / T3 / --check, j4_ss.parser restored, j4_ss.py unchanged; no jax")


# ------------------------------------------------------------------------------------------------ (3) toy wiring
TOY_W, TOY_SIG = np.array([-0.45, 0.05]), 1.0


def toy_fn(W, sigma, d, dp):
    return TOY_SIG * (TOY_W[0] * d + TOY_W[1] * dp)


class ToyStencil(SAVED["StencilCorr"]):
    def _ensure(self):
        if not self._ready:
            self.fn, self._ready = toy_fn, True


class ToyNet(E.NetCorr):
    """NetCorr (constructor, from_lin, charge, correct) with the toy map in place of the jax fire"""

    def _ensure(self):
        if not self._ready:
            self.fn, self._ready = toy_fn, True


def st_net(net):
    return dict(name=net, W=np.zeros((5, 70)), sigma=np.ones(5), offs=list(E.OFF7), path="-", sha256="-", net=net,
                P=[(np.zeros((70, 32), np.float32), np.zeros(32, np.float32))])


def st_plain():
    return dict(name=E.R1P, W=np.zeros((5, 70)), sigma=np.ones(5), offs=list(E.OFF7), path="-", sha256="-")


def factory(build, variant=None, box_ss=None):
    """the locked toy scheme with the 'corr' loop, wired as the child: [j4_ss.make_install_ss inside] j4_sc.make_install"""
    class F(object):
        def __new__(cls, prob, **o):
            s = R3.RHEM3(prob, **HL.scheme_options(HL.FLAGS_LOCK6, **o))
            lin = HI.LazyLinCorr(np.zeros((5, 190)), np.ones(5), "ALT", 0.0, None)
            inner = EP.install_corr if variant is None else JSS.make_install_ss(EP.install_corr, variant, box_ss, True)
            b = {}
            SC.make_install(inner, build, b)(s, lin)
            F.box = b
            HL.install(s, HL.FLAGS_LOCK6)
            return s
    return types.SimpleNamespace(RHEM3=F, RULES_G7=R3.RULES_G7, StepFail=R3.StepFail)


def test_toy():
    nf, nl = 0, 0
    for rej, dt in (((), 0.05), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1)):
        fa = factory(lambda l_: ToyStencil.from_lin(l_, st_plain()))
        a_ = TP.march(fa, G10P, dt, reject=rej)
        fb = factory(lambda l_: ToyNet.from_lin(l_, st_net(E.NET_R1)))
        b_ = TP.march(fb, G10P, dt, reject=rej)
        ok, why = TP.same(a_, b_)
        assert ok, ("NetCorr NET-R1 vs StencilCorr", dt, why)
        c = fb.RHEM3.box["corr"]
        assert type(c) is ToyNet and c.cnt["fires"] == fa.RHEM3.box["corr"].cnt["fires"]
        nf += c.cnt["fires"]
        fc = factory(lambda l_: ToyNet.from_lin(l_, st_net(E.NET)))
        c_ = TP.march(fc, G10P, dt, reject=rej)
        assert np.array_equal(np.asarray(a_[1]["u"]), np.asarray(c_[1]["u"])) and dict(a_[0].cnt.d) == dict(c_[0].cnt.d)
        la, lc = a_[0].led.counts, c_[0].led.counts
        diff = {k: lc.get(k, 0) - la.get(k, 0) for k in set(la) | set(lc) if la.get(k, 0) != lc.get(k, 0)}
        assert not diff, diff
        nl += fc.RHEM3.box["corr"].cnt["fires"]
        # the ss child's wiring: S-stop's T3 wrappers inside S-cheap's (check on)
        bs1, bs2 = {}, {}
        x1 = TP.march(factory(lambda l_: ToyStencil.from_lin(l_, st_plain()), "T3", bs1), G10P, dt, reject=rej)
        x2 = TP.march(factory(lambda l_: ToyNet.from_lin(l_, st_net(E.NET_R1)), "T3", bs2), G10P, dt, reject=rej)
        ok, why = TP.same(x1, x2)
        assert ok, ("T3: NetCorr NET-R1 vs StencilCorr", dt, why)
        for b in (bs1, bs2):
            cnt = {}
            for st in b.get("states", []):
                for k, v in st["cnt"].items():
                    cnt[k] = cnt.get(k, 0) + v
            assert cnt.get("violations", 0) == 0 and cnt.get("theta_added", 0) == 0, cnt
        assert len(bs1["log"]) == len(bs2["log"])
    assert nf > 0 and nl > 0
    assert "jax" not in sys.modules
    print("ok (3) toy wiring: NetCorr (NET-R1) in S-cheap's child wiring == S-cheap's StencilCorr bit for bit (4 marches, "
          "%d fires); NET-LS: same iteration and ledger (%d fires); inside S-stop's T3 wrappers with "
          "--check: bit for bit, 0 violations, theta_added 0" % (nf, nl))


# ------------------------------------------------------------------------------------------------ (4) near_identity
def wrun(d, passes, steps, row):
    os.makedirs(d, exist_ok=True)
    for f, rows in (("passes.csv", passes), ("steps.csv", steps)):
        with open(os.path.join(d, f), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    json.dump(row, open(os.path.join(d, "row.json"), "w"))


def test_near_identity(root):
    P = [dict(step=1, k=k, kind="full", d="%.17g" % (0.1 ** k), stop="", wall_s="%.3f" % (0.1 * k)) for k in range(4)]
    S = [dict(step=1, passes=4, stop="theta")]
    R = dict(errors=dict(err_rel_l2=1.25e-8, grid=[1.0, 2.0]), ledger_by_comp=dict(run=dict(axpy=100, norm=4)))
    da = os.path.join(root, "ida")
    wrun(da, P, S, R)
    db = os.path.join(root, "idb")
    wrun(db, [dict(r, wall_s="9") for r in P], S, R)
    x = SN.near_identity(da, db)
    assert x["ok"] and x["max_rel"] == 0.0 and x["cells"] > 0, x
    wrun(db, [dict(r, d="%.17g" % (float(r["d"]) * (1 + 1e-9))) for r in P], S,
         dict(R, errors=dict(err_rel_l2=1.25e-8 * (1 + 2e-9), grid=[1.0, 2.0])))
    x = SN.near_identity(da, db)
    assert x["ok"] and 5e-10 < x["max_rel"] < 1e-8, x
    for bad, what in (([dict(r, d="%.17g" % (float(r["d"]) * 1.001)) for r in P], "1e-3 off"),
                      ([dict(r, stop="theta" if r["k"] == 2 else "") for r in P], "a label"),
                      (P[:3], "a row missing")):
        wrun(db, bad, S, R)
        assert not SN.near_identity(da, db)["ok"], what
    wrun(db, P, S, dict(R, ledger_by_comp=dict(run=dict(axpy=101, norm=4))))
    assert not SN.near_identity(da, db)["ok"], "ledger"
    assert not SN.near_identity(da, os.path.join(root, "none"))["ok"]
    # list cells: the c_mean and D_share cells of job 31350896's smoke (passes.csv row 15, R1P vs NETR1, smoke_FAILED.json)
    cm_a = "[4.057868369942534e-17, -5.969288723688399e-17, -4.883713145137464e-18, 5.537826501577884e-19, -4.0375785679325406e-16]"
    cm_b = "[4.0578683699526314e-17, -5.969288723658106e-17, -4.883713146753051e-18, 5.537826501366062e-19, -4.037578567913608e-16]"
    ds_a = "[0.006786619500256299, 0.06131304187208139, 0.7733390699141715, 0.1267426292046782, 0.03181863950881269]"
    ds_b = "[0.006786619500256298, 0.061313041872081385, 0.7733390699141715, 0.12674262920467816, 0.03181863950881268]"
    wrun(da, [dict(r, c_mean=cm_a, D_share=ds_a) for r in P], S, R)

    def lst(cm, ds=ds_b):
        wrun(db, [dict(r, c_mean=cm, D_share=ds) for r in P], S, R)
        return SN.near_identity(da, db)
    x = lst(cm_b)
    assert x["ok"] and not x["bitwise"].get("ok") and 1e-10 < x["max_rel"] < 1e-9, x       # 3.3e-10 (old gate: refused)
    v = json.loads(cm_a)
    for bad, what in ((json.dumps(v[:4]), "length 4 vs 5"), (json.dumps(v[:4] + [v[4] * 1.001]), "1e-3 off"),
                      ('["a", 1.0, 2.0, 3.0, 4.0]', "non-numeric"), ("[]", "empty vs 5")):
        x = lst(bad)
        assert not x["ok"] and any("c_mean" in q for q in x["problems"]), (what, x)
    x = lst(cm_a, ds=json.dumps([u * (1 + 1e-5) for u in json.loads(ds_a)]))
    assert not x["ok"] and any("D_share" in q for q in x["problems"]), x                    # 1e-5 > 1e-6: refused
    # the floor: the cell's scale = max |element| = 4.04e-16 -> floor 1e-14 x 4.04e-16 = 4.04e-30
    va, w = list(v), list(v)
    va[3], w[3] = 1.0e-31, 3.0e-30                              # rel 0.97, |diff| 2.9e-30 <= 4.04e-30: ok by the floor
    wrun(da, [dict(r, c_mean=json.dumps(va), D_share=ds_a) for r in P], S, R)
    x = lst(json.dumps(w))
    assert x["ok"] and x["list_elements_by_floor"] == 4 and x["max_rel"] < 1e-6, x          # 4 rows, one element each
    w[3] = 1.0e-29                                              # |diff| 9.9e-30 > 4.04e-30: refused
    x = lst(json.dumps(w))
    assert not x["ok"], x
    pr, _, nfl = SN.list_cell_cmp("[1.0, 0.0]", "[1.0, 1e-15]")
    assert pr is None and nfl == 1                              # |diff| 1e-15 <= 1e-14 x 1: the floor
    pr, _, nfl = SN.list_cell_cmp("[1.0, 0.0]", "[1.0, 1e-13]")
    assert pr and nfl == 0
    assert SN.list_cell_cmp("[1.0, 2.0]", "[1.0, 2.0, 3.0]")[0].startswith("lengths")
    assert SN.list_cell_cmp("1.0", "[1.0]")[0] == "not two numeric lists"
    # a scalar keeps the relative rule alone (no floor): 1e-30 vs 3e-30 refused
    wrun(da, [dict(r, d="1e-30") for r in P], S, R)
    wrun(db, [dict(r, d="3e-30") for r in P], S, R)
    assert not SN.near_identity(da, db)["ok"], "scalar floor"
    print("ok (4) near_identity: equal (timing columns ignored) ok; 1e-9 relative ok (not bitwise); 1e-3, a stop label, a "
          "missing row, a ledger count, a missing run: refused; list cells (job 31350896's c_mean / D_share, 3.3e-10) ok, "
          "1e-3 / 1e-5 off, length mismatch, non-numeric: refused; near-zero element within 1e-14 x scale ok, beyond it "
          "refused; scalars: no floor")


# ------------------------------------------------------------------------------------------------ (5) equal error
def test_equal_error(root):
    ss = [os.path.join(d, "solver_job_results_20261130", "Sstop_31186380", "report", "ss_table.csv") for d in DL]
    bf = [os.path.join(d, "HERMES_best_fit_vs_HERM_AA1_20261201", "equal_error.csv") for d in DL]
    ss, bf = [p for p in ss if os.path.exists(p)], [p for p in bf if os.path.exists(p)]
    msg = "SKIPPED (the laptop copies are not here)"
    if ss and bf:
        rows = []
        for r in csv.DictReader(open(ss[0], newline="")):
            if r["arm_id"] in ("HERM", "AA1", "C2", "A3"):
                r = {k: SC._num(v) for k, v in r.items()}
                rows.append(r)
                if r["arm_id"] in ("C2", "A3"):
                    rows.append(dict(r, arm_id={"C2": "NET", "A3": "NETT3"}[r["arm_id"]]))
        ee = SN.equal_error(rows)
        ref = list(csv.DictReader(open(bf[0], newline="")))
        assert len(ee) == len(ref) == 24, (len(ee), len(ref))
        worst = 0.0
        for x, y in zip(ee, ref):
            assert x["case"] == y["case"] and x["target_index"] == int(y["target_index"])
            for mine, theirs in (("eps_target", "eps_target"), ("C_HERM", "C_HERM"), ("C_AA1", "C_AA1"),
                                 ("C_C2", "C_HERMES"), ("C_A3", "C_HERMES_T3"), ("C_NET", "C_HERMES"),
                                 ("C_NETT3", "C_HERMES_T3"), ("NET_over_HERM", "HERMES_over_HERM"),
                                 ("NETT3_over_AA1", "T3_over_AA1")):
                v, w = float(x[mine]), float(y[theirs])
                worst = max(worst, abs(v - w) / abs(w))
            for m, k in (("HERM", "HERM"), ("AA1", "AA1"), ("C2", "HERMES"), ("A3", "HERMES_T3")):
                assert x["envelope_rungs_%s" % m] == y["envelope_rungs_%s" % k], (x["case"], m)
        assert worst <= 1e-9, worst
        assert all(abs(float(x["NET_over_C2"]) - 1) < 1e-12 and abs(float(x["NETT3_over_A3"]) - 1) < 1e-12 for x in ee)
        msg = "== the best-fit table's equal_error.csv (24 rows, worst relative difference %.1e; envelope rungs equal)" % worst
        miss = SN.equal_error([r for r in rows if r["arm_id"] != "NETT3"])
        assert all("NETT3" in x.get("status", "") for x in miss), miss[:1]
    night = os.path.join(root, "empty_night")
    a = ns(night)
    H = SN.job_dir(a)
    os.makedirs(os.path.join(H, "report"))
    bad = SN.tables(a, H)
    assert len(bad) == 56, len(bad)
    for f in ("sn_table.csv", "sn_fire_counts.csv", "sn_equal_error.csv", "sn_status.json"):
        assert os.path.exists(os.path.join(H, "report", f)), f
    t = list(csv.DictReader(open(os.path.join(H, "report", "sn_table.csv"), newline="")))
    assert len(t) == 28 * 6 and [r["arm_id"] for r in t[:6]] == ["HERM", "AA1", "C2", "A3", "NET", "NETT3"]
    assert list(t[0])[:4] == ["label", "case", "N", "dt"]
    print("ok (5) equal error: the real S-stop table with NET := C2, NETT3 := A3 %s; a method without rows named; tables() "
          "on an empty night: 168 rows (HERM, AA1, C2, A3, NET, NETT3 per rung), all 56 runs named failed" % msg)


# ------------------------------------------------------------------------------------------------ (6) the slurm
def test_slurm():
    p = os.path.join(CODE, "j4_snet.slurm")
    s = open(p).read()
    head = [x for x in s.splitlines() if x.startswith("#SBATCH")]
    want = ["#SBATCH -p mit_normal_gpu,mit_preemptable", "#SBATCH --gres=gpu:l40s:1",
            "#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,"
            "node1600,node3205,node3505,node3512", "#SBATCH -c 16", "#SBATCH --mem=160G", "#SBATCH --time=02:00:00",
            "#SBATCH --requeue", "#SBATCH --signal=B:USR1@600", "#SBATCH -J j4_sn", "#SBATCH --open-mode=append"]
    assert head == want, head
    src = open(os.path.join(CODE, "j4_snet_entry.py")).read()
    m = re.search(r'^PARAMS_SHA = "([0-9a-f]{64})"', src, re.M)
    assert m and m.group(1) == E.PARAMS_SHA
    assert re.search(r'^PARAMS_SRC = "([^"]*)"', src, re.M).group(1) == E.PARAMS_SRC
    assert re.search(r'^PARAMS_NAME = "([^"]*)"', src, re.M).group(1) == E.PARAMS_NAME
    assert "test_j4_snet.py" in s and "j4_snet.py all" in s and "H=$NIGHT/$SNET_SUB" in s and "SNET_SUB=${SNET_SUB:-snet}" in s
    for w in ("MAIN=", "POOLR", "LAD=", "IL2_GUARD"):
        assert w not in s, w
    if shutil.which("bash"):
        r = subprocess.run(["bash", "-n", p], capture_output=True)
        assert r.returncode == 0, r.stderr
    print("ok (6) slurm: mit_normal_gpu + mit_preemptable, requeue, USR1 600 s, the 14-node exclude, one L40S, 2 h; the "
          "pinned sha256 / source / name read by sed == the entry's; the unit-test line holds this file; bash -n")


# ------------------------------------------------------------------------------------------------ (7) jax: the fire
def real_params():
    """the pinned weights file named by SNET_W (sha256 == PARAMS_SHA), else None (synthetic weights are used)"""
    p = os.environ.get("SNET_W") or ""
    return p if p and os.path.exists(p) and SC.sha256(p) == E.PARAMS_SHA else None


def test_fire(root):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rp = real_params()
    cf = os.path.join(root, "cf7")
    os.makedirs(os.path.join(cf, "W"))
    old = E.PARAMS_SHA
    if rp:
        shutil.copy(rp, E.params_path(cf))
    else:
        synth_params(E.params_path(cf), seed=3)
        E.PARAMS_SHA = SC.sha256(E.params_path(cf))
    try:
        P, W_R1, path, sha = E.load_params(cf)
        rel = ""
        if rp:
            for d in DL:
                q = os.path.join(d, "solver_job_results_20261130", "NNool_31318733", "W", "R-1_nn.npz")
                if os.path.exists(q):
                    assert SC.sha256(q) == E.R1NN_SHA and np.array_equal(np.load(q)["W1"], W_R1)
                    rel = "; W_R1 == nn_ool_4/W/R-1_nn.npz's W1 (sha256 %s...)" % E.R1NN_SHA[:8]
        rng = np.random.default_rng(11)
        sh = (5, 12, 12, 12)
        d = jnp.asarray(rng.normal(size=sh) * np.array([1.0, 3e-2, 5.0, 1e-4, 0.7])[:, None, None, None])
        dp = jnp.asarray(0.6 * np.asarray(d) + 0.2 * rng.normal(size=sh) * np.asarray(d).std())
        Pj = E.device_params(P)
        c_r1 = np.asarray(E.fire_fn(W_R1, E.NET_R1)(Pj, d, dp))
        c_roll = np.asarray(SC.TP.roll_fn(E.OFF7)(jnp.asarray(W_R1), jnp.ones(5), d, dp))
        e1 = float(np.max(np.abs(c_r1 - c_roll)) / np.max(np.abs(c_roll)))
        assert e1 <= 1e-12, e1
        c_net = np.asarray(E.fire_fn(W_R1, E.NET)(Pj, d, dp))
        g_of, _ = NN.make_fns(False, None, "log")
        sd = np.maximum(np.max(np.abs(np.asarray(d)), axis=(1, 2, 3)), 1e-300)
        F10 = jnp.concatenate([d / sd[:, None, None, None], dp / sd[:, None, None, None]], axis=0)
        gnet = np.asarray(g_of(Pj, NN.feats_full(F10).astype(jnp.float32)))
        e2 = float(np.max(np.abs((c_net - c_r1) - (sd[:, None] * gnet.T).reshape(sh))) / np.max(np.abs(c_net)))
        assert e2 <= 1e-13, e2
        assert float(np.max(np.abs(c_net - c_r1))) > 1e-6 * float(np.max(np.abs(c_net)))      # the network term is there
        y_of, _ = NN.make_fns(True, W_R1, "log")
        c_ref = (sd[:, None] * np.asarray(y_of(Pj, NN.feats_full(F10.astype(jnp.float32)))).T).reshape(sh)
        e3 = float(np.max(np.abs(c_net - c_ref)) / np.max(np.abs(c_ref)))
        assert e3 <= E.CHECK_TOL, e3
        e4 = float(np.max(np.abs(np.asarray(E.ref_fn(W_R1, E.NET)(Pj, d, dp)) - c_ref)) / np.max(np.abs(c_ref)))
        assert e4 <= 1e-14, e4
        # NetCorr.correct with --check (the object the child builds)
        E.CHECK["on"] = True
        lin = types.SimpleNamespace(mode="ALT", g=0.4, rec=None, cnt=dict(fires=0, gate_open=0, no_dprev=0))
        o = E.NetCorr.from_lin(lin, E.load_st(E.NET, cf))
        assert o.chk["on"] and o.fn is None
        c, info = o.correct(None, 2, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
        assert np.array_equal(np.asarray(c), c_net) and info.get("lin") and lin.cnt["fires"] == 1
        assert o.chk["fires_checked"] == 1 and o.chk["max_rel"] <= E.CHECK_TOL and o.chk["failed"] == 0
        o2 = E.NetCorr.from_lin(types.SimpleNamespace(mode="ALT", g=0.4, rec=None, cnt=dict(fires=0, gate_open=0,
                                                                                            no_dprev=0)),
                                E.load_st(E.NET_R1, cf))
        c2, _ = o2.correct(None, 2, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
        assert np.array_equal(np.asarray(c2), c_r1) and o2.chk["max_rel"] <= E.CHECK_TOL_R1
        o._ref = lambda P_, d_, dp_: jnp.asarray(c_net * 1.01)
        try:
            o.correct(None, 3, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
            raise RuntimeError("a fire off its reference was not caught")
        except AssertionError as ex:
            assert "max rel" in str(ex)
        assert o.chk["failed"] == 1
    finally:
        E.PARAMS_SHA = old
        E.CHECK["on"] = False
    print("ok (7) jax CPU (%s weights%s): NET-R1's fire == j4_taskp.roll_fn on W_R1 (%.1e); NET-LS - NET-R1 == sd x "
          "j4_nn's network on float32 features (%.1e); NET-LS vs j4_nn's LS y_of on float32 features %.1e (tol %g), "
          "--check's reference == it (%.1e); NetCorr.correct: c == the fire, counters, a wrong reference raises" % (
              "the REAL pinned" if rp else "synthetic", rel, e1, e2, e3, E.CHECK_TOL, e4))


# ------------------------------------------------------------------------------------------------ (8) jax: memory gate
def test_memgate(root):
    rp = real_params()
    night = os.path.join(root, "mg_night")
    a = ns(night)
    H = SN.job_dir(a)
    for s in ("done", "W"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    old = E.PARAMS_SHA
    if rp:
        shutil.copy(rp, E.params_path(H))
    else:
        synth_params(E.params_path(H), seed=4)
        E.PARAMS_SHA = SC.sha256(E.params_path(H))
    try:
        assert SN.memgate_step(a) == 0
        g = J.rjson(os.path.join(H, "done", "snet_mem_gate.json"))
        assert g["ok"] and len(g["programs"]) == 3 and g["field_shape"] == [5, 64, 64, 64] and g["cache_bytes_on_card"] == 0
        assert g["budget_bytes"] == int(0.5 * NN.CARD_BYTES) and g["need_bytes"] <= g["budget_bytes"]
        assert g["resident_bytes"] == 4 * (70 * 32 + 32 + 32 * 32 + 32 + 32 * 5 + 5) + 8 * 350
        assert SN.memgate_step(a, card=g["need_bytes"], frac=0.5) == 6
        assert os.path.exists(os.path.join(H, "done", "snet_mem_gate_FAILED.json"))
    finally:
        E.PARAMS_SHA = old
    print("ok (8) memory gate at the real shapes (5 x 64^3, 3 programs): need %.3f GB <= 0.5 x 46068 MiB; resident = the "
          "weights only (%d bytes); refused (rc 6, FAILED json) on a card of half the need" % (
              g["need_bytes"] / 1e9, g["resident_bytes"]))


# ------------------------------------------------------------------------------------------------ (9) output sub-folder
def _bash(script, env):
    e = dict(os.environ)
    e.update(env)
    r = subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_out_sub(root):
    night = os.path.join(root, "night_sub")
    os.makedirs(night)
    a = ns(night)
    try:
        assert SN.job_dir(a) == os.path.join(night, "snet")
        os.environ["SNET_SUB"] = "snet_2"
        assert SN.job_dir(a) == os.path.join(night, "snet_2")
        SN.out_guard(a, os.path.join(night, "snet_2"))
        for bad_out in (os.path.join(night, "snet"), os.path.join(night, "sc")):
            expect_exit(lambda: SN.out_guard(a, bad_out), 2, "out_guard %s with SNET_SUB=snet_2" % bad_out)
        for bad in ("../snet_2", "a/b", "..", ".x", "snet 2"):
            os.environ["SNET_SUB"] = bad
            expect_exit(lambda: SN.job_dir(a), 2, "SNET_SUB=%r" % bad)
    finally:
        os.environ.pop("SNET_SUB", None)
    s = open(os.path.join(CODE, "j4_snet.slurm")).read()
    lines = s.splitlines()
    i0 = [i for i, x in enumerate(lines) if x.startswith("SNET_SUB=${SNET_SUB:-snet}")][0]
    sub_block = "\n".join(lines[i0:i0 + 5])                     # default, name check, export, H=, HN_SUB
    assert "H=$NIGHT/$SNET_SUB" in sub_block and "export HN_SUB=$SNET_SUB" in sub_block
    for v, rc_want in (("snet_2", 0), ("a/b", 2), ("../x", 2), ("", 0)):
        rc, out = _bash("set -u\n" + sub_block + '\necho "H=$H HN_SUB=$HN_SUB"', dict(NIGHT=night, SNET_SUB=v))
        assert rc == rc_want, (v, rc, out)
        if rc == 0:
            assert ("H=%s/%s HN_SUB=%s" % (night, v or "snet", v or "snet")) in out, out
    m = re.search(r"(?ms)^# >>> fresh-output guard.*?^# <<< fresh-output guard$", s)
    assert m, "fresh-output guard block missing"
    guard = "set -u\n" + m.group(0)
    H = os.path.join(night, "snet_2")                           # a new folder: accepted, JOB_ID written
    rc, out = _bash(guard, dict(H=H, SLURM_JOB_ID="111"))
    assert rc == 0 and open(os.path.join(H, "done", "JOB_ID")).read().strip() == "111", out
    rc, out = _bash(guard, dict(H=H, SLURM_JOB_ID="111"))       # the same job's requeue: accepted
    assert rc == 0, out
    rc, out = _bash(guard, dict(H=H, SLURM_JOB_ID="222"))       # another job: refused
    assert rc == 2 and "not reused" in out, out
    old = os.path.join(night, "snet")                           # the failed job's folder (its JOB_ID 31350896)
    os.makedirs(os.path.join(old, "done"))
    open(os.path.join(old, "done", "JOB_ID"), "w").write("31350896\n")
    open(os.path.join(old, "done", "smoke_FAILED.json"), "w").write("{}\n")
    before = sorted(os.listdir(os.path.join(old, "done")))
    rc, out = _bash(guard, dict(H=old, SLURM_JOB_ID="333"))
    assert rc == 2 and "not reused" in out and sorted(os.listdir(os.path.join(old, "done"))) == before, out
    assert open(os.path.join(old, "done", "JOB_ID")).read().strip() == "31350896"
    print("ok (9) output sub-folder: SNET_SUB=snet_2 -> NIGHT/snet_2 (and HN_SUB) in j4_snet.py and the slurm, default "
          "snet, non-plain names refused (exit 2); fresh-output guard (bash, verbatim): new folder accepted (done/JOB_ID), "
          "same job's requeue accepted, another job's folder and the failed snet folder refused (nothing written)")


def main():
    root = tempfile.mkdtemp(prefix="j4sn_test_")
    sub_env = os.environ.pop("SNET_SUB", None)      # tests (1)-(8) use the default folder whatever the slurm exports
    try:
        test_plan(root)
        test_entry(root)
        test_toy()
        test_near_identity(root)
        test_equal_error(root)
        test_slurm()
        assert "jax" not in sys.modules
        test_fire(root)
        test_memgate(root)
        test_out_sub(root)
        print("ALL OK")
    finally:
        if sub_env is not None:
            os.environ["SNET_SUB"] = sub_env
        restore()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
