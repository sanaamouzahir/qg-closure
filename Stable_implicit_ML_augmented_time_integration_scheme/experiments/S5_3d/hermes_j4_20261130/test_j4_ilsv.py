"""test_j4_ilsv.py -- tests of IL-SV (the solver retest of in-loop training round 1) on the REAL modules (j4_ilsv,
j4_ilsv_entry, j4_snet, j4_snet_entry, j4_sc, j4_ss, j4_sf, j4_nn, j4_iltr, hn_inloop, eq_passes, rhem3, hermlocked; the
numpy toy problem of integrators/tests for the loop, through test_j4_snet's wiring); jax on CPU only in the LAST tests:
 (1) plan: 112 runs (NPO, NPOT3, FPO, FPOT3 on the 28 rungs each), LIN_ALT_g0.4, exit on, the entry file with the child
     named, --stencil NPO-LS / F-PO, --cf NIGHT/ilsv, T3 arms with --child sc --variant T3, no --check in the runs;
     smoke FXP (no --check), NPOX / NPO / NPOT3 / FPO / FPOT3 (--check), KHr_64 N 203, three steps; S-cheap's names
     restored (also after an exception); out_guard (the read folders snet_2, il_r1_b, cap_t3 refused)
 (2) the entry: while FPO_SHA is open (ORCD_TO_FILL) every run is refused (exit 2); a map file that is not the pinned
     one, F-PO with other offsets: exit 2; other stencils / variants / children refused; 'sc' reaches S-cheap's main
     with --check removed and the names bound (load_stencil, StencilCorr = Dispatch, STENCILS); 'ss' reaches
     j4_ss.run_child with F-PO / T3 / --check, j4_ss.parser restored, j4_ss.py unchanged; Dispatch: NPO-LS -> NpoCorr
     (S-net's NET mode), NPO-X -> NpoCorr (NET-R1 mode), FX-P -> S-cheap's own StencilCorr, F-PO -> FpoCorr; every
     object charged charge_of(7), counters shared; F-PO's file in j4_iltr's np.savez layout
 (3) TOY WIRING (S-cheap's child wiring, 4 marches): FpoCorr (check off and on) == S-cheap's StencilCorr bit for bit,
     NpoCorr NPO-X == StencilCorr bit for bit, NpoCorr NPO-LS: same iteration and ledger; inside S-stop's T3 wrappers
     FpoCorr == StencilCorr bit for bit, 0 violations, theta_added 0; all built through Dispatch.from_lin
 (4) tables on S-net's REAL table (NIGHT/snet_2 in the job, else the laptop copy; sha256 == SNET_TABLE_SHA): with
     NPO := NET, NPOT3 := NETT3, FPO := C2, FPOT3 := A3 this job's equal_error reproduces S-net's sn_equal_error.csv
     (targets, C of the six methods, envelope rungs; <= 1e-9) and the four new-over-read ratios are 1; tables() on a
     NIGHT holding only S-net's table: 280 rows, the 168 read rows' C / eps / ok == the table's, all 112 own runs named
     failed, the four files written; identities(): consistent rows ok, a perturbed ratio named
 (5) the slurm: both partitions, requeue, USR1, the 14-node exclude, one L40S, 3:15; the constants read by sed == the
     modules'; the map-copy block (bash, verbatim): refused while FPO_SHA is open, copies + checks with pinned files,
     refused on a wrong source; the unit-test line holds this file with ILSV_REAL_REQUIRED=1; bash -n
 (9) the output sub-folder: env ILSV_SUB in j4_ilsv.py and the slurm; the fresh-output guard (bash, verbatim)
 (6) jax CPU: F-PO's fire (S-cheap's roll map) == j4_nn's offline linear path <= 1e-12, FpoCorr.correct with --check:
     c == the roll map, a wrong reference raises; NpoCorr NPO-LS == S-net's fire_fn, --check holds; NPO-X == roll map
 (7) jax CPU: the memory gate at the real shapes (5 programs) passes on the L40S budget, refuses on a tiny card
 (8) REAL INPUTS, one per source (the standing step after job 31427015): the two real map files (ILSV_NPO, ILSV_FPO;
     sha256 == the pinned constants) and one real in-loop record (cap_t3 KHr_64 N 215 step 0, an IL-V record of the
     round-1 table: NIGHT/cap_t3 in the job, else ILSV_NIGHT) read by j4_iltr's own il_records / il_fields; each map's
     solver fire (FpoCorr / NpoCorr, --check on) gives the record's r == the round-1 table's r (offline/rec/F-PO.csv,
     N-PO-s0.csv) within 1e-4 relative, and the other map's fire does not (> 1e-3).  ILSV_REAL_REQUIRED=1 (the job):
     missing inputs FAIL; otherwise the test reports PENDING.
    python -B test_j4_ilsv.py     (ILSV_NPO / ILSV_FPO / ILSV_NIGHT / ILSV_REC_DIR optional on the laptop)"""
import contextlib
import csv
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
import test_j4_snet as TS  # noqa: E402  (S-net's tests: its toy wiring and helpers; imports j4_snet; no jax)
import j4_ilsv as IL  # noqa: E402
import numpy as np  # noqa: E402

IE, E, SC, NN, SX, HI, J, SN = IL.IE, IL.E, IL.SC, IL.NN, IL.SX, IL.HI, IL.J, IL.SN
JSS, EP, TP, G10P = IL.JSS, TS.EP, TS.TP, TS.G10P
assert "jax" not in sys.modules, "the IL-SV modules imported jax"
DL = TS.DL
SAVED = dict(STENCILS=SC.STENCILS, load_stencil=SC.load_stencil, StencilCorr=SC.StencilCorr)
REAL_RID = ("KHr_64", 215, 0)                            # cap_t3, step 0: fires k 3 and 5, both IL-V rows of the table


def restore():
    for k, v in SAVED.items():
        setattr(SC, k, v)


def ns(night, **kw):
    return TS.ns(night, **dict(dict(sub="ilsv"), **kw))


expect_exit = TS.expect_exit


def synth_fpo(path, seed=0):
    """an F-PO file in j4_iltr's layout (np.savez(W1=..., offs=[[-1 if ax is None else ax, o] ...]), j4_iltr.run_all)"""
    rng = np.random.default_rng(seed)
    W = 0.05 * rng.normal(size=(5, 70))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, W1=W, offs=np.array([[-1 if ax is None else ax, o] for ax, o in NN.OFF7]))
    return W


@contextlib.contextmanager
def pinned(npo=None, fpo=None):
    """IE.NPO_SHA / IE.FPO_SHA bound to these files' sha256 (synthetic files) for the block"""
    old = IE.NPO_SHA, IE.FPO_SHA
    if npo:
        IE.NPO_SHA = SC.sha256(npo)
    if fpo:
        IE.FPO_SHA = SC.sha256(fpo)
    try:
        yield
    finally:
        IE.NPO_SHA, IE.FPO_SHA = old


def synth_cf(cf, seed=0):
    TS.synth_params(IE.npo_path(cf), seed=seed)
    synth_fpo(IE.fpo_path(cf), seed=seed + 1)
    return IE.npo_path(cf), IE.fpo_path(cf)


# ------------------------------------------------------------------------------------------------ (1) plan
def test_plan(root):
    night = os.path.join(root, "night")
    a = ns(night)
    H = IL.job_dir(a)
    names0 = {k: getattr(SC, k) for k in ("ARMS", "ARM", "cmd_of", "STENCILS", "fire_price", "SMOKE_RUNS")}
    P = IL.plan(a, H)
    assert len(P) == 112, len(P)
    assert [x[1] for x in P] == ["NPO"] * 28 + ["NPOT3"] * 28 + ["FPO"] * 28 + ["FPOT3"] * 28
    for i in range(4):
        assert [(x[2], x[3]) for x in P[28 * i:28 * (i + 1)]] == SC.RUNGS28
    for tid, aid, c, N, cmd, env, base in P:
        kind = "ss" if aid.endswith("T3") else "sc"
        assert cmd[2] == IL.ENTRY and cmd[3] == kind, cmd[:5]
        assert cmd[4] == "run" and cmd[cmd.index("--arm") + 1] == "LIN_ALT_g0.4" and cmd[cmd.index("--exit") + 1] == "on"
        assert cmd[cmd.index("--stencil") + 1] == (IE.NPO if aid.startswith("NPO") else IE.FPO)
        assert cmd[cmd.index("--cf") + 1] == H and "--check" not in cmd and "--max-steps" not in cmd
        if kind == "ss":
            assert cmd[cmd.index("--child") + 1] == "sc" and cmd[cmd.index("--variant") + 1] == "T3"
        else:
            assert "--variant" not in cmd and "--child" not in cmd
        assert base == os.path.join(H, "runs", IL.tag_il(aid)) and tid.startswith(IL.tag_il(aid))
    assert [IL.tag_il(x) for x in IL.OWN] == ["NPO_NPOLS_ALT_g0p4_exiton", "NPOT3_NPOLS_ALT_g0p4_exiton",
                                              "FPO_FPO_ALT_g0p4_exiton", "FPOT3_FPO_ALT_g0p4_exiton"]
    assert {k: getattr(SC, k) for k in names0} == names0
    try:
        with IL.il():
            raise ValueError("x")
    except ValueError:
        pass
    assert {k: getattr(SC, k) for k in names0} == names0
    it = IL.smoke_items(a, H)
    assert [x[0] for x in it] == list(IL.SMOKE_KEYS)
    want_st = dict(FXP=IE.FX_P, NPOX=IE.NPO_X, NPO=IE.NPO, NPOT3=IE.NPO, FPO=IE.FPO, FPOT3=IE.FPO)
    for key, cmd, env, c, N in it:
        assert (c, N) == ("KHr_64", 203) and cmd[cmd.index("--max-steps") + 1] == "3" and cmd[2] == IL.ENTRY
        assert ("--check" in cmd) == (key != "FXP"), key
        assert cmd[cmd.index("--stencil") + 1] == want_st[key], key
        assert cmd[3] == ("ss" if key.endswith("T3") else "sc"), key
        assert os.path.join(H, "smoke") in cmd[cmd.index("--out-root") + 1]
    for rd in ("snet_2", "il_r1_b", "cap_t3", "sc", "other"):
        expect_exit(lambda rd=rd: IL.out_guard(a, os.path.join(night, rd)), 2, "out_guard on %s" % rd)
    IL.out_guard(a, H)
    print("ok (1) plan: 112 runs (NPO, NPOT3, FPO, FPOT3 x 28; T3 arms with --child sc --variant T3), the entry file, "
          "--cf NIGHT/ilsv, no --check in the runs; smoke FXP / NPOX / NPO / NPOT3 / FPO / FPOT3 on KHr_64 N 203, three "
          "steps, --check on all but FXP; S-cheap's names restored (also after an exception); out_guard")


# ------------------------------------------------------------------------------------------------ (2) the entry
def test_entry(root):
    import j4_ss as SS
    cf = os.path.join(root, "cf")
    base = ["run", "--cf", cf, "--case", "KHr_64", "--N", "203", "--arm", "LIN_ALT_g0.4", "--exit", "on",
            "--out-root", os.path.join(root, "out"), "--lin", "x.npz", "--max-steps", "3"]
    pn, pf = synth_cf(cf)
    if IE.FPO_SHA is None:                                # the committed state until ORCD fills it: everything refused
        for st in IE.NAMES:
            expect_exit(lambda st=st: IE.main(["sc"] + base + ["--stencil", st]), 2, "FPO_SHA open: %s" % st)
        expect_exit(lambda: IE.load_fpo(cf), 2, "load_fpo with FPO_SHA open")
        open_note = "FPO_SHA open -> every name refused (exit 2); "
    else:
        open_note = "FPO_SHA pinned (%s...); " % IE.FPO_SHA[:8]
    cf_bad = os.path.join(root, "cf_badoffs")
    TS.synth_params(IE.npo_path(cf_bad), seed=9)
    os.makedirs(os.path.join(cf_bad, "W"), exist_ok=True)
    np.savez(IE.fpo_path(cf_bad), W1=np.zeros((5, 70)), offs=np.array([[-1, 0]] + [[0, 1]] * 6))
    with pinned(npo=IE.npo_path(cf_bad), fpo=pf):
        expect_exit(lambda: IE.main(["sc"] + base + ["--stencil", IE.NPO]), 2, "N-PO not the pinned file")
        expect_exit(lambda: IE.main(["sc"] + base + ["--stencil", IE.FX_P]), 2, "FX-P reads N-PO's file: not pinned")
    with pinned(npo=pn, fpo=IE.fpo_path(cf_bad)):
        expect_exit(lambda: IE.main(["sc"] + base + ["--stencil", IE.FPO]), 2, "F-PO not the pinned file")
        expect_exit(lambda: IE.load_fpo(cf_bad), 2, "F-PO with other offsets")
    sha_ss = SC.sha256(os.path.join(CODE, "j4_ss.py"))
    ic0, rc0, main0, orig_p = EP.install_corr, SS.run_child, SC.main, SS.parser
    try:
        with pinned(npo=pn, fpo=pf):
            for argv, what in ((["sc"] + base + ["--stencil", "A-L1"], "sc A-L1"),
                               (["sc"] + base + ["--stencil", E.NET], "sc NET-LS (S-net's name)"),
                               (["ss"] + base + ["--stencil", IE.NPO_X, "--child", "sc", "--variant", "T3"], "ss NPO-X"),
                               (["ss"] + base + ["--stencil", IE.FPO, "--child", "sc", "--variant", "T1"], "ss T1"),
                               (["ss"] + base + ["--stencil", IE.NPO, "--child", "x", "--variant", "T3"], "ss child x"),
                               (["xx"] + base, "kind xx")):
                try:
                    IE.main(argv)
                except SystemExit as ex:
                    assert ex.code not in (0, None), what
                else:
                    raise AssertionError("%s accepted" % what)
            got = {}
            SC.main = lambda argv: got.update(argv=list(argv), check=IE.CHECK["on"], ls=SC.load_stencil,
                                              sc=SC.StencilCorr, st=SC.STENCILS) or 0
            assert IE.main(["sc"] + base + ["--stencil", IE.FPO, "--check"]) == 0
            assert "--check" not in got["argv"] and got["check"] is True and got["argv"][0] == "run"
            assert got["ls"] is IE.load_st and got["sc"] is IE.Dispatch and set(IE.NAMES) <= set(got["st"])
            st = {n: IE.load_st(n, cf) for n in IE.NAMES}
            for n in (IE.NPO, IE.NPO_X, IE.FX_P):
                assert st[n]["W"].shape == (5, 70) and np.all(st[n]["sigma"] == 1) and st[n]["offs"] == IE.OFF7
                assert np.array_equal(st[n]["W"], st[IE.NPO]["W"]) and st[n]["sha256"] == IE.NPO_SHA
            assert st[IE.NPO]["net"] == E.NET and st[IE.NPO_X]["net"] == E.NET_R1 and "net" not in st[IE.FX_P]
            assert st[IE.FPO]["fpo"] and "net" not in st[IE.FPO] and st[IE.FPO]["sha256"] == IE.FPO_SHA
            assert np.array_equal(st[IE.FPO]["W"], np.load(pf)["W1"]) and st[IE.FPO]["offs"] == IE.OFF7
            assert np.all(st[IE.FPO]["sigma"] == 1)
            want = {IE.NPO: IE.NpoCorr, IE.NPO_X: IE.NpoCorr, IE.FX_P: SAVED["StencilCorr"], IE.FPO: IE.FpoCorr}
            for n, cls in want.items():
                lin = types.SimpleNamespace(mode="ALT", g=0.4, rec=None, cnt=dict(fires=0, gate_open=0, no_dprev=0))
                o = IE.Dispatch.from_lin(lin, st[n])
                assert type(o) is cls and o.cnt is lin.cnt and o.charge_n == SC.charge_of(7) and o.fn is None, n
                if cls is IE.NpoCorr:
                    assert o.net == st[n]["net"] and o.name == "net:%s" % n
            got.clear()
            SS.run_child = lambda a: got.update(vars(a)) or 0
            IE.CHECK["on"] = False
            assert IE.main(["ss"] + base + ["--stencil", IE.FPO, "--child", "sc", "--variant", "T3", "--check"]) == 0
            assert (got["stencil"], got["variant"], got["child"], got["check"], got["cf"]) == (IE.FPO, "T3", "sc", True, cf)
            assert IE.main(["ss"] + base + ["--stencil", IE.NPO, "--child", "sc", "--variant", "T3"]) == 0
            assert got["stencil"] == IE.NPO and SS.parser is orig_p
            ap = SS.parser()
            assert [x.choices for x in ap._actions if x.dest == "stencil"][0] == ("A-L1", SC.LADDER)
            assert SC.sha256(os.path.join(CODE, "j4_ss.py")) == sha_ss
    finally:
        EP.install_corr, SS.run_child, SC.main, SS.parser = ic0, rc0, main0, orig_p
        IE.CHECK["on"] = False
        restore()
    assert "jax" not in sys.modules
    print("ok (2) entry: %sa map file not the pinned one / F-PO with other offsets -> exit 2; other stencils (incl. "
          "S-net's NET-LS), variants, children refused; sc -> S-cheap's main with --check removed, names bound "
          "(load_stencil, StencilCorr = Dispatch, STENCILS); Dispatch: NPO-LS / NPO-X -> NpoCorr (S-net's NET / NET-R1 "
          "modes), FX-P -> S-cheap's StencilCorr, F-PO -> FpoCorr, all charge_of(7); ss -> j4_ss.run_child with F-PO / "
          "NPO-LS, T3, --check; j4_ss.parser restored, j4_ss.py unchanged; no jax" % open_note)


# ------------------------------------------------------------------------------------------------ (3) toy wiring
class ToyFpo(IE.FpoCorr):
    def _ensure(self):
        if not self._ready:
            self.fn, self._ready = TS.toy_fn, True
            self._ref = lambda d, dp: TS.toy_fn(None, None, d, dp)


class ToyNpo(IE.NpoCorr):
    def _ensure(self):
        if not self._ready:
            self.fn, self._ready = TS.toy_fn, True


def st_fpo():
    return dict(name=IE.FPO, W=np.zeros((5, 70)), sigma=np.ones(5), offs=list(IE.OFF7), path="-", sha256="-", fpo=True)


def st_npo(net):
    return dict(TS.st_net(net), name=IE.NPO if net == E.NET else IE.NPO_X)


def test_toy():
    f0, n0 = IE.FpoCorr, IE.NpoCorr
    IE.FpoCorr, IE.NpoCorr = ToyFpo, ToyNpo               # Dispatch builds the toy subclasses (the toy map, no jax)
    nf = 0
    try:
        for rej, dt in (((), 0.05), ((2, 5), 0.1), ((), 0.15), ((1,), 0.1)):
            fa = TS.factory(lambda l_: TS.ToyStencil.from_lin(l_, TS.st_plain()))
            a_ = TP.march(fa, G10P, dt, reject=rej)
            for chk in (False, True):
                IE.CHECK["on"] = chk
                fb = TS.factory(lambda l_: IE.Dispatch.from_lin(l_, st_fpo()))
                b_ = TP.march(fb, G10P, dt, reject=rej)
                ok, why = TP.same(a_, b_)
                assert ok, ("FpoCorr vs StencilCorr", dt, chk, why)
                c = fb.RHEM3.box["corr"]
                assert type(c) is ToyFpo and c.cnt["fires"] == fa.RHEM3.box["corr"].cnt["fires"]
                assert c.chk["fires_checked"] == (c.cnt["fires"] if chk else 0) and c.chk["failed"] == 0
                nf += c.cnt["fires"]
            IE.CHECK["on"] = False
            fx = TS.factory(lambda l_: IE.Dispatch.from_lin(l_, st_npo(E.NET_R1)))
            x_ = TP.march(fx, G10P, dt, reject=rej)
            ok, why = TP.same(a_, x_)
            assert ok and type(fx.RHEM3.box["corr"]) is ToyNpo, ("NpoCorr NPO-X vs StencilCorr", dt, why)
            fn = TS.factory(lambda l_: IE.Dispatch.from_lin(l_, st_npo(E.NET)))
            n_ = TP.march(fn, G10P, dt, reject=rej)
            assert np.array_equal(np.asarray(a_[1]["u"]), np.asarray(n_[1]["u"])) and dict(a_[0].cnt.d) == dict(n_[0].cnt.d)
            assert a_[0].led.counts == n_[0].led.counts
            bs1, bs2 = {}, {}
            IE.CHECK["on"] = True
            x1 = TP.march(TS.factory(lambda l_: TS.ToyStencil.from_lin(l_, TS.st_plain()), "T3", bs1), G10P, dt, reject=rej)
            x2 = TP.march(TS.factory(lambda l_: IE.Dispatch.from_lin(l_, st_fpo()), "T3", bs2), G10P, dt, reject=rej)
            IE.CHECK["on"] = False
            ok, why = TP.same(x1, x2)
            assert ok, ("T3: FpoCorr vs StencilCorr", dt, why)
            for b in (bs1, bs2):
                cnt = {}
                for s in b.get("states", []):
                    for k, v in s["cnt"].items():
                        cnt[k] = cnt.get(k, 0) + v
                assert cnt.get("violations", 0) == 0 and cnt.get("theta_added", 0) == 0, cnt
            assert len(bs1["log"]) == len(bs2["log"])
    finally:
        IE.FpoCorr, IE.NpoCorr = f0, n0
        IE.CHECK["on"] = False
    assert nf > 0 and "jax" not in sys.modules
    print("ok (3) toy wiring through Dispatch.from_lin (4 marches, %d F-PO fires): FpoCorr (--check off and on) == "
          "S-cheap's StencilCorr bit for bit; NpoCorr NPO-X == StencilCorr bit for bit; NPO-LS: same iteration and "
          "ledger; under S-stop's T3 wrappers FpoCorr == StencilCorr bit for bit, 0 violations, theta_added 0" % nf)


# ------------------------------------------------------------------------------------------------ (4) tables
def snet_report():
    """S-net's report folder: NIGHT/snet_2/report in the job (NIGHT exported), else the laptop copy; None if absent"""
    c = []
    if os.environ.get("NIGHT"):
        c.append(os.path.join(os.environ["NIGHT"], IL.SNET_SUB, "report"))
    else:
        c += [os.path.join(d, "solver_job_results_20261130", "Snet_31354338", "report") for d in DL]
    for p in c:
        if os.path.exists(os.path.join(p, "sn_table.csv")):
            return p
    return None


def test_tables(root):
    rep = snet_report()
    if os.environ.get("ILSV_REAL_REQUIRED") == "1":
        assert rep, "job mode: S-net's table not found under NIGHT/%s/report" % IL.SNET_SUB
    msg = "SKIPPED (S-net's table not here)"
    if rep:
        tab = os.path.join(rep, "sn_table.csv")
        assert SC.sha256(tab) == IL.SNET_TABLE_SHA, "S-net's table is not the pinned one"
        rows = []
        for r in csv.DictReader(open(tab, newline="")):
            r = {k: SC._num(v) for k, v in r.items()}
            rows.append(r)
            m = {"NET": "NPO", "NETT3": "NPOT3", "C2": "FPO", "A3": "FPOT3"}.get(r["arm_id"])
            if m:
                rows.append(dict(r, arm_id=m))
        ee = IL.equal_error(rows)
        ref = list(csv.DictReader(open(os.path.join(rep, "sn_equal_error.csv"), newline="")))
        assert len(ee) == len(ref) == 24, (len(ee), len(ref))
        worst = 0.0
        for x, y in zip(ee, ref):
            assert x["case"] == y["case"] and x["target_index"] == int(y["target_index"])
            for k in ("eps_target", "C_HERM", "C_AA1", "C_C2", "C_A3", "C_NET", "C_NETT3"):
                worst = max(worst, abs(float(x[k]) - float(y[k])) / abs(float(y[k])))
            for m in ("HERM", "AA1", "C2", "A3", "NET", "NETT3"):
                assert x["envelope_rungs_%s" % m] == y["envelope_rungs_%s" % m], (x["case"], m)
            for k in ("NPO_over_NET", "NPOT3_over_NETT3", "FPO_over_C2", "FPOT3_over_A3"):
                assert abs(x[k] - 1) < 1e-12, (k, x[k])
            assert abs(x["NPO_over_HERM"] - float(y["NET_over_HERM"])) < 1e-9
        assert worst <= 1e-9, worst
        # tables() on a NIGHT holding only S-net's table: the read rows == the table's
        night = os.path.join(root, "tab_night")
        os.makedirs(os.path.join(night, IL.SNET_SUB, "report"))
        shutil.copy(tab, os.path.join(night, IL.SNET_SUB, "report", "sn_table.csv"))
        a = ns(night)
        H = IL.job_dir(a)
        bad = IL.tables(a, H)
        assert len(bad) == 112, len(bad)
        t = list(csv.DictReader(open(os.path.join(H, "report", "il_table.csv"), newline="")))
        assert len(t) == 280 and [r["arm_id"] for r in t[:10]] == list(IL.METHODS)
        src = {(r["arm_id"], r["case"], r["N"]): r for r in csv.DictReader(open(tab, newline=""))}
        nread = 0
        for r in t:
            if r["arm_id"] in IL.REFS_READ:
                s = src[(r["arm_id"], r["case"], r["N"])]
                assert (r["C"], r["eps"], r["ok"], r["ppafs"]) == (s["C"], s["eps"], s["ok"], s["ppafs"]), r["arm_id"]
                nread += 1
        assert nread == 168
        st = J.rjson(os.path.join(H, "report", "il_status.json"))
        assert st["read_rows_missing"] == [] and st["snet_table"]["sha256"] == IL.SNET_TABLE_SHA
        msg = "== S-net's sn_equal_error.csv (24 rows, worst %.1e; envelope rungs equal; new-over-read ratios 1); tables() " \
              "on S-net's table: 168 read rows == its cells" % worst
    night = os.path.join(root, "empty_night")
    a = ns(night)
    H = IL.job_dir(a)
    os.makedirs(os.path.join(H, "report"))
    bad = IL.tables(a, H)
    assert len(bad) == 112, len(bad)
    for f in ("il_table.csv", "il_fire_counts.csv", "il_equal_error.csv", "il_status.json"):
        assert os.path.exists(os.path.join(H, "report", f)), f
    t = list(csv.DictReader(open(os.path.join(H, "report", "il_table.csv"), newline="")))
    assert len(t) == 280 and list(t[0])[:4] == ["label", "case", "N", "dt"]
    assert len(J.rjson(os.path.join(H, "report", "il_status.json"))["read_rows_missing"]) == 168
    r = dict(arm_id="NPO", ok=True, case="KHr_64", N=203, C=100.0, eps=2e-8, C_HERM=200.0, r_C=0.5, r_eps=None)
    for v, Cv, ev in (("AA1", 125.0, 4e-8), ("C2", 80.0, 1e-8), ("A3", 50.0, 2e-8), ("NET", 100.0, 2e-8), ("NETT3", 25.0, 1e-8)):
        r.update({"C_%s" % v: Cv, "eps_%s" % v: ev, "r_C_vs_%s" % v: 100.0 / Cv, "r_eps_vs_%s" % v: 2e-8 / ev})
    x = IL.identities([r])
    assert x["ok"] and x["checked"] == 11, x
    x = IL.identities([dict(r, r_C_vs_C2=1.26)])
    assert not x["ok"] and "r_C_vs_C2" in x["problems"][0], x
    print("ok (4) tables %s; on an empty night: 280 rows (HERM, AA1, C2, A3, NET, NETT3 read + NPO, NPOT3, FPO, FPOT3 "
          "per rung), all 112 own runs named failed, 168 read rows named missing; row identities checked / refused" % msg)


# ------------------------------------------------------------------------------------------------ (5) the slurm
def _bash(script, env):
    e = dict(os.environ)
    e.update(env)
    r = subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_slurm(root):
    p = os.path.join(CODE, "j4_ilsv.slurm")
    s = open(p).read()
    head = [x for x in s.splitlines() if x.startswith("#SBATCH")]
    want = ["#SBATCH -p mit_normal_gpu,mit_preemptable", "#SBATCH --gres=gpu:l40s:1",
            "#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,"
            "node1600,node3205,node3505,node3512", "#SBATCH -c 16", "#SBATCH --mem=160G", "#SBATCH --time=03:15:00",
            "#SBATCH --requeue", "#SBATCH --signal=B:USR1@600", "#SBATCH -J j4_ilsv", "#SBATCH --open-mode=append"]
    assert head == want, head
    src = open(os.path.join(CODE, "j4_ilsv_entry.py")).read()
    for k in ("NPO_SRC", "NPO_NAME", "FPO_SRC", "FPO_NAME"):
        assert re.search(r'^%s = "([^"]*)"' % k, src, re.M).group(1) == getattr(IE, k), k
    m = re.search(r'^NPO_SHA = "([0-9a-f]{64})"', src, re.M)
    assert m and m.group(1) == IE.NPO_SHA
    m = re.search(r'^FPO_SHA = "([0-9a-f]{64})"', src, re.M)
    assert (m.group(1) if m else None) == IE.FPO_SHA
    srcd = open(os.path.join(CODE, "j4_ilsv.py")).read()
    assert re.search(r'^SNET_TABLE_SHA = "([0-9a-f]{64})"', srcd, re.M).group(1) == IL.SNET_TABLE_SHA
    assert re.search(r'^SNET_TABLE = "([^"]*)"', srcd, re.M).group(1) == IL.SNET_TABLE
    ut = s[s.index("# >>> unit tests"):s.index("# <<< unit tests")]
    assert "test_j4_ilsv.py" in ut and "ILSV_REAL_REQUIRED=1" in ut and "ILSV_NPO=$NDST" in ut and "ILSV_FPO=$FDST" in ut
    assert "j4_ilsv.py all" in s and "H=$NIGHT/$ILSV_SUB" in s and "ILSV_SUB=${ILSV_SUB:-ilsv}" in s
    for w in ("MAIN=", "POOLR", "LAD=", "IL2_GUARD", "SNET_SUB="):
        assert w not in s, w
    if not shutil.which("bash"):
        print("ok (5) slurm (headers, constants by sed; bash not here: blocks not run)")
        return
    r = subprocess.run(["bash", "-n", p], capture_output=True)
    assert r.returncode == 0, r.stderr
    blk = re.search(r"(?ms)^# >>> map copies$.*?^# <<< map copies$", s).group(0)
    night, T = os.path.join(root, "sl_night"), os.path.join(root, "sl_T")
    os.makedirs(T)
    H = os.path.join(night, "ilsv")
    os.makedirs(os.path.join(H, "W"))
    pn, pf = synth_cf(os.path.join(night, "il_r1_b", "_tmp"))
    os.makedirs(os.path.join(night, "il_r1_b", "train", "LS_s0"))
    os.makedirs(os.path.join(night, "il_r1_b", "W"))
    shutil.move(pn, os.path.join(night, IE.NPO_SRC))
    shutil.move(pf, os.path.join(night, IE.FPO_SRC))
    sn_, sf_ = SC.sha256(os.path.join(night, IE.NPO_SRC)), SC.sha256(os.path.join(night, IE.FPO_SRC))

    def entry_with(nsha, fsha):
        t = re.sub(r'(?m)^NPO_SHA = .*$', 'NPO_SHA = "%s"' % nsha, src)
        t = re.sub(r'(?m)^FPO_SHA = .*$', ('FPO_SHA = "%s"' % fsha) if fsha else "FPO_SHA = None", t)
        open(os.path.join(T, "j4_ilsv_entry.py"), "w").write(t)
    env = dict(NIGHT=night, T=T, H=H)
    entry_with(sn_, None)                                 # FPO_SHA open: refused, nothing copied
    rc, out = _bash("set -u\n" + blk, env)
    assert rc == 2 and "FPO_SHA not pinned" in out and not os.listdir(os.path.join(H, "W")), out
    entry_with(sn_, "0" * 64)                             # pinned to another file: refused
    rc, out = _bash("set -u\n" + blk, env)
    assert rc == 2 and "not the pinned F-PO" in out and not os.listdir(os.path.join(H, "W")), out
    entry_with(sn_, sf_)                                  # pinned: copied and checked
    rc, out = _bash("set -u\n" + blk, env)
    assert rc == 0, out
    assert SC.sha256(os.path.join(H, "W", IE.NPO_NAME)) == sn_ and SC.sha256(os.path.join(H, "W", IE.FPO_NAME)) == sf_
    open(os.path.join(H, "W", IE.FPO_NAME), "ab").write(b"x")     # a spoiled copy: refused
    rc, out = _bash("set -u\n" + blk, env)
    assert rc == 2 and "the copy" in out, out
    print("ok (5) slurm: mit_normal_gpu + mit_preemptable, requeue, USR1 600 s, the 14-node exclude, one L40S, 3:15; the "
          "constants read by sed == the modules' (FPO_SHA %s); map-copy block (bash, verbatim): FPO_SHA open -> refused, "
          "nothing copied; a wrong pin -> refused; pinned -> both copied and checked; a spoiled copy -> refused; the "
          "unit-test line holds this file with ILSV_REAL_REQUIRED=1; bash -n" % (IE.FPO_SHA or "open"))


# ------------------------------------------------------------------------------------------------ (9) output sub-folder
def test_out_sub(root):
    night = os.path.join(root, "night_sub")
    os.makedirs(night)
    a = ns(night)
    try:
        assert IL.job_dir(a) == os.path.join(night, "ilsv")
        os.environ["ILSV_SUB"] = "ilsv_2"
        assert IL.job_dir(a) == os.path.join(night, "ilsv_2")
        IL.out_guard(a, os.path.join(night, "ilsv_2"))
        expect_exit(lambda: IL.out_guard(a, os.path.join(night, "ilsv")), 2, "out_guard ilsv with ILSV_SUB=ilsv_2")
        for bad in ("../x", "a/b", "..", ".x", "il sv"):
            os.environ["ILSV_SUB"] = bad
            expect_exit(lambda: IL.job_dir(a), 2, "ILSV_SUB=%r" % bad)
        os.environ["ILSV_SUB"] = "snet_2"                 # a folder this job reads
        expect_exit(lambda: IL.out_guard(a, IL.job_dir(a)), 2, "ILSV_SUB=snet_2")
    finally:
        os.environ.pop("ILSV_SUB", None)
    if not shutil.which("bash"):
        print("ok (9) output sub-folder (python side; bash not here)")
        return
    s = open(os.path.join(CODE, "j4_ilsv.slurm")).read()
    lines = s.splitlines()
    i0 = [i for i, x in enumerate(lines) if x.startswith("ILSV_SUB=${ILSV_SUB:-ilsv}")][0]
    sub_block = "\n".join(lines[i0:i0 + 5])
    assert "H=$NIGHT/$ILSV_SUB" in sub_block and "export HN_SUB=$ILSV_SUB" in sub_block
    for v, rc_want in (("ilsv_2", 0), ("a/b", 2), ("../x", 2), ("", 0)):
        rc, out = _bash("set -u\n" + sub_block + '\necho "H=$H HN_SUB=$HN_SUB"', dict(NIGHT=night, ILSV_SUB=v))
        assert rc == rc_want, (v, rc, out)
        if rc == 0:
            assert ("H=%s/%s HN_SUB=%s" % (night, v or "ilsv", v or "ilsv")) in out, out
    guard = "set -u\n" + re.search(r"(?ms)^# >>> fresh-output guard.*?^# <<< fresh-output guard$", s).group(0)
    H = os.path.join(night, "ilsv")
    rc, out = _bash(guard, dict(H=H, SLURM_JOB_ID="111"))
    assert rc == 0 and open(os.path.join(H, "done", "JOB_ID")).read().strip() == "111", out
    assert _bash(guard, dict(H=H, SLURM_JOB_ID="111"))[0] == 0
    rc, out = _bash(guard, dict(H=H, SLURM_JOB_ID="222"))
    assert rc == 2 and "not reused" in out, out
    print("ok (9) output sub-folder: ILSV_SUB=ilsv_2 -> NIGHT/ilsv_2 (and HN_SUB) in j4_ilsv.py and the slurm, default "
          "ilsv, non-plain names and read folders refused (exit 2); fresh-output guard (bash, verbatim): new folder "
          "accepted (done/JOB_ID), the same job's requeue accepted, another job's folder refused")


# ------------------------------------------------------------------------------------------------ (6) jax: the fires
def real_maps():
    """(npo, fpo) files named by ILSV_NPO / ILSV_FPO whose sha256 equal the pinned constants, else None each"""
    out = []
    for env, want in (("ILSV_NPO", IE.NPO_SHA), ("ILSV_FPO", IE.FPO_SHA)):
        p = os.environ.get(env) or ""
        out.append(p if p and os.path.exists(p) and want and SC.sha256(p) == want else None)
    return out


def map_cf(root, name, seed):
    """a cf folder with the real map files when present (pinned), else synthetic files bound for the test"""
    rn, rf = real_maps()
    cf = os.path.join(root, name)
    pn, pf = synth_cf(cf, seed)
    if rn:
        shutil.copy(rn, pn)
    if rf:
        shutil.copy(rf, pf)
    return cf, pn, pf, ("real" if rn else "synthetic", "real" if rf else "synthetic")


def lin_ns():
    return types.SimpleNamespace(mode="ALT", g=0.4, rec=None, cnt=dict(fires=0, gate_open=0, no_dprev=0))


def test_fire(root):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    cf, pn, pf, kinds = map_cf(root, "cf6", 5)
    with pinned(npo=pn, fpo=pf):
        st = {n: IE.load_st(n, cf) for n in IE.NAMES}
        rng = np.random.default_rng(12)
        sh = (5, 12, 12, 12)
        d = jnp.asarray(rng.normal(size=sh) * np.array([1.0, 3e-2, 5.0, 1e-4, 0.7])[:, None, None, None])
        dp = jnp.asarray(0.6 * np.asarray(d) + 0.2 * rng.normal(size=sh) * np.asarray(d).std())
        roll = SC.TP.roll_fn(IE.OFF7)
        one = jnp.ones(5)
        c_roll_f = np.asarray(roll(jnp.asarray(st[IE.FPO]["W"]), one, d, dp))
        c_off_f = np.asarray(IE.fpo_ref_fn(st[IE.FPO]["W"])(d, dp))
        e1 = float(np.max(np.abs(c_roll_f - c_off_f)) / np.max(np.abs(c_off_f)))
        assert e1 <= IE.CHECK_TOL_FPO, e1
        IE.CHECK["on"] = True
        try:
            o = IE.Dispatch.from_lin(lin_ns(), st[IE.FPO])
            c, info = o.correct(None, 2, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
            assert np.array_equal(np.asarray(c), c_roll_f) and o.cnt["fires"] == 1 and o.chk["fires_checked"] == 1
            assert o.chk["max_rel"] <= IE.CHECK_TOL_FPO and o.chk["failed"] == 0
            o._ref = lambda d_, dp_: jnp.asarray(c_off_f * 1.01)
            try:
                o.correct(None, 3, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
                raise RuntimeError("an F-PO fire off its reference was not caught")
            except AssertionError as ex:
                assert "max rel" in str(ex)
            Pj = E.device_params(st[IE.NPO]["P"])
            c_net = np.asarray(E.fire_fn(st[IE.NPO]["W"], E.NET)(Pj, d, dp))
            on = IE.Dispatch.from_lin(lin_ns(), st[IE.NPO])
            c2, _ = on.correct(None, 2, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
            assert np.array_equal(np.asarray(c2), c_net) and on.chk["failed"] == 0 and on.chk["max_rel"] <= IE.CHECK_TOL_NPO
            ox = IE.Dispatch.from_lin(lin_ns(), st[IE.NPO_X])
            c3, _ = ox.correct(None, 2, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
            c_roll_x = np.asarray(roll(jnp.asarray(st[IE.FX_P]["W"]), one, d, dp))
            e3 = float(np.max(np.abs(np.asarray(c3) - c_roll_x)) / np.max(np.abs(c_roll_x)))
            assert e3 <= IE.CHECK_TOL_X and ox.chk["failed"] == 0, e3
            assert float(np.max(np.abs(c_net - c_roll_x))) > 1e-6 * float(np.max(np.abs(c_net)))     # the network is there
        finally:
            IE.CHECK["on"] = False
    print("ok (6) jax CPU (N-PO %s, F-PO %s): F-PO's roll map == j4_nn's offline linear path (%.1e <= 1e-12); FpoCorr with "
          "--check: c == the roll map, a wrong reference raises; NpoCorr NPO-LS == S-net's fire_fn, --check held; NPO-X == "
          "the roll map on F-X (%.1e)" % (kinds[0], kinds[1], e1, e3))


# ------------------------------------------------------------------------------------------------ (7) jax: memory gate
def test_memgate(root):
    night = os.path.join(root, "mg_night")
    a = ns(night)
    H = IL.job_dir(a)
    os.makedirs(os.path.join(H, "done"), exist_ok=True)
    rn, rf = real_maps()
    pn, pf = synth_cf(H, 7)
    if rn:
        shutil.copy(rn, pn)
    if rf:
        shutil.copy(rf, pf)
    with pinned(npo=pn, fpo=pf):
        assert IL.memgate_step(a) == 0
        g = J.rjson(os.path.join(H, "done", "il_mem_gate.json"))
        assert g["ok"] and len(g["programs"]) == 5 and g["field_shape"] == [5, 64, 64, 64] and g["cache_bytes_on_card"] == 0
        assert g["budget_bytes"] == int(0.5 * NN.CARD_BYTES) and g["need_bytes"] <= g["budget_bytes"]
        assert g["resident_bytes"] == 4 * (70 * 32 + 32 + 32 * 32 + 32 + 32 * 5 + 5) + 8 * 350 + 8 * 350 + 40
        assert IL.memgate_step(a, card=g["need_bytes"], frac=0.5) == 6
        assert os.path.exists(os.path.join(H, "done", "il_mem_gate_FAILED.json"))
    print("ok (7) memory gate at the real shapes (5 x 64^3, 5 programs): need %.3f GB <= 0.5 x 46068 MiB; resident = "
          "both maps' weights (%d bytes); refused (rc 6, FAILED json) on a card of half the need" % (
              g["need_bytes"] / 1e9, g["resident_bytes"]))


# ------------------------------------------------------------------------------------------------ (8) REAL INPUTS
def real_sources():
    """-> (night with cap_t3, the round-1 table's offline/rec folder, npo, fpo, why missing)"""
    import j4_iltr as IT
    night = os.environ.get("NIGHT") or os.environ.get("ILSV_NIGHT") or ""
    rec_dir = os.environ.get("ILSV_REC_DIR") or (os.path.join(night, IE.ROUND1, "offline", "rec") if os.environ.get("NIGHT")
                                                  else "")
    if not rec_dir:
        for d in DL:
            q = os.path.join(d, "solver_job_results_20261130", "InloopR1_31433287", "offline", "rec")
            if os.path.isdir(q):
                rec_dir = q
    npo, fpo = real_maps()
    miss = []
    if not npo:
        miss.append("N-PO s0 file (ILSV_NPO, sha256 %s)" % IE.NPO_SHA)
    if not fpo:
        miss.append("F-PO file (ILSV_FPO, sha256 %s)" % IE.FPO_SHA)
    capd = None
    if night:
        try:
            capd = IT.run_dirs(night, "cap_t3").get(REAL_RID[:2])
        except Exception:                                 # noqa: BLE001  named below
            capd = None
    if not capd or not os.path.exists(os.path.join(capd, "cap", "step%05d.npz" % REAL_RID[2])):
        miss.append("cap_t3 %s N %d step %d npz (NIGHT / ILSV_NIGHT)" % REAL_RID)
    for m in ("F-PO", "N-PO-s0"):
        if not rec_dir or not os.path.exists(os.path.join(rec_dir, "%s.csv" % m)):
            miss.append("the round-1 table's offline/rec/%s.csv" % m)
    return night, rec_dir, npo, fpo, capd, miss


def r_of(e, c, w):
    """j4_nn.r_of_record's r: sqrt(sum_f w_f^2 |e_f - c_f|^2 / sum_f w_f^2 |e_f|^2)"""
    w2 = np.asarray(w, np.float64) ** 2
    res = np.sum(((e - c).reshape(5, -1)) ** 2, axis=1)
    e2 = np.sum((e.reshape(5, -1)) ** 2, axis=1)
    return float(np.sqrt(np.sum(w2 * res) / np.sum(w2 * e2)))


def test_real_inputs(root):
    import j4_iltr as IT
    night, rec_dir, npo, fpo, capd, miss = real_sources()
    if miss:
        if os.environ.get("ILSV_REAL_REQUIRED") == "1":
            raise AssertionError("job mode: real inputs missing: %s" % miss)
        print("PENDING (8) real inputs, one per source: missing %s" % miss)
        return "pending"
    import jax
    jax.config.update("jax_enable_x64", True)
    cf = os.path.join(root, "cf8")
    os.makedirs(os.path.join(cf, "W"))
    shutil.copy(npo, IE.npo_path(cf))
    shutil.copy(fpo, IE.fpo_path(cf))
    st = {n: IE.load_st(n, cf) for n in (IE.NPO, IE.FPO)}
    recs, _ = IT.il_records(night, "cap_t3", {REAL_RID[:2]: capd})
    sel = [r for r in recs if r["step"] == REAL_RID[2] and r["kind"] in IT.FIRE_KINDS and r["set"] == "ILV"]
    assert sel, "no IL-V fire record at step %d" % REAL_RID[2]
    tab = {}
    for m in ("F-PO", "N-PO-s0"):
        for r in csv.DictReader(open(os.path.join(rec_dir, "%s.csv" % m), newline="")):
            tab[(m, r["rid"])] = float(r["r"])
    out = []
    IE.CHECK["on"] = True
    try:
        for rec in sel:
            z = np.load(rec["npz"], allow_pickle=False)
            F10, e, ea, sd, w = IT.il_fields(rec, "tight", z)
            k = rec["k"]
            d = np.asarray(z["d_%02d" % k], np.float64)
            dp = np.asarray(z["d_%02d" % (k - 1)], np.float64)
            c = {}
            for n in (IE.NPO, IE.FPO):
                o = IE.Dispatch.from_lin(lin_ns(), st[n])
                cc, _ = o.correct(None, k, None, d, 1.0, dict(d_prev=dp), 0.5, None, 0.01, 0.0)
                assert cc is not None and o.chk["failed"] == 0 and o.chk["fires_checked"] == 1, n
                c[n] = np.asarray(cc)
            for n, m, other in ((IE.FPO, "F-PO", IE.NPO), (IE.NPO, "N-PO-s0", IE.FPO)):
                want = tab[(m, rec["rid"])]
                got = r_of(e, c[n], w)
                oth = r_of(e, c[other], w)
                rel, rel_o = abs(got / want - 1), abs(oth / want - 1)
                assert rel <= 1e-4, (rec["rid"], m, got, want, rel)
                assert rel_o > 1e-3, (rec["rid"], m, "the other map also matches", oth, want)
                out.append((rec["rid"], m, got, want, rel, rel_o))
    finally:
        IE.CHECK["on"] = False
    print("ok (8) REAL INPUTS, one per source (N-PO s0 %s..., F-PO %s..., cap_t3 %s N %d step %d via j4_iltr.il_records / "
          "il_fields): the solver fire of each map (--check held) gives the round-1 table's r: %s; the other map's fire "
          "does not (> 1e-3)" % (IE.NPO_SHA[:8], IE.FPO_SHA[:8], REAL_RID[0], REAL_RID[1], REAL_RID[2],
                                 "; ".join("k %s step %s %s r %.6g vs %.6g (%.1e; other %.1e)" % (
                                     x[0].split("|")[-1], x[0].split("|")[-2], x[1], x[2], x[3], x[4], x[5]) for x in out)))
    return "ok"


def main():
    root = tempfile.mkdtemp(prefix="j4ilsv_test_")
    sub_env = os.environ.pop("ILSV_SUB", None)
    try:
        test_plan(root)
        test_entry(root)
        test_toy()
        test_tables(root)
        test_slurm(root)
        test_out_sub(root)
        assert "jax" not in sys.modules
        test_fire(root)
        test_memgate(root)
        st = test_real_inputs(root)
        print("ALL OK" + (" (test 8 PENDING: real inputs not here)" if st == "pending" else ""))
    finally:
        if sub_env is not None:
            os.environ["ILSV_SUB"] = sub_env
        restore()
        IE.CHECK["on"] = False
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
