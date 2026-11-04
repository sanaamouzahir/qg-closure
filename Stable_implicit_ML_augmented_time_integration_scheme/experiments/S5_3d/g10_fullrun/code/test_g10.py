"""test_g10.py -- laptop tests of the g10 full-run job (CPU, numpy only, no jax; ONE python process; tiny toys).
    python -B experiments/S5_3d/g10_fullrun/code/test_g10.py     (env S5_EXPERIMENTS = the main tree's experiments)
 (1) the preset: rhem3.PRESETS['g10'] = the 7 locked switches; preset_override; unknown preset / bad override key /
     a non-g7 rule set refused; preset None leaves every option untouched;
 (2) g7 BIT-IDENTICAL to 2e3e65c6 (the night commit): toy marches with the defaults + halves, the night control bn_B
     and bn_est: states, counters, ledger equal;
 (3) the preset path = the explicit switches: a march built exactly as nnj.scheme + hfa.wire_scheme build it (RULES_G7,
     warm start on, then the wiring's warm start off / halves, then {'preset': 'g10'}) is bit-identical to the 2e3e65c6
     scheme with the explicit bn_est options (= g10), and g10_id (preset + override) to job 27818706's arm-4 options;
     the preset record carries the name and every effective switch;
 (4) hfa: the g10 arms; expected_options = the old option check for EVERY non-preset arm (bit-identical driver), and
     base + the preset's switches for the g10 arms;
 (5) g10 import on a synthetic tree: byte-identical copies, idempotent, the night's copy of a stored run with other
     bytes REFUSED, a night-only run imported;
 (6) the identity rule (g10.judge) on job 27818706's real arm-4 row (laptop copy): a rerun with a new zero counter key
     PASSES (key listed); a non-zero new key, a changed count, a 1-ulp error change or a changed switch FAIL;
 (7) the report on rows of the night job relabelled as the 4 arms (laptop copies): headline = total - start, net / plain
     ratios, the ARK3 pairs; the preset / locked-value checks catch a row without the preset record;
 (8) the import-order machine check (job 27859760 stage-0 bug, a recurrence of the 22 Oct jax-first class): with a stub
     jax importable, bn_probe.main and g10.identity import nnj BEFORE jax is imported (nnj's assert never trips);
 (9) g10.slurm gates match the files; bn / hfr / hfa slurm gates restamped; bash -n of g10.slurm / g10_stages.sh."""
import copy
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, HERE, os.path.join(S5, "halves_fullT_vs_ark3", "code"), os.path.join(S5, "beat_ark3_night", "code"),
           os.path.join(S5, "halves_fd_relstop", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import test_bn as TB  # noqa: E402  (the numpy toy problem and the march helper of the night job)

MAIN = TB.MAIN
BASE = "2e3e65c6"
RESULTS = []
LOCKED = {"jf": "fd", "piece_stop": "relative", "piece_eref": "capped", "piece_stop_cap": 1.0e-7, "pred": "quintic",
          "pred_after_fallback": "free", "inexact": "on", "skip_after_fallback": "on", "warm_start": "on",
          "est_mode": "bound"}


def old_rhem3():
    src = subprocess.run(["git", "-C", SI, "show", "%s:./integrators/scheme/rhem3.py" % BASE], capture_output=True,
                         check=True).stdout.decode("utf-8")
    m = types.ModuleType("rhem3_%s" % BASE)
    m.__file__ = os.path.join(SI, "integrators", "scheme", "rhem3.py")
    exec(compile(src, "rhem3_%s" % BASE, "exec"), m.__dict__)
    return m


def march_wired(R3mod, arm_opts, dt=0.25, nsteps=24):
    """the scheme as nnj.scheme + hfa.wire_scheme build it: RULES_G7, warm start on (nnj), then the wiring's warm start
    off / halves / substep_net off, then the arm's own options (here: the preset)"""
    import importlib
    M3 = importlib.import_module("integrators.scheme.march3")
    prob = TB.ToyProb()
    o = dict(R3mod.RULES_G7)
    o["warm_start"] = "on"
    o.update(warm_start="off", fallback_schedule="halves", substep_net="off")
    o.update(arm_opts)
    sch = R3mod.RHEM3(prob, **o)
    r = M3.march(sch, TB.u0_of(prob.n), 0.0, dt, nsteps * dt, start="ramp1d")
    return sch, r, prob


# ------------------------------------------------------------------------------------------------ (1)
def test_preset():
    from integrators.scheme import rhem3 as R3
    assert R3.PRESETS["g10"] == LOCKED, R3.PRESETS["g10"]
    assert [n for n, _w, _d in R3.G10_SWITCHES] == list(range(1, 8))
    assert R3.OPTIONS["preset"] is None and R3.OPTIONS["preset_override"] is None
    sw = R3.preset_switches("g10", {"est_mode": "sharp"})
    assert sw["est_mode"] == "sharp" and {k: v for k, v in sw.items() if k != "est_mode"} == {
        k: v for k, v in LOCKED.items() if k != "est_mode"}
    for bad in (lambda: R3.preset_switches("g9"), lambda: R3.preset_switches("g10", {"theta": 1e-3})):
        try:
            bad()
            raise AssertionError("not refused")
        except ValueError:
            pass
    try:
        R3.RHEM3(TB.ToyProb(), preset="g10")                    # rules '3d' (no g7 rule set)
        raise AssertionError("a preset on rules '3d' was not refused")
    except AssertionError as e:
        assert "needs rules" in str(e), e
    try:
        R3.RHEM3(TB.ToyProb(), **dict(R3.RULES_G7, preset_override={"est_mode": "sharp"}))
        raise AssertionError("preset_override without a preset was not refused")
    except AssertionError as e:
        assert "needs a preset" in str(e), e
    s = R3.RHEM3(TB.ToyProb(), **dict(R3.RULES_G7))
    assert s.preset_record is None and all(s.o[k] == dict(R3.OPTIONS, **R3.RULES_G7)[k] for k in R3.OPTIONS)
    RESULTS.append("(1) preset g10 = the 7 locked switches (%d keys); override works; unknown preset / bad key / non-g7 "
                   "rules / orphan override refused; no preset = no option touched" % len(LOCKED))


# ------------------------------------------------------------------------------------------------ (2) + (3)
def test_identity_and_preset_path():
    import hfa as H
    from integrators.scheme import rhem3 as R3
    R0 = old_rhem3()
    n = 0
    for opts, dt in ((dict(fallback_schedule="halves"), 0.25), (TB.control_opts(), 0.25), (TB.control_opts(), 0.6),
                     (dict(TB.control_opts(), est_mode="bound"), 0.25),
                     (dict(TB.control_opts(), picard_rate=0.3, max_slow=0), 0.25)):
        TB.same_run(TB.march(R0, opts, dt), TB.march(R3, opts, dt))
        n += 1
    # (3) the preset path vs the explicit switches on the OLD scheme (2e3e65c6 has no preset option)
    g10_explicit = dict(H.BN_OPTS["bn_est"])
    assert {k: g10_explicit[k] for k in LOCKED} == LOCKED, g10_explicit
    m = 0
    for dt in (0.25, 0.6):
        a = march_wired(R3, {"preset": "g10"}, dt)
        b = march_wired(R0, g10_explicit, dt)
        TB.same_run(b, a)
        assert {k: a[0].o[k] for k in LOCKED} == LOCKED
        assert a[0].preset_record == dict(name="g10", override={}, effective=LOCKED), a[0].preset_record
        assert a[0].cnt.d["n_est_bound"] > 0
        m += 1
    a = march_wired(R3, H.ARMS["g10_id"]["opts"], 0.25)          # g10 minus switch 7 and the bug fix = arm-4 options
    b = march_wired(R0, dict(H.OPTS_ALL), 0.25)
    TB.same_run(b, a)
    assert a[0].o["est_mode"] == "sharp" and a[0].o["piece_eref"] == "attempt" and a[0].o["piece_stop_cap"] is None
    assert a[0].cnt.d["n_est_bound"] == 0
    f = march_wired(R3, dict({"preset": "g10"}, picard_rate=0.3, max_slow=0), 0.25)
    g = march_wired(R0, dict(g10_explicit, picard_rate=0.3, max_slow=0), 0.25)
    TB.same_run(g, f)
    assert f[0].cnt.d["n_subfb"] > 0, "the forced-fallback preset cell did not fall back"
    RESULTS.append("(2) g7 bit-identical to %s: %d toy marches (halves; control dt 0.25 / 0.6; est bound; forced "
                   "fallbacks); (3) preset 'g10' through the nnj + wiring path = explicit g10 switches on %s (%d dt + a "
                   "forced-fallback cell, %d fallbacks); g10_id = arm-4 (nn2_halves_all) options bit-identical" % (
                       BASE, n, BASE, m, f[0].cnt.d["n_subfb"]))


# ------------------------------------------------------------------------------------------------ (4)
def test_hfa_arms():
    import hfa as H
    for k, sp in H.ARMS.items():
        old = dict(warm_start="off", fallback_schedule="halves", substep_net=sp["substep_net"])
        old.update(sp.get("opts") or {})
        if (sp.get("opts") or {}).get("preset") is None:
            assert H.expected_options(sp) == old, k
    for k in ("g10_net", "g10_plain"):
        sp = H.ARMS[k]
        assert sp["opts"] == {"preset": "g10"}, sp
        e = H.expected_options(sp)
        assert {x: e[x] for x in LOCKED} == LOCKED and e["fallback_schedule"] == "halves", e
        assert sp["continue_on_break"] is True
    assert H.ARMS["g10_net"]["net"] is True and H.ARMS["g10_net"]["substep_net"] == "on"
    assert H.ARMS["g10_plain"]["net"] is False and H.ARMS["g10_plain"]["substep_net"] == "off"
    e = H.expected_options(H.ARMS["g10_id"])
    want = dict(H.OPTS_ALL)
    assert {x: e[x] for x in want} == want and e["est_mode"] == "sharp" and e["piece_eref"] == "attempt" and \
        e["piece_stop_cap"] is None, e
    assert H.arm_id("g10_net", "97f7069209b179e4") == "g10_net__w97f70692" and H.arm_id("g10_plain", "") == "g10_plain"
    RESULTS.append("(4) hfa: expected_options = the old option check for all %d non-preset arms; g10_net / g10_plain = "
                   "{'preset': 'g10'} -> the 7 switches; g10_id = arm-4 options" % sum(
                       1 for s in H.ARMS.values() if not (s.get("opts") or {}).get("preset")))


# ------------------------------------------------------------------------------------------------ (5)
def test_import():
    import g10 as G
    tmp = tempfile.mkdtemp(prefix="g10imp_")
    try:
        J = lambda root, *p: os.path.join(root, "json", G.CAMP, *p)                      # noqa: E731
        prev, old, bn, out = (os.path.join(tmp, x) for x in ("prev", "old", "bn", "out"))
        for c in G.CASES:
            os.makedirs(J(prev, "reference"), exist_ok=True)
            json.dump({"complete": True, "case": c}, open(J(prev, "reference", "%s.json" % c), "w"))
            for root, Ns in ((old, (20, 25)), (bn, (20, 25, 300))):
                os.makedirs(J(root, "ark3", c), exist_ok=True)
                for N in Ns:
                    json.dump({"N": N, "completed": True, "case": c}, open(J(root, "ark3", c, "N%05d.json" % N), "w"))
            os.makedirs(J(bn, "ark3", c + "__T400"), exist_ok=True)                      # window 400: never imported
            json.dump({"N": 7}, open(J(bn, "ark3", c + "__T400", "N00007.json"), "w"))
        exp0 = dict(G.EXPECT_ARK3_OLD)
        G.EXPECT_ARK3_OLD.update({c: 2 for c in G.CASES})
        try:
            ns = types.SimpleNamespace(out=out, prev_out=prev, old_out=old, bn_out=bn)
            assert G.do_import(ns) == 0
            man = json.load(open(J(out, "import", "IMPORT.json")))
            assert man["counts"] == {c: 3 for c in G.CASES}, man["counts"]
            assert not glob.glob(J(out, "ark3", "*__T400"))
            for c in G.CASES:
                for N in (20, 25, 300):
                    assert open(J(out, "ark3", c, "N%05d.json" % N), "rb").read() == open(J(
                        bn if N == 300 else old, "ark3", c, "N%05d.json" % N), "rb").read()
            assert G.do_import(ns) == 0 and len(json.load(open(J(out, "import", "IMPORT.json")))["items"]) == 8
            json.dump({"N": 25, "completed": True, "case": "KHr_64", "x": 1}, open(J(bn, "ark3", "KHr_64", "N00025.json"),
                                                                                  "w"))
            try:
                G.do_import(ns)
                raise AssertionError("a night copy with other bytes was not refused")
            except G.Refused:
                pass
            json.dump({"N": 25, "completed": True, "case": "KHr_64"}, open(J(bn, "ark3", "KHr_64", "N00025.json"), "w"))
            json.dump({"N": 301, "completed": True, "window_h_rk3": 400}, open(J(bn, "ark3", "KHr_64", "N00301.json"),
                                                                              "w"))
            try:
                G.do_import(ns)
                raise AssertionError("a window-400 row in a window-2000 folder was not refused")
            except G.Refused:
                pass
        finally:
            G.EXPECT_ARK3_OLD.clear()
            G.EXPECT_ARK3_OLD.update(exp0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    RESULTS.append("(5) import: references + stored + night-only ARK3 runs copied byte-identical, window 400 never "
                   "taken, idempotent, a night copy with other bytes refused, a window-400 row refused by its own field")


# ------------------------------------------------------------------------------------------------ (6)
def test_judge():
    import g10 as G
    p = os.path.join(MAIN, "experiments", "S5_3d", "halves_fd_relstop", "run_hfr", "json", G.CAMP, "runs", G.PREV_AID,
                     "KHr_64_N0065.json")
    if not os.path.exists(p):
        RESULTS.append("(6) SKIPPED: no laptop copy of job 27818706's arm-4 row (%s)" % p)
        return
    old = G.C.load(p)
    new = copy.deepcopy(old)
    so = dict(new["scheme_options"])
    so.update(est_mode="sharp", piece_eref="attempt", piece_stop_cap=None, preset="g10",
              preset_override=dict(G.H.G10_ID_OVERRIDE))
    new["scheme_options"] = so
    new["counters"]["n_est_bound"] = 0
    for s in new["steps_detail"]:
        s["counters"]["n_est_bound"] = 0
    v, rec = G.judge(old, new)
    assert v == "PASS", rec["diffs"]
    assert rec["new_zero_counter_keys_dropped"] == ["n_est_bound"], rec
    assert set(rec["options_compared"]["absent_in_stored_row_taken_at_default"]) >= {"est_mode", "piece_eref",
                                                                                     "piece_stop_cap"}, rec
    bads = []
    x = copy.deepcopy(new)
    x["counters"]["n_est_bound"] = 1
    bads.append(("non-zero new counter", x))
    x = copy.deepcopy(new)
    x["counters"]["n_f"] += 1
    bads.append(("count", x))
    x = copy.deepcopy(new)
    x["err_T_rel_l2"] = float(np.nextafter(x["err_T_rel_l2"], 1.0))
    bads.append(("1-ulp error", x))
    x = copy.deepcopy(new)
    x["scheme_options"] = dict(x["scheme_options"], inexact="off")
    bads.append(("switch", x))
    x = copy.deepcopy(new)
    x["steps_detail"][3]["counters"]["n_pass"] += 1
    bads.append(("step counter", x))
    for nm, x in bads:
        assert G.judge(old, x)[0] == "FAIL", nm
    RESULTS.append("(6) identity rule on job 27818706's KH N 65 arm-4 row: a rerun with the new zero counter n_est_bound "
                   "PASSES (listed); %s each FAIL" % ", ".join(nm for nm, _ in bads))


# ------------------------------------------------------------------------------------------------ (7)
def test_report():
    import g10 as G
    import g10_report as GR
    src = os.path.join(MAIN, "experiments", "S5_3d", "beat_ark3_night", "run_bn")
    pr = os.path.join(MAIN, "experiments", "S5_3d", "fullT_group_meeting_plots_3d", "run_fullT3d", "prices",
                      "cost_breakeven_3d_like_1d")
    rp = os.path.join(src, "json", G.CAMP, "runs", "bn_win__w14ac168d", "TGVL_64_N0800.json")
    if not (os.path.exists(rp) and os.path.isdir(pr)):
        RESULTS.append("(7) SKIPPED: no laptop copy of the night job's rows / the price tables")
        return
    from integrators.scheme import rhem3 as R3
    tmp = tempfile.mkdtemp(prefix="g10rep_")
    try:
        J = lambda root, *p: os.path.join(root, "json", G.CAMP, *p)                      # noqa: E731
        out = os.path.join(tmp, "out")
        base = G.C.load(rp)
        arms = list(GR.ARM_LABEL)
        for i, aid in enumerate(arms):
            r = copy.deepcopy(base)
            r["arm_id"] = aid
            r["rule_preset"] = dict(name="g10", override={}, switches_effective=dict(R3.PRESETS["g10"]))
            r["scheme_options"] = dict(r["scheme_options"], preset="g10", preset_override=None, est_mode="bound",
                                    solve_tol=None)    # bn_win's 1e-10 is NOT g10 (the check catches it: below)
            if aid == "g10_plain":
                r["ledger"] = dict(r["ledger"])
            os.makedirs(J(out, "runs", aid), exist_ok=True)
            json.dump(r, open(J(out, "runs", aid, "TGVL_64_N0800.json"), "w"))
            for f in ("match", "match_scheme"):
                mp = J(src, f, "bn_win__w14ac168d", "TGVL_64_N0800.json")
                if os.path.exists(mp):
                    m = json.load(open(mp))
                    m["arm_id"] = aid
                    os.makedirs(J(out, f, aid), exist_ok=True)
                    json.dump(m, open(J(out, f, aid, "TGVL_64_N0800.json"), "w"))
        for mp in glob.glob(J(out, "match*", "*", "*.json")):
            for N in (json.load(open(mp)).get("N_star"), json.load(open(mp)).get("N_star_minus_1")):
                if N:
                    s_ = J(src, "ark3", "TGVL_64", "N%05d.json" % int(N))
                    os.makedirs(J(out, "ark3", "TGVL_64"), exist_ok=True)
                    shutil.copyfile(s_, J(out, "ark3", "TGVL_64", "N%05d.json" % int(N)))
        os.makedirs(J(out, "identity"), exist_ok=True)
        json.dump({"case": "TGVL_64", "N": 50, "verdict": "PASS", "diffs": [], "errors_bit_equal": True,
                   "code_commit": base.get("code_commit")},
                  open(J(out, "identity", "TGVL_64__g10_id__N0050.json"), "w"))
        exp_n = dict(GR.EXPECT_N)
        GR.EXPECT_N.clear()
        GR.EXPECT_N.update({"TGVL_64": (800,)})
        rc = GR.report(types.SimpleNamespace(out=out, price_root=pr))
        rows = list(__import__("csv").DictReader(open(os.path.join(out, "csv", "g10_rows.csv"), encoding="utf-8")))
        assert len(rows) == 4, len(rows)
        for x in rows:
            assert abs(float(x["feq_headline"]) - (float(x["feq_total"]) - float(x["feq_start"]))) < 1e-6, x
        pairs = list(__import__("csv").DictReader(open(os.path.join(out, "csv", "g10_pairs.csv"), encoding="utf-8")))
        assert len(pairs) == 3 and all(abs(float(q["cost_ratio"]) - 1.0) < 1e-12 for q in pairs), pairs
        mdt = open(os.path.join(out, "md", "G10_FULLRUN.md"), encoding="utf-8").read()
        assert "(c) piece-data net 97f70692" in mdt and "ratio" in mdt
        assert rc == 0, mdt[mdt.index("## Checks"):]
        GR.report(types.SimpleNamespace(out=out, price_root=pr, final=True))          # warm slots never searched
        mdt = open(os.path.join(out, "md", "G10_FULLRUN.md"), encoding="utf-8").read()
        assert "ARK3 rel_l2_warm not searched" in mdt, mdt[mdt.index("## Checks"):]
        GR.EXPECT_N.update({"TGVL_64": (800, 400)})                                  # a missing rung is flagged
        GR.report(types.SimpleNamespace(out=out, price_root=pr))
        mdt = open(os.path.join(out, "md", "G10_FULLRUN.md"), encoding="utf-8").read()
        assert mdt.count("N 400: MISSING row") == 4, mdt[mdt.index("## Checks"):]
        GR.EXPECT_N.update({"TGVL_64": (800,)})
        # a row without the preset record is caught
        r = json.load(open(J(out, "runs", "g10_plain", "TGVL_64_N0800.json")))
        r.pop("rule_preset")
        json.dump(r, open(J(out, "runs", "g10_plain", "TGVL_64_N0800.json"), "w"))
        GR.report(types.SimpleNamespace(out=out, price_root=pr))
        mdt = open(os.path.join(out, "md", "G10_FULLRUN.md"), encoding="utf-8").read()
        assert "g10_plain N 800: rule preset record" in mdt, mdt[-2000:]
        exact = rows[0].get("ark3_rel_l2_cold_exact")
        GR.EXPECT_N.clear()
        GR.EXPECT_N.update(exp_n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    RESULTS.append("(7) report on the night's TGV N 800 bn_win row relabelled as the 4 arms: headline = total - start on 4 rows, "
                   "3 net/plain ratios = 1, ARK3 cold pair exact %s; --final flags unsearched warm slots, a missing rung is "
                   "flagged per arm, a row without the preset record is flagged" % exact)


# ------------------------------------------------------------------------------------------------ (8)
class _StubJax:
    """a meta-path finder serving a stub 'jax' package that records whether nnj was already imported"""

    def __init__(self):
        self.first = None

    def find_spec(self, name, path=None, target=None):
        import importlib.machinery as IM
        if name == "jax" or name.startswith("jax."):
            return IM.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = []
        if self.first is None:
            self.first = "nnj" in sys.modules
        m.devices = lambda: [types.SimpleNamespace(platform="cpu", device_kind="stub")]
        return m

    def exec_module(self, m):
        pass


def _order_of(main_fn, campaign):
    """run main_fn(['--out', tmp]) with a stub jax and no nnj loaded: (nnj already imported when jax was first imported?,
    the probe record's text or '')"""
    saved = {k: v for k, v in sys.modules.items() if k == "nnj" or k == "jax" or k.startswith("jax.")}
    for k in saved:
        del sys.modules[k]
    st = _StubJax()
    sys.meta_path.insert(0, st)
    tmp = tempfile.mkdtemp(prefix="g10ord_")
    txt = ""
    try:
        try:
            main_fn(["--out", tmp])
        except Exception:                                        # noqa: BLE001  (the laptop cannot run the probe)
            pass
        pp = os.path.join(tmp, "json", campaign, "pair_probe.json")
        if os.path.exists(pp):
            txt = open(pp, encoding="utf-8").read()
    finally:
        sys.meta_path.remove(st)
        for k in [k for k in sys.modules if k == "nnj" or k == "jax" or k.startswith("jax.")]:
            del sys.modules[k]
        sys.modules.update(saved)
        shutil.rmtree(tmp, ignore_errors=True)
    return st.first, txt


def test_import_order():
    import ast
    tree = ast.parse(open(os.path.join(HERE, "g10.py"), encoding="utf-8").read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "identity")
    first = fn.body[0]
    assert isinstance(first, ast.Import) and first.names[0].name == "nnj", "g10.identity must import nnj FIRST"
    import bn_probe as BP
    first_new, txt_new = _order_of(BP.main, BP.H.CAMPAIGN)
    assert first_new is True, "bn_probe.main imported jax before nnj (or never imported jax: %r)" % first_new
    assert "AssertionError" not in txt_new, "the probe record still carries the assert"
    # negative control: the night job's bn_probe (2e3e65c6) must FAIL this check (else it proves nothing)
    src = subprocess.run(["git", "-C", SI, "show", "%s:./experiments/S5_3d/beat_ark3_night/code/bn_probe.py" % BASE],
                         capture_output=True, check=True).stdout.decode("utf-8")
    m = types.ModuleType("bn_probe_%s" % BASE)
    m.__file__ = BP.__file__
    exec(compile(src, "bn_probe_%s" % BASE, "exec"), m.__dict__)
    first_old, txt_old = _order_of(m.main, BP.H.CAMPAIGN)
    assert first_old is False and "AssertionError" in txt_old, (first_old, txt_old[:300])
    RESULTS.append("(8) import order: g10.identity imports nnj first (AST); bn_probe.main with a stub jax imports nnj "
                   "before jax; the %s bn_probe FAILS the same check (AssertionError recorded, as in job 27859760)" % BASE)


# ------------------------------------------------------------------------------------------------ (9)
def test_stamp():
    import g10_stamp as S
    assert S.main(["--check"]) == 0, "g10.slurm gates differ (restamp: python -B code/g10_stamp.py)"
    import bn_stamp as BS
    import hfr_stamp as RS
    import hfa_stamp as AS
    for m in (BS, RS, AS):
        assert m.main(["--check"]) == 0, m.__name__
    bash = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
    for f in (os.path.join(STUDY, "g10.slurm"), os.path.join(HERE, "g10_stages.sh")):
        subprocess.run([bash, "-n", f], check=True)
    RESULTS.append("(9) g10.slurm %d gates match; bn / hfr / hfa slurm gates match; bash -n ok" % len(S.lines()))


def main():
    for t in (test_preset, test_identity_and_preset_path, test_hfa_arms, test_import, test_judge, test_report,
              test_import_order, test_stamp):
        t()
        print("PASS", RESULTS[-1], flush=True)
    print("== %d / 8 tests pass" % len(RESULTS))


if __name__ == "__main__":
    main()
