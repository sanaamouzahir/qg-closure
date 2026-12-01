"""test_j4_sc5.py -- laptop tests of S-c5 (TO_LANE_044 section 3) on the REAL j4_sc / j4_sx / hn_inloop / j4_cf /
j4_cf2 / v2_unroll modules and CF2's REAL C-5 / C-3 files (jax on CPU only in the LAST tests, after every solver-side
module is imported, as in the solver).  The numbers are the spec's; the run order is 4, 5, 6, 7, 8, 9, then 3, 2, 1:
 (1) the child's map == j4_cf.apply_direct (S-norm scaling; each of the three C-5 weight sets and C-3) on synthetic
     records with the REAL files, to 1e-12; the column order; the algebraic form (sd and nd cancel)
 (2) cfl(u, h, dx, gamma) == v2_unroll.raw_consts_j(...)[2] on valid states; tercile == j4_cf._tercile(EDGES, 2)
 (3) the correction object: ALT, no fire right after a fire, gate 0.4, no_dprev, counters, fire log, charge; lazy jax
 (4) the plan: 56 runs, K1 then K2, LIN_ALT_g0.4, exit on, this file's child, under sc5/; the smoke list; KHr_64 N 271
 (5) S-cheap's and S-gate's plans unchanged after this job's plan (globals restored, also after an exception)
 (6) the sha256 guards and the edge guard of fit_info.json (exit 2); the file format refusals; the output-folder guard
 (7) gating check 2 (TO_LANE_045) on synthetic fire logs and prep csvs: c42 in the widened stored range and tercile ==
     the tercile of that c42 pass; out of range stops; tercile / c42 inconsistent stops; mixed rung accepted; zero fires
 (8) 'tables' end to end on a synthetic night (C2 from a synthetic S-cheap table, G1 / G2 present and absent)
 (9) the real prep csvs: TGVk0p2_64 N 156 all tercile 1, KHr_64 N 271 all tercile 0, each smoke rung's c42 range
     widened by 0.03 (skipped when absent)
Real files: $SC5_CF2 (CF2's folder: W/C-5.npz, W/C-3.npz, fit_info.json) or the laptop copy HERMES_Sc5_facts_20261201.
    python -B test_j4_sc5.py"""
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
import j4_sc5 as S5  # noqa: E402  (j4_sc -> j4_sx -> hn_inloop: no jax)
import j4_cf as CF  # noqa: E402
import j4_cf2 as CF2  # noqa: E402
import numpy as np  # noqa: E402

SC, SX, HI, JC = S5.SC, S5.SX, S5.HI, S5.SX.JC
assert "jax" not in sys.modules, "the S-c5 modules imported jax"
FACTS = [p for p in ("/mnt/c/Users/mouza/Downloads/HERMES_Sc5_facts_20261201", r"C:\Users\mouza\Downloads\HERMES_Sc5_facts_20261201")
         if os.path.isdir(p)]
GRID = (12, 10, 9)


def ns(night, **kw):
    d = dict(night=night, j2="j2r2", sq="sq", sc="sc", sg="sg", cf=None, cf2=None, cpus=16)
    d.update(kw)
    return types.SimpleNamespace(**d)


def real_cf2(root):
    """CF2's real files copied into root/cf2 in ORCD's layout (W/<name>.npz, fit_info.json)"""
    for p in [os.environ.get("SC5_CF2")] + [os.path.join(f, "cf2_W") for f in FACTS]:
        if not p:
            continue
        for wd in (os.path.join(p, "W"), p):
            if all(os.path.exists(os.path.join(wd, "%s.npz" % nm)) for nm in S5.STENCILS5) and os.path.exists(
                    os.path.join(p, "fit_info.json")):
                dst = os.path.join(root, "cf2")
                os.makedirs(os.path.join(dst, "W"))
                for nm in S5.STENCILS5:
                    shutil.copy(os.path.join(wd, "%s.npz" % nm), os.path.join(dst, "W", "%s.npz" % nm))
                shutil.copy(os.path.join(p, "fit_info.json"), os.path.join(dst, "fit_info.json"))
                return dst, p
    raise AssertionError("CF2's real C-5 / C-3 files were not found (set SC5_CF2 to CF2's folder)")


def _nort(cmd):
    return [x for i, x in enumerate(cmd) if cmd[i - 1] != "--out-root"]


def expect_exit(fn, code, what):
    try:
        fn()
    except SystemExit as ex:
        assert ex.code == code or (code is None and ex.code not in (0, None)), (what, ex.code)
        return
    raise AssertionError("%s was accepted" % what)


# ------------------------------------------------------------------------------------------------ (4)
def test_plan(root):
    a = ns(os.path.join(root, "night"))
    H = os.path.join(a.night, "sc5")
    P = S5.plan5(a, H)
    assert len(P) == 56 and len({p[0] for p in P}) == 56
    assert [p[1] for p in P] == ["K1"] * 28 + ["K2"] * 28
    assert [(p[2], p[3]) for p in P[:28]] == SC.RUNGS28 == [(p[2], p[3]) for p in P[28:]]
    want = dict(K1=("C-5", "LIN_ALT_g0.4", "on", "K1_C5_ALT_g0p4_exiton"), K2=("C-3", "LIN_ALT_g0.4", "on", "K2_C3_ALT_g0p4_exiton"))
    for tid, aid, c, N, cmd, env, base in P:
        g = lambda k: cmd[cmd.index(k) + 1]              # noqa: E731
        assert cmd[2] == os.path.join(CODE, "j4_sc5.py") and cmd[3] == "run"
        assert (g("--stencil"), g("--arm"), g("--exit")) == want[aid][:3] and (g("--case"), int(g("--N"))) == (c, N)
        assert g("--cf2") == os.path.join(a.night, "af", "cf2") and g("--lin") == os.path.join(a.night, "lin", "lin_W.npz")
        assert tid == "%s_%s_N%04d" % (want[aid][3], c, N)
        assert os.path.abspath(g("--out-root")).startswith(os.path.abspath(os.path.join(H, "runs", want[aid][3])))
        assert "--max-steps" not in cmd and "--check-fires" not in cmd and "--cf" not in cmd
    assert S5.ARM_K["K1"][:5] == ("K1", "C-5", "ALT", "0.4", "on") and S5.ARM_K["K2"][:5] == ("K2", "C-3", "ALT", "0.4", "on")
    with S5.sc5():
        assert SC.label_of("K1") == "K1 C-5 ALT gate 0.4" and SC.label_of("K2") == "K2 C-3 ALT gate 0.4"
        assert SC.label_of("C2") == "C2 A-L1 ALT gate 0.4" and SC.label_of("G1") == "G1 A-L1 ALT gate 0.3"
    # hn_inloop reads the gate from the arm name
    _, mode, gs = "LIN_ALT_g0.4".split("_")
    assert mode == "ALT" and float(gs[1:]) == 0.4
    # the smoke list: S-cheap's two identity pairs (the very entries), then K1, K2 on TGVk0p2_64 N 156 and K1 on KHr_64 N 271
    keys = [[k for k, _, _ in w] for w in S5.SMOKE_RUNS5]
    assert keys == [["hn_ONE_g0.5", "new_ONE_g0.5", "hn_ONE_g0.4", "new_ONE_g0.4"], ["K1", "K2", "K1_KHr"]]
    assert all(x is y for x, y in zip(S5.SMOKE_RUNS5[0], SC.SMOKE_RUNS[0][:4]))
    assert all(ka in keys[0] and kb in keys[0] for _, ka, kb in SC.IDENTITIES)
    assert [r for _, _, r in S5.SMOKE_RUNS5[1]] == [("TGVk0p2_64", 156), ("TGVk0p2_64", 156), ("KHr_64", 271)]
    assert ("KHr_64", 271) in SC.RUNGS28 and ("KHr_64", 215) not in [r for _, _, r in S5.SMOKE_RUNS5[1]]
    with S5.sc5():
        for key, kw, (c, N) in S5.SMOKE_RUNS5[1]:
            cmd, env, base = SC.cmd_of(a, H, c, N, max_steps=3, **kw)
            assert cmd[2].endswith("j4_sc5.py") and cmd[cmd.index("--max-steps") + 1] == "3" and "--check-fires" in cmd
            assert cmd[cmd.index("--stencil") + 1] == want[kw["aid"]][0] and cmd[cmd.index("--arm") + 1] == "LIN_ALT_g0.4"
            assert os.path.abspath(base) == os.path.abspath(os.path.join(H, "smoke", want[kw["aid"]][3]))
        for key, kw, (c, N) in S5.SMOKE_RUNS5[0]:
            cmd, env, base = SC.cmd_of(a, H, c, N, max_steps=3, **kw)
            assert "--cf2" not in cmd and "--check-fires" not in cmd
            if kw.get("plain"):
                assert cmd[2].endswith("hn_inloop.py") and "--stencil" not in cmd
            else:
                assert cmd[2].endswith("j4_sc.py") and cmd[cmd.index("--stencil") + 1] == "LADDER"
    for key, kw, (c, N) in S5.SMOKE_RUNS5[0]:            # the same commands as S-cheap's own cmd_of gives
        with S5.sc5():
            c5 = SC.cmd_of(a, H, c, N, max_steps=3, **kw)[0]
        assert _nort(c5) == _nort(SC.cmd_of(a, H, c, N, max_steps=3, **kw)[0])
    print("ok (4) plan: 56 runs, K1 (28 rungs) then K2, hn_inloop arm LIN_ALT_g0.4, exit rule on, stencils C-5 / C-3, child "
          "j4_sc5.py with --stencil and --cf2, outputs under sc5/runs/K1_C5_ALT_g0p4_exiton and K2_C3_ALT_g0p4_exiton; "
          "smoke = S-cheap's two identity pairs (the same entries, the same commands) + K1, K2 on TGVk0p2_64 N 156 + K1 "
          "on KHr_64 N 271, all three with --check-fires")


# ------------------------------------------------------------------------------------------------ (5)
def others_state(a):
    P = SC.plan(a, os.path.join(a.night, "sc"))
    out = [[p[0] for p in P], [(p[1], p[2], p[3], _nort(p[4]), p[6]) for p in P], [[k for k, _, _ in w] for w in SC.SMOKE_RUNS],
           [x[:5] for x in SC.ARMS], list(SC.ARM), SC.STENCILS]
    try:
        SC.set_job("sgate")
        G = SC.plan_sg(a, os.path.join(a.night, "sg"))
        out += [[p[0] for p in G], [(p[1], p[2], p[3], _nort(p[4]), p[6]) for p in G], list(SC.ARM),
                [[k for k, _, _ in w] for w in SC.SMOKE_RUNS_SG]]
    finally:
        SC.set_job("scheap")
    return out


def test_others_unchanged(root):
    a = ns(os.path.join(root, "night"))
    fns = (SC.cmd_of, SC.fire_price, SC.sg_root, SC.ARMS, SC.ARM, SC.SMOKE_RUNS)
    s0 = others_state(a)
    assert len(s0[0]) == 121 and len(s0[6]) == 56 and s0[4] == ["C1", "C5", "C2", "C3", "C4"] and s0[5] == ("A-L1", "LIN5")
    assert s0[8] == s0[4] + ["G1", "G2"]
    assert len(S5.plan5(a, os.path.join(a.night, "sc5"))) == 56
    try:
        with S5.sc5():
            assert list(SC.ARM)[-2:] == ["K1", "K2"] and SC.STENCILS == S5.STENCILS5 and SC.cmd_of is S5.cmd_of5
            raise ValueError("x")
    except ValueError:
        pass
    assert others_state(a) == s0
    assert (SC.cmd_of, SC.fire_price, SC.sg_root, SC.ARMS, SC.ARM, SC.SMOKE_RUNS) == fns and all(
        x is y for x, y in zip((SC.cmd_of, SC.fire_price, SC.sg_root, SC.ARMS, SC.ARM, SC.SMOKE_RUNS), fns))
    assert S5._SC_CMD_OF is SC.cmd_of and "K1" not in SC.ARM and "K1" not in SC.ARM_SG
    print("ok (5) S-cheap and S-gate unchanged after importing j4_sc5 and running its plan: the 121 and the 56 run ids, "
          "their order and commands, the smoke lists, ARMS / ARM / STENCILS, cmd_of / fire_price / sg_root are the same "
          "objects as before (restored also after an exception inside the swap)")


# ------------------------------------------------------------------------------------------------ (6)
def write_w(cf, name, W, sig, offs=None, a_in="S", s_out="S"):
    os.makedirs(os.path.join(cf, "W"), exist_ok=True)
    offs = S5.OFF7 if offs is None else offs
    p = os.path.join(cf, "W", "%s.npz" % name)
    np.savez(p, W=W, sigma=sig, offs=np.array([[-1 if ax is None else ax, o] for ax, o in offs], np.int64), a_in=a_in, s_out=s_out)
    return p


def test_guards(root, cf2):
    st5, st3 = S5.load_stencil5("C-5", cf2), S5.load_stencil5("C-3", cf2)
    assert st5["sha256"] == S5.SHA["C-5"] and st3["sha256"] == S5.SHA["C-3"]
    assert S5.SHA["C-5"].startswith("70fe1fe3") and S5.SHA["C-3"].startswith("b3d4e58a")
    assert st5["W"].shape == (3, 5, 70) and st3["W"].shape == (1, 5, 70) and st5["nb"] == 3 and st3["nb"] == 1
    assert st5["offs"] == S5.OFF7 == CF.offs_of((1,)) and st5["edges"] == list(S5.EDGES) and st3["edges"] is None
    assert np.array_equal(st5["Weff"], st5["W"] * st5["sigma"][:, :, None])
    T5 = [dict(name="C-5", alias_of=None, direct=None), dict(name="C-3", alias_of=None, direct=None)]
    lf = CF.load_fits(cf2, T5)                           # j4_cf.load_fits' convention: W sigma per bin
    assert all(np.array_equal(lf["C-5"][b], st5["Weff"][b]) for b in range(3)) and np.array_equal(lf["C-3"][0], st3["Weff"][0])
    assert S5.edges_guard(cf2) == os.path.join(cf2, "fit_info.json")
    fi = json.load(open(os.path.join(cf2, "fit_info.json")))
    assert S5.parse_edges(fi["C-5"]["bins_def"]) == S5.EDGES and fi["C-5"]["a_in"] == fi["C-5"]["s_out"] == "S"
    assert S5.parse_edges(None) is None and S5.parse_edges("no list") is None
    rng = np.random.default_rng(5)
    W, sg = rng.normal(size=(3, 5, 70)), rng.uniform(0.5, 2.0, (3, 5))
    bad = os.path.join(root, "cf2_wrong")                # a file in the right format that is not the order's file
    write_w(bad, "C-5", W, sg)
    write_w(bad, "C-3", W[:1], sg[:1])
    shutil.copy(os.path.join(cf2, "fit_info.json"), os.path.join(bad, "fit_info.json"))
    for nm in S5.STENCILS5:
        expect_exit(lambda nm=nm: S5.load_stencil5(nm, bad), 2, "a %s file with another sha256" % nm)
    expect_exit(lambda: S5.load_stencil5("C-5", os.path.join(root, "cf2_absent")), 2, "a missing C-5 file")
    assert S5.load_stencil5("C-5", bad, guard=False)["W"].shape == (3, 5, 70)        # the format itself is fine
    for what, kw, Wb, sb in (("a_in max", dict(a_in="max"), W, sg), ("s_out max", dict(s_out="max"), W, sg),
                             ("one weight set for C-5", {}, W[:1], sg[:1]), ("190 features", {}, rng.normal(size=(3, 5, 190)), sg),
                             ("other offsets", dict(offs=CF.offs_of((4,))), W, sg),
                             ("a non-finite weight", {}, np.where(np.arange(70) == 3, np.nan, W), sg)):
        d = os.path.join(root, "cf2_fmt_%s" % what.replace(" ", "_"))
        write_w(d, "C-5", Wb, sb, **kw)
        expect_exit(lambda d=d: S5.load_stencil5("C-5", d, guard=False), None, what)
    e2 = os.path.join(root, "cf2_edges")                 # the right files, other edges in fit_info.json
    shutil.copytree(cf2, e2)
    fi2 = dict(fi, **{"C-5": dict(fi["C-5"], bins_def="log10 CFL_a terciles of the fit records, edges [0.0133, 0.096]")})
    json.dump(fi2, open(os.path.join(e2, "fit_info.json"), "w"))
    expect_exit(lambda: S5.load_stencil5("C-5", e2), 2, "other tercile edges in fit_info.json")
    assert S5.load_stencil5("C-3", e2)["nb"] == 1        # C-3 has no terciles: the edges are not its guard
    os.remove(os.path.join(e2, "fit_info.json"))
    expect_exit(lambda: S5.edges_guard(e2), 2, "a missing fit_info.json")
    # the driver's record of the files: the guards, the file changed between two segments
    a = ns(os.path.join(root, "night_g"), cf2=cf2, cf=os.path.join(root, "cf_a"))
    H = os.path.join(a.night, "sc5")
    os.makedirs(os.path.join(H, "done"))
    os.makedirs(os.path.join(a.cf, "W"))
    np.savez(os.path.join(a.cf, "W", "A-L1.npz"), W=rng.normal(size=(1, 5, 70)), sigma=np.ones((1, 5)),
         offs=np.array([[-1 if ax is None else ax, o] for ax, o in S5.OFF7], np.int64), a_in="max", s_out="max")
    expect_exit(lambda: S5.stencils5(a, H), 2, "an A-L1 that is not J4a's")
    p0 = SC.AL1_SHA_PREFIX
    try:
        SC.AL1_SHA_PREFIX = SC.sha256(os.path.join(a.cf, "W", "A-L1.npz"))[:8]
        rec = S5.stencils5(a, H)
        assert sorted(rec) == ["A-L1", "C-3", "C-5", "fit_info", "ladder_lin_W"] and rec["C-5"]["sha256"] == S5.SHA["C-5"]
        assert rec["C-5"]["charge_per_fire"]["cfl_axpy"] == 7 and rec["C-3"]["charge_per_fire"]["cfl_axpy"] == 0
        assert S5.stencils5(a, H) == rec
        a2 = ns(a.night, cf2=bad, cf=a.cf)
        expect_exit(lambda: S5.stencils5(a2, H), 2, "a changed C-5 file in a later segment")
    finally:
        SC.AL1_SHA_PREFIX = p0
    for sub in ("sc", "sg", "j2r2", "lin", "af", "j4a", os.path.join("af", "cf2")):
        expect_exit(lambda sub=sub: S5.out_guard(ns(a.night), os.path.join(a.night, sub)), 2, "the output folder %s" % sub)
    S5.out_guard(ns(a.night), os.path.join(a.night, "sc5"))
    S5.out_guard(ns(a.night), os.path.join(a.night, "sc5_smoke"))
    expect_exit(lambda: S5.main(["tables", "--night", a.night, "--sub", "sg"]), 2, "--sub sg")
    print("ok (6) guards: the real C-5 / C-3 files load (sha256 70fe1fe3... / b3d4e58a..., W (3, 5, 70) / (1, 5, 70), offsets "
          "0, +-1, Weff = W sigma = j4_cf.load_fits); a file with another sha256 or a missing file -> exit 2; other edges "
          "in fit_info.json or no fit_info.json -> exit 2; another scaling, a wrong number of weight sets, a wrong width, "
          "other offsets, a non-finite weight refused; an A-L1 that is not J4a's -> exit 2; a file changed between two "
          "segments -> exit 2; an output folder equal to a read folder (sc, sg, j2r2, lin, af, j4a, af/cf2) -> exit 2")


# ------------------------------------------------------------------------------------------------ (7)
W_REC = [0.0009534786777, 0.001907787979, 0.007789702886, 0.04487608527, 0.0007658064942]


def write_prep(d, case, rows):
    os.makedirs(d, exist_ok=True)
    JC.write_csv(os.path.join(d, "%s.csv" % case), [dict(rid="%s|%d|%d" % (case, N, i), case=case, N=N, split=sp, c42=c42,
                 **{"w%d" % k: W_REC[k] for k in range(5)}) for i, (N, sp, c42) in enumerate(rows)])


def fire(i, t, dev=1e-15, w=None, c42=0.05):
    r = dict(fire=i, it=2 * i, qg=0.6, nd=1e-7, c42=c42, tercile=t, nd_check=1e-7, nd_rel_dev=dev)
    r.update({"w%d" % k: (w or W_REC)[k] for k in range(5)})
    return r


def test_check2(root):
    p1, p2 = os.path.join(root, "src_first", "prep"), os.path.join(root, "src_later", "prep")
    write_prep(p1, "TGVk0p2_64", [(156, "fit", 0.054), (156, "held", 0.0697), (165, "fit", 0.03)])
    write_prep(p2, "TGVk0p2_64", [(156, "fit", 0.06), (147, "fit", 0.0963)])
    write_prep(p1, "KHr_64", [(271, "fit", -0.0537), (271, "held", -0.0302), (215, "fit", 0.05)])
    S5._PREP.clear()
    r = S5.rung_records([p1, p2], "TGVk0p2_64", 156)
    assert (r["n_records"], r["n_per_tercile"], r["tercile"]) == (3, [0, 3, 0], 1) and len(r["files"]) == 2
    assert np.allclose(r["w"], W_REC, rtol=1e-12) and r["w_max_rel_spread"] == 0.0 and (r["c42_min"], r["c42_max"]) == (0.054, 0.0697)
    k = S5.rung_records([p1, p2], "KHr_64", 271)
    assert (k["n_records"], k["n_per_tercile"], k["tercile"]) == (2, [2, 0, 0], 0)
    assert S5.rung_records([p1, p2], "TGVk0p2_64", 147)["tercile"] == 2                   # 0.0963 > the upper edge
    assert S5.rung_records([p1, p2], "KHr_64", 999)["tercile"] is None                    # no record: no tercile
    for sealed in ("TGVk0p317_64", "HIT_64"):
        expect_exit(lambda sealed=sealed: S5.rung_records([p1, p2], sealed, 156), None, "a sealed case")
    ok, recs = S5.smoke_plan_check([p1, p2])
    assert ok and sorted(recs) == ["K1", "K1_KHr", "K2"] and recs["K1"]["tercile"] == 1 and recs["K1_KHr"]["tercile"] == 0
    assert S5.C42_WIDEN == 0.03 and np.allclose(recs["K1"]["c42_range_widened"], [0.024, 0.0997], atol=1e-12)
    assert np.allclose(recs["K1_KHr"]["c42_range_widened"], [-0.0837, -0.0002], atol=1e-12)
    # a mixed rung is ACCEPTED (TO_LANE_045): n per tercile reported, no one tercile, the range spans the edge
    pm = os.path.join(root, "src_mixed", "prep")
    write_prep(pm, "TGVk0p2_64", [(156, "fit", 0.054)])
    write_prep(pm, "KHr_64", [(271, "fit", -0.05), (271, "fit", 0.02)])
    S5._PREP.clear()
    okm, recm = S5.smoke_plan_check([pm])
    assert okm and recm["K1_KHr"]["tercile"] is None and recm["K1_KHr"]["n_per_tercile"] == [1, 1, 0]
    assert np.allclose(recm["K1_KHr"]["c42_range_widened"], [-0.08, 0.05], atol=1e-12)
    S5._PREP.clear()
    assert not S5.smoke_plan_check([os.path.join(root, "nowhere")])[0]                    # no record at all: refused
    S5._PREP.clear()
    # one run: (a) tercile == the tercile of the fire's own c42, (b) c42 inside the stored range widened by 0.03
    x = S5.check2_run(True, [fire(1, 1), fire(2, 1, c42=0.03)], recs["K1"])
    assert x["ok"] and x["verdict"] == "pass" and x["fires_per_tercile"] == [0, 2, 0] and x["records_tercile"] == 1
    assert x["fires_c42_range"] == [0.03, 0.05] and x["records_c42_range"] == [0.054, 0.0697] and x["c42_widen"] == 0.03
    assert S5.check2_run(True, [fire(1, 1, c42=0.0241), fire(2, 2, c42=0.0996)], recs["K1"])["ok"]   # both ends, two terciles
    x = S5.check2_run(True, [fire(1, 1), fire(2, 2, c42=0.11)], recs["K1"])               # tercile right, c42 out of range
    assert not x["ok"] and x["verdict"] == "FAIL" and len(x["problems"]) == 1 and "outside the stored range" in x["problems"][0]
    assert not S5.check2_run(True, [fire(1, 1, c42=0.0239)], recs["K1"])["ok"]            # just below the widened range
    x = S5.check2_run(True, [fire(1, 2, c42=0.05)], recs["K1"])                           # c42 in range, another tercile used
    assert not x["ok"] and len(x["problems"]) == 1 and "the tercile of its c42" in x["problems"][0]
    x = S5.check2_run(True, [fire(1, 0, c42=0.2)], recs["K1"])                            # both rules broken
    assert not x["ok"] and len(x["problems"]) == 2
    x = S5.check2_run(True, [dict(fire(1, 1), c42="")], recs["K1"])                       # no c42 written
    assert not x["ok"] and "no c42 written" in x["problems"][0]
    x = S5.check2_run(True, [fire(1, 0, c42=-0.04), fire(2, 1, c42=0.02)], recm["K1_KHr"])   # a mixed rung: both weight sets pass
    assert x["ok"] and x["verdict"] == "pass" and x["fires_per_tercile"] == [1, 1, 0] and x["records_per_tercile"] == [1, 1, 0]
    x = S5.check2_run(True, [], recs["K1"])
    assert x["ok"] and x["verdict"] == "check 2 not exercised on this rung (0 fires)" and x["fires"] == 0
    x = S5.check2_run(True, None, recs["K1"])
    assert not x["ok"] and x["verdict"] == "no sc5_fires.csv"
    x = S5.check2_run(True, [fire(1, 1, dev=3e-12)], recs["K1"])
    assert not x["ok"] and "|nd - nd_check| / nd" in x["problems"][0]
    x = S5.check2_run(True, [dict(fire(1, 1), nd_rel_dev="")], recs["K1"])                 # --check-fires was not on
    assert not x["ok"]
    x = S5.check2_run(True, [fire(1, 1, w=[v * (1 + 2e-9) for v in W_REC])], recs["K1"])
    assert not x["ok"] and "w used differs" in x["problems"][0]
    assert S5.check2_run(True, [fire(1, 1, w=[v * (1 + 2e-10) for v in W_REC])], recs["K1"])["ok"]   # csv precision
    x = S5.check2_run(False, [fire(1, 0)], recs["K2"])    # C-3: no tercile choice, nd and w still gate
    assert x["ok"] and x["verdict"].startswith("no tercile choice")
    assert not S5.check2_run(False, [fire(1, 0, dev=1e-9)], recs["K2"])["ok"]
    assert not S5.check2_run(True, [fire(1, 1, c42=0.06)], recm["K1_KHr"])["ok"]           # outside the mixed rung's range

    def sm_of(logs, cnt=None):
        runs = [dict(run="hn_ONE_g0.5", case="TGVk0p2_64", N=156, sc=None, dir="x", lin_cnt=dict(fires=3))]
        for key, st, (c, N) in (("K1", "C-5", S5.SMOKE_K0), ("K2", "C-3", S5.SMOKE_K0), ("K1_KHr", "C-5", S5.SMOKE_K1)):
            d = os.path.join(root, "c2_%d" % sm_of.n, key)
            if logs[key] is not None:
                S5.write_fires(os.path.join(d, "sc5_fires.csv"), logs[key])
            n = len(logs[key] or [])
            runs.append(dict(run=key, case=c, N=N, dir=d, sc=dict(stencil=st, mode="ALT", gate=0.4, exit="on"),
                             lin_cnt=dict(fires=(cnt or {}).get(key, n))))
        sm_of.n += 1
        return dict(ok=True, runs=runs)
    sm_of.n = 0
    c = S5.check2(sm_of(dict(K1=[fire(1, 1), fire(2, 1)], K2=[fire(1, 0)], K1_KHr=[])), recs)
    assert c["ok"] and c["k1_smoke_runs_that_fired"] == 1 and [x["run"] for x in c["runs"]] == ["K1", "K2", "K1_KHr"]
    assert [x["verdict"] for x in c["runs"]][0::2] == ["pass", "check 2 not exercised on this rung (0 fires)"]
    assert c["c42_widen"] == 0.03 and "widened by 0.03" in c["rule"]
    assert all(x["rule"] == "exit rule ON" and x["mode"] == "ALT" and x["gate"] == 0.4 for x in c["runs"])
    back = S5.read_fires(os.path.join(root, "c2_0", "K1", "sc5_fires.csv"))
    assert list(back[0]) == list(S5.FIRE_COLS) and float(back[0]["nd_rel_dev"]) == 1e-15 and back[1]["tercile"] == "1"
    c = S5.check2(sm_of(dict(K1=[], K2=[fire(1, 0)], K1_KHr=[])), recs)
    assert not c["ok"] and c["k1_smoke_runs_that_fired"] == 0 and c["note"].startswith("no K1 smoke run fired")
    c = S5.check2(sm_of(dict(K1=[], K2=[], K1_KHr=[fire(1, 0, c42=-0.04)])), recs)
    assert c["ok"] and c["runs"][2]["verdict"] == "pass"
    c = S5.check2(sm_of(dict(K1=[fire(1, 1)], K2=[], K1_KHr=[fire(1, 1)])), recs)        # c42 0.05 on KHr_64 N 271: out of range
    assert not c["ok"] and c["runs"][2]["verdict"] == "FAIL" and c["runs"][0]["ok"]
    c = S5.check2(sm_of(dict(K1=[fire(1, 1)], K2=[], K1_KHr=None)), recs)
    assert not c["ok"] and c["runs"][2]["verdict"] == "no sc5_fires.csv"
    c = S5.check2(sm_of(dict(K1=[fire(1, 1)], K2=[], K1_KHr=[]), cnt=dict(K1=2)), recs)
    assert not c["ok"] and "hn_inloop's counter says 2" in c["runs"][0]["problems"][0]
    print("ok (7) gating check 2 (TO_LANE_045): the stored records of a rung from the prep csvs of two sources (n per "
          "tercile, c42 range, w0..w4), a sealed case never read, a smoke rung with no stored record refused, a rung with "
          "records in two terciles ACCEPTED; per K1 smoke fire: tercile used == j4_cf._tercile of its own c42 AND c42 "
          "inside the stored range widened by 0.03 -> pass (also at both ends of the widened range and across an edge); "
          "c42 out of range -> stop; tercile inconsistent with c42 -> stop; no c42 written -> stop; |nd - nd_check| / nd "
          "<= 1e-12 and w used == the record's w to 1e-9 as before; 0 fires = 'not exercised', not a stop; no K1 smoke "
          "run fired = stop; a missing fire log or one that disagrees with hn_inloop's counter = stop")


# ------------------------------------------------------------------------------------------------ (8)
def fake_run(night, sub, tag, case, N):
    import hl_driver as D
    return D.run_folder(os.path.join(night, sub, "runs", tag, "a1_0_1"), HI.ARM, case, N)


def write_passes(d, rows):
    os.makedirs(d, exist_ok=True)
    JC.write_csv(os.path.join(d, "passes.csv"), [dict(step=s, solve=v, kind=kind, k=k, net_on=on, act=act, reject=rj)
                                                 for s, v, kind, k, on, act, rj in rows])


SYN_PASSES = [(0, 0, "full", 0, 0, "", ""), (0, 0, "full", 2, 1, "", ""), (0, 0, "full", 3, 0, "stop", ""),
              (1, 0, "full", 2, 1, "", ""), (1, 0, "full", 4, 1, "reject", "pass_budget")]


def tree_of(d):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs)


def test_tables(root):
    night = os.path.join(root, "night_t")
    import hl_driver as D
    R = ("KHr_64", 271)
    for arm, C in (("HERM", 200.0), ("AA1", 100.0)):     # one rung of the ladder, exit rule on
        d = D.run_folder(os.path.join(night, "j2r2", "runs", HI.tag_of(arm, "on"), "a1_0_1"), HI.ARM, *R)
        os.makedirs(os.path.join(d, "hl_records"))
        os.makedirs(os.path.join(d, "hl_records_v2"))
        open(os.path.join(d, "hl_records", "runs.csv"), "w").write("x\n")
        JC.write_csv(os.path.join(d, "hl_records_v2", "runs.csv"), [dict(C=C, counted_steps=10, passes_total=80,
                     passes_accepted_full=60, full_steps_accepted=10, steps_fell_back=0, err_rel_l2=1e-8, q_k=0.8)])
    sc_src = os.path.join(night, "sc", "report", "sc_table_A.csv")
    os.makedirs(os.path.dirname(sc_src))
    JC.write_csv(sc_src, [
        dict(label="S-cheap", case=R[0], N=R[1], arm="C1 A-L1 ALT gate 0.5", arm_id="C1", C=85.0, C_without_fire=84.0, ok=True,
             r_C=0.425, fires=4, gate=0.5, rule="exit rule ON", rejected_after_fire=0, steps=2, full_steps_accepted=2, steps_fell_back=0),
        dict(label="S-cheap", case=R[0], N=R[1], arm="C2 A-L1 ALT gate 0.4", arm_id="C2", C=80.0, C_without_fire=78.0, ok=True,
             r_C=0.4, fires=3, gate=0.4, rule="exit rule ON", rejected_after_fire=1, steps=2, full_steps_accepted=1, steps_fell_back=1)])
    write_passes(fake_run(night, "sc", "C2_AL1_ALT_g0p4_exiton", *R), SYN_PASSES)
    sg_src = os.path.join(night, "sg", "report", "sg_table_A.csv")
    os.makedirs(os.path.dirname(sg_src))
    JC.write_csv(sg_src, [
        dict(label="S-cheap", case=R[0], N=R[1], arm="C2 A-L1 ALT gate 0.4", arm_id="C2", C=80.0, C_without_fire=78.0, ok=True, r_C=0.4),
        dict(label="S-gate", case=R[0], N=R[1], arm="G1 A-L1 ALT gate 0.3", arm_id="G1", C=70.0, C_without_fire=66.0, ok=True,
             r_C=0.35, fires=9, gate=0.3, rule="exit rule ON"),
        dict(label="S-gate", case=R[0], N=R[1], arm="G2 A-L1 ALT gate 0.2", arm_id="G2", C=75.0, C_without_fire=70.0, ok=True,
             r_C=0.375, fires=12, gate=0.2, rule="exit rule ON")])
    os.makedirs(os.path.join(night, "sg", "done"))
    open(os.path.join(night, "sg", "done", "DONE"), "w").write("x\n")
    write_passes(fake_run(night, "sg", "G1_AL1_ALT_g0p3_exiton", *R), SYN_PASSES[:3])
    dk = fake_run(night, "sc5", "K1_C5_ALT_g0p4_exiton", *R)   # a K1 run folder with a fire log (no records: not priced)
    S5.write_fires(os.path.join(dk, "sc5_fires.csv"), [fire(1, 0, c42=-0.04), fire(2, 0, c42=-0.04), fire(3, 1, c42=0.02)])
    prep = os.path.join(root, "t_src", "prep")
    write_prep(prep, R[0], [(271, "fit", -0.0537), (271, "held", -0.0302), (215, "fit", 0.05)])
    os.makedirs(os.path.join(night, "af", "cf2", "report"))
    json.dump(dict(sources=["%s=first" % os.path.dirname(prep)], data="-"),
              open(os.path.join(night, "af", "cf2", "report", "cf2_info.json"), "w"))
    S5._PREP.clear()
    before = {s: tree_of(os.path.join(night, s)) for s in ("sc", "sg", "j2r2", "af")}
    assert S5.main(["tables", "--night", night]) == 5    # K1 / K2 not run: failed rows, no crash
    assert {s: tree_of(os.path.join(night, s)) for s in before} == before                 # nothing written in a read folder
    assert "K1" not in SC.ARM and SC.STENCILS == ("A-L1", "LIN5")
    rep = os.path.join(night, "sc5", "report")
    rows = HI._rcsv(os.path.join(rep, "sc5_table_A.csv"))
    assert len(rows) == 28 * 7 and list(rows[0])[:len(SC.FIRST_COLS)] == list(SC.FIRST_COLS)
    assert all(r["rule"] == "exit rule ON" and r["exit"] == "on" for r in rows)
    i = 7 * SC.RUNGS28.index(R)
    blk = rows[i:i + 7]
    assert [(r["label"], r["arm"] if r["label"] == "ladder" else r["arm_id"]) for r in blk] == [
        ("ladder", "HERM"), ("ladder", "AA1"), ("S-cheap", "C2"), ("S-gate", "G1"), ("S-gate", "G2"), ("S-c5", "K1"), ("S-c5", "K2")]
    herm, aa1, c2, g1, g2, k1, k2 = blk
    assert herm["ok"] == "True" and float(aa1["C"]) == 100.0 and float(aa1["r_C"]) == 0.5
    assert float(c2["C"]) == 80.0 and float(c2["r_C"]) == 0.4 and c2["note"].startswith("READ from S-cheap's table")
    assert float(c2["r_C_vs_AA1"]) == 0.8 and float(c2["r_C_without_fire_vs_AA1"]) == 0.78 and float(c2["C_AA1"]) == 100.0
    assert float(g1["C"]) == 70.0 and float(g1["r_C"]) == 0.35 and float(g1["r_C_vs_AA1"]) == 0.7 and g1["gate"] == "0.3"
    assert g1["note"].startswith("READ from S-gate's table") and float(g2["r_C_without_fire_vs_AA1"]) == 0.7
    assert (k1["ok"], k1["status"], k1["arm"], k1["gate"], k1["stencil"], k1["mode"]) == (
        "False", "no records", "K1 C-5 ALT gate 0.4", "0.4", "C-5", "ALT")
    assert (k2["arm"], k2["stencil"], k2["status"]) == ("K2 C-3 ALT gate 0.4", "C-3", "no records")
    assert rows[2]["status"] == "no row of C2 in %s" % sc_src and rows[3]["status"] == "no row of G1 in %s" % sg_src
    st = SC.J.rjson(os.path.join(rep, "sc5_status.json"))
    assert len(st["failed"]) == 56 and st["runs"] == 56 and all(x[:2] in ("K1", "K2") for x in st["failed"])
    assert st["s_gate_absent"] is None and len(st["read_rows_missing"]) == 27 * 3 and sorted(st["arms"]) == ["C2", "G1", "G2", "K1", "K2"]
    assert st["s_cheap_table"]["sha256"] == SC.sha256(sc_src) and st["s_cheap_table"]["rows_found"] == 2
    assert st["s_gate_table"]["sha256"] == SC.sha256(sg_src) and st["s_gate_table"]["rows_found"] == 2
    assert st["cf2_info"]["sha256"] and st["rule"] == "exit rule ON on every row" and "ceil(31 / 5) = 7 axpy" in st["charge_rule"]
    assert st["tercile2_note"] == S5.TERCILE2_NOTE and "KHr_64 N 192" in st["tercile2_note"] and "4 of 45" in st["tercile2_note"]
    fc = HI._rcsv(os.path.join(rep, "sc5_fire_counts.csv"))
    assert len(fc) == 28 * 5 and [r["arm_id"] for r in fc[:5]] == ["C2", "G1", "G2", "K1", "K2"]
    x = {r["arm_id"]: r for r in fc if (r["case"], r["N"]) == (R[0], str(R[1]))}
    assert (x["C2"]["attempts_total"], x["C2"]["attempts_f1"], x["C2"]["attempts_f2"], x["C2"]["rejected_f2"], x["C2"]["fires_full"]) == (
        "2", "1", "1", "1", "3") and x["C2"]["fc_ok"] == "True" and x["C2"]["gate"] == "0.4"
    assert x["C2"]["source"] == os.path.join(fake_run(night, "sc", "C2_AL1_ALT_g0p4_exiton", *R), "passes.csv")
    assert x["G1"]["attempts_total"] == "1" and x["G1"]["source"].startswith(os.path.join(night, "sg", "runs"))
    assert x["G2"]["fc_status"] == "no passes.csv" and x["K1"]["fc_status"] == "no passes.csv"
    assert x["K1"]["source"].startswith(os.path.join(night, "sc5", "runs")) and all(r["rule"] == "exit rule ON" for r in fc)
    tc = HI._rcsv(os.path.join(rep, "sc5_tercile_counts.csv"))
    assert len(tc) == 28 and list(tc[0]) == list(S5.TC_COLS) and all(r["arm_id"] == "K1" for r in tc)
    t = [r for r in tc if (r["case"], r["N"]) == (R[0], str(R[1]))][0]
    assert (t["fires_total"], t["fires_t0"], t["fires_t1"], t["fires_t2"]) == ("3", "2", "1", "0")
    assert (t["records_n"], t["records_t0"], t["records_t1"], t["records_t2"], t["records_tercile"]) == ("2", "2", "0", "0", "0")
    assert t["fires_in_a_tercile_without_records"] == "1" and t["status"] == "" and t["source"] == os.path.join(dk, "sc5_fires.csv")
    assert sum(1 for r in tc if r["status"] == "no sc5_fires.csv") == 27 and len(st["tercile_rows_without_fire_log"]) == 27
    ba = HI._rcsv(os.path.join(rep, "sc5_fire_counts_by_arm.csv"))
    assert [(r["arm_id"], r["rungs"], r["rungs_counted"]) for r in ba] == [("C2", "28", "1"), ("G1", "28", "1"), ("G2", "28", "0"),
                                                                             ("K1", "28", "0"), ("K2", "28", "0")]
    k1b = [r for r in ba if r["arm_id"] == "K1"][0]
    assert (k1b["fires_t0"], k1b["fires_t1"], k1b["fires_t2"], k1b["rungs_with_fire_log"]) == ("2", "1", "0", "1")
    assert all(r["note"].startswith("footnote aggregate") for r in ba)
    # S-gate not done: G1 / G2 absent, named in the status, never a failure of its own; no record of CF2's sources: said
    os.remove(os.path.join(night, "sg", "done", "DONE"))
    os.remove(os.path.join(night, "af", "cf2", "report", "cf2_info.json"))
    assert S5.main(["tables", "--night", night, "--sub", "sc5_b"]) == 5
    rows = HI._rcsv(os.path.join(night, "sc5_b", "report", "sc5_table_A.csv"))
    assert len(rows) == 28 * 5 and not any(r["arm_id"] in ("G1", "G2") for r in rows)
    st = SC.J.rjson(os.path.join(night, "sc5_b", "report", "sc5_status.json"))
    assert st["s_gate_absent"].startswith("S-gate is not done at table time") and sorted(st["arms"]) == ["C2", "K1", "K2"]
    assert st["s_gate_table"]["sha256"] is None and len(st["failed"]) == 56 and st["cf2_info"]["sha256"] is None
    assert len(HI._rcsv(os.path.join(night, "sc5_b", "report", "sc5_fire_counts.csv"))) == 28 * 3
    tc = HI._rcsv(os.path.join(night, "sc5_b", "report", "sc5_tercile_counts.csv"))
    assert all(r["records_n"] == "" and "no record of CF2's sources" in r["status"] for r in tc)
    os.remove(sc_src)                                    # S-cheap's table absent: every C2 row says so, no crash
    assert S5.main(["tables", "--night", night, "--sub", "sc5_c"]) == 5
    rows = HI._rcsv(os.path.join(night, "sc5_c", "report", "sc5_table_A.csv"))
    assert all(r["status"] == "S-cheap's table is missing: %s" % sc_src for r in rows if r["arm_id"] == "C2")
    print("ok (8) 'tables' alone on a synthetic night: 196 rows, per rung the ladder's HERM, AA1, then C2 READ from S-cheap's "
          "table, G1 / G2 READ from S-gate's table (S-gate done), K1 / K2 (label S-c5); 'exit rule ON' on every row; "
          "r_C_vs_AA1 formed (C2 0.8, G1 0.7); sc5_fire_counts.csv 140 rows (C2 under sc/runs, G1 / G2 under sg/runs, K1 / "
          "K2 under sc5/runs); sc5_tercile_counts.csv 28 rows: fires per tercile of the K1 run beside the terciles of the "
          "rung's stored records; by-arm totals as a footnote file; sc5_status.json holds the sha256 of the tables read; "
          "S-gate not done: 140 rows, G1 / G2 named absent in the status; a missing S-cheap table / cf2_info.json named, "
          "no crash; nothing written under sc/, sg/, j2r2/, af/")


# ------------------------------------------------------------------------------------------------ (9)
def test_real_prep():
    f = next((p for p in FACTS if all(os.path.isdir(os.path.join(p, s)) for s in ("first", "later", "later8"))), None)
    if f is None:
        print("ok (9) real prep csvs: SKIPPED (the laptop copy HERMES_Sc5_facts_20261201 is not on this machine)")
        return
    dirs = [os.path.join(f, s) for s in ("first", "later", "later8")]
    S5._PREP.clear()
    a, b = S5.rung_records(dirs, "TGVk0p2_64", 156), S5.rung_records(dirs, "KHr_64", 271)
    assert (a["n_records"], a["n_per_tercile"], a["tercile"]) == (27, [0, 27, 0], 1), a
    assert (b["n_records"], b["n_per_tercile"], b["tercile"]) == (104, [104, 0, 0], 0), b
    assert a["w_max_rel_spread"] == 0.0 and b["w_max_rel_spread"] == 0.0
    c = S5.rung_records(dirs, "KHr_64", 215)
    assert c["n_per_tercile"] == [0, 85, 0]              # N 215: the same tercile as TGVk0p2_64 N 156 (not a second one)
    ok, recs = S5.smoke_plan_check(dirs)
    assert ok and recs["K1"]["tercile"] == 1 and recs["K1_KHr"]["tercile"] == 0
    ra, rb = recs["K1"]["c42_range_widened"], recs["K1_KHr"]["c42_range_widened"]
    assert ra == [a["c42_min"] - 0.03, a["c42_max"] + 0.03] and rb == [b["c42_min"] - 0.03, b["c42_max"] + 0.03]
    assert rb[1] < S5.EDGES[0] < ra[0] and ra[1] > S5.EDGES[1]     # KHr_64: inside tercile 0; TGVk0p2_64: crosses the upper edge
    t2 = {k: S5.rung_records(dirs, *k)["n_per_tercile"] for k in (("KHr_64", 192), ("TGVk0p2_64", 147), ("KHk0p0336_64", 192))}
    assert t2 == {("KHr_64", 192): [0, 0, 61], ("TGVk0p2_64", 147): [0, 41, 4], ("KHk0p0336_64", 192): [0, 43, 18]}, t2
    tab = {(r["case"], int(r["N"])): [int(r["n_t0"]), int(r["n_t1"]), int(r["n_t2"])]
           for r in HI._rcsv(os.path.join(f, "rung28.csv"))} if os.path.exists(os.path.join(f, "rung28.csv")) else {}
    n = 0
    for c_, N in SC.RUNGS28:
        if (c_, N) in tab:
            assert S5.rung_records(dirs, c_, N)["n_per_tercile"] == tab[(c_, N)], (c_, N)
            n += 1
    S5._PREP.clear()
    print("ok (9) real prep csvs (%s): TGVk0p2_64 N 156: 27 records, all tercile 1 (c42 %.4f to %.4f); KHr_64 N 271: 104 "
          "records, all tercile 0 (c42 %.4f to %.4f); check 2's ranges (stored range widened by 0.03): TGVk0p2_64 N 156 "
          "[%.4f, %.4f], KHr_64 N 271 [%.4f, %.4f] (edges %.4f, %.4f); KHr_64 N 215: 85 records, all tercile 1; record w "
          "constant per rung; tercile 2 on the 28 rungs: KHr_64 N 192 61 of 61, TGVk0p2_64 N 147 4 of 45, KHk0p0336_64 N "
          "192 18 of 61; n per tercile equal to rung28.csv on %d of the 28 rungs" % (
              f, a["c42_min"], a["c42_max"], b["c42_min"], b["c42_max"], ra[0], ra[1], rb[0], rb[1], S5.EDGES[0], S5.EDGES[1], n))


# ------------------------------------------------------------------------------------------------ jax tests (LAST)
class FakeSch(object):
    def __init__(self, w, dx, g):
        self.w = np.asarray(w, np.float64)
        self.p = types.SimpleNamespace(norm=self.norm)
        self.prob_raw = types.SimpleNamespace(w=self.w.reshape(5, 1, 1, 1))
        self.fields = types.SimpleNamespace(dx=dx, g=g)
        self.calls = []

    def norm(self, x):
        x = np.asarray(x, np.float64)
        return math.sqrt(float(np.sum(self.w ** 2 * np.sum(x.reshape(5, -1) ** 2, axis=1))))

    def _V(self, *x):
        self.calls.append(x)


class FakeRec(object):
    def __init__(self):
        self.fires = []

    def note_fire(self, k, qg, nd, nc):
        self.fires.append((k, qg, nd, nc))


def np_c42(u, h, dx, gamma):
    rho = u[0]
    v = u[1:4] / rho
    p = (gamma - 1.0) * (u[4] - 0.5 * rho * np.sum(v * v, axis=0))
    vel = np.abs(v) + np.sqrt(np.maximum(gamma * p / rho, 0.0))
    return float(np.log10(np.max(sum(vel[i] * h / dx[i] for i in range(3))) + 1e-12))


def hand(Weff, w, d, dp):
    """the algebraic form: c_f = (1 / w_f) sum_j Weff[f, j] w_g(j) roll(raw channel g(j))  (sd and nd cancel)"""
    raw = np.concatenate([d, dp], axis=0)
    c = np.zeros_like(d)
    for g in range(10):
        for j, (ax, o) in enumerate(S5.OFF7):
            xs = raw[g] if ax is None else np.roll(raw[g], -o, axis=ax)
            c += (Weff[:, g * 7 + j] * w[g % 5])[:, None, None, None] * xs[None]
    return c / w[:, None, None, None]


def test_corr(cf2):
    st5, st3 = S5.load_stencil5("C-5", cf2), S5.load_stencil5("C-3", cf2)
    rec = FakeRec()
    lin = HI.LazyLinCorr(np.zeros((5, 190)), np.ones(5), "ALT", 0.4, rec)                   # what hn_inloop.run_one builds
    k1 = S5.Sc5Corr.from_lin(lin, st5, check_fires=True)
    assert isinstance(k1, SC.StencilCorr) and isinstance(k1, HI.LinCorr) and k1.cnt is lin.cnt and k1.rec is rec
    assert (k1.mode, k1.g, k1.name, k1.fn, k1._ready, k1.tercile) == ("ALT", 0.4, "sc5:C-5", None, False, True)
    assert "jax" not in sys.modules, "jax imported at the construction of the correction object"
    assert S5.Sc5Corr.gate_open is HI.LinCorr.gate_open and SC.StencilCorr.correct is HI.LazyLinCorr.correct
    assert not k1.gate_open(1, 0.9) and k1.gate_open(2, 0.41) and not k1.gate_open(2, 0.39) and not k1.gate_open(3, 2.6)
    assert sum(S5.cfl_ops().values()) == S5.CFL_POINTWISE == 31
    assert S5.charge5(7, True) == dict(axpy_taps=350, scale=10, norm=1, axpy_update=1, cfl_axpy=7, cfl_norm=1,
                                       cfl_single_field_pointwise_ops=31, cfl_max_reductions=1)
    assert S5.charge5(7, False) == dict(SC.charge_of(7), cfl_axpy=0, cfl_norm=0, cfl_single_field_pointwise_ops=0, cfl_max_reductions=0)
    vk = lambda kind, n: "%s[n=%d]" % (kind, n)          # noqa: E731  (ledger3d.vkey's form)
    assert S5.ledger_counts(S5.charge5(7, True), vk) == {("run", "axpy[n=1310720]"): 358, ("run", "scale[n=1310720]"): 10,
                                                         ("run", "norm[n=1310720]"): 2}
    assert S5.ledger_counts(S5.charge5(7, False), vk) == {("run", "axpy[n=1310720]"): 351, ("run", "scale[n=1310720]"): 10,
                                                          ("run", "norm[n=1310720]"): 1}
    try:
        k1._ensure()
        raise AssertionError("the map was built outside correct()")
    except RuntimeError:
        pass
    assert "jax" not in sys.modules
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rng = np.random.default_rng(11)
    gamma, dx = 1.4, (0.1, 0.13, 0.17)
    w = rng.uniform(0.5, 2.0, 5) * np.array([1e-3, 2e-3, 8e-3, 4e-2, 8e-4])
    sch = FakeSch(w, dx, gamma)
    u = S5.valid_state(rng, GRID, gamma)
    C1 = 10.0 ** np_c42(u, 1.0, dx, gamma)
    hs = [0.9 / C1, 1.1 / C1, 1.5 / C1]                  # CFL 0.9, 1.1, 1.5: terciles 0, 1, 2
    d = rng.normal(size=(5,) + GRID) * rng.uniform(1e-7, 1e-5, 5)[:, None, None, None]
    dp = rng.normal(size=(5,) + GRID) * 3e-6
    nd = sch.norm(d)
    dj, dpj, uj = jnp.asarray(d), jnp.asarray(dp), jnp.asarray(u)
    # no d_prev: hn_inloop's own rule, inherited; nothing logged, no fire
    c0, i0 = k1.correct(sch, 2, uj, dj, nd, dict(d_prev=None), 0.7, None, hs[0], 0.0)
    assert c0 is None and i0 == dict(no_dprev=True) and k1.cnt == dict(fires=0, gate_open=1, no_dprev=1) and k1.log == []
    assert k1._ready and k1._ctx is None and k1.geom == dict(w=w.tolist(), dx=list(dx), gamma=gamma)
    assert k1.gate_open(1, 0.9) is False                 # a new attempt
    seen = []
    for it, h, b in ((2, hs[1], 1), (4, hs[0], 0), (6, hs[2], 2)):
        assert k1.gate_open(it, 0.7)
        c, info = k1.correct(sch, it, uj, dj, nd, dict(d_prev=dpj), 0.7, None, h, 0.0)
        assert info == dict(lin=True) and k1.fired and k1.last_fire == it and c.dtype == jnp.float64
        assert not k1.gate_open(it + 1, 0.9)             # ALT: no fire on the pass right after a fire
        row = k1.log[-1]
        assert (row["fire"], row["it"], row["qg"], row["nd"], row["tercile"]) == (len(k1.log), it, 0.7, nd, b)
        assert abs(row["c42"] - np_c42(u, h, dx, gamma)) <= 1e-14 and S5.tercile(row["c42"]) == b
        assert row["nd_rel_dev"] <= 1e-12 and [row["w%d" % i] for i in range(5)] == w.tolist()
        hd = hand(st5["Weff"][b], w, d, dp)
        dv = float(np.max(np.abs(np.asarray(c) - hd)) / np.max(np.abs(hd)))
        assert dv <= 1e-12, dv
        assert rec.fires[-1][:3] == (it, 0.7, nd) and abs(rec.fires[-1][3] - sch.norm(np.asarray(c))) <= 1e-12 * rec.fires[-1][3]
        seen.append(dv)
    assert k1.cnt["fires"] == 3 and lin.cnt["fires"] == 3 and k1.per_tercile() == [1, 1, 1] and len(rec.fires) == 3
    assert k1.gate_open(8, 0.7) and not k1.gate_open(8, 0.4) and not k1.gate_open(8, 2.6)   # gate 0.4, upper bound 2.5
    k1.charge(sch, 77)
    assert sch.calls == [("axpy", 77, 350), ("scale", 77, 10), ("norm", 77, 1), ("axpy", 77, 1), ("axpy", 77, 7), ("norm", 77, 1)]
    # K2 (C-3): no tercile, no CFL charge, no --check-fires columns unless asked
    k2 = S5.Sc5Corr(st3, "ALT", 0.4, None)
    sch2 = FakeSch(w, dx, gamma)
    assert k2.gate_open(1, 0.9) is False and k2.gate_open(2, 0.5)
    c, info = k2.correct(sch2, 2, uj, dj, nd, dict(d_prev=dpj), 0.5, None, hs[2], 0.0)
    hd = hand(st3["Weff"][0], w, d, dp)
    dv3 = float(np.max(np.abs(np.asarray(c) - hd)) / np.max(np.abs(hd)))
    assert dv3 <= 1e-12 and k2.log == [dict(fire=1, it=2, qg=0.5, nd=nd, c42=None, tercile=0)] and k2.per_tercile() == [1, 0, 0]
    k2.charge(sch2, 77)
    assert sch2.calls == [("axpy", 77, 350), ("scale", 77, 10), ("norm", 77, 1), ("axpy", 77, 1)]
    k2b = S5.Sc5Corr(st3, "ALT", 0.4, None)              # C-3 needs no dx / gamma of the solver
    sch3 = FakeSch(w, dx, gamma)
    sch3.fields = None
    assert k2b.correct(sch3, 2, uj, dj, nd, dict(d_prev=dpj), 0.5, None, hs[2], 0.0)[0] is not None
    kb = S5.Sc5Corr(st5, "ALT", 0.4, None)               # C-5 does: fail loudly
    try:
        kb.correct(sch3, 2, uj, dj, nd, dict(d_prev=dpj), 0.5, None, hs[2], 0.0)
        raise AssertionError("C-5 ran without dx / gamma")
    except RuntimeError:
        pass
    assert kb._ctx is None
    tmp = tempfile.mkdtemp(prefix="j4sc5_f_")
    try:
        S5.write_fires(os.path.join(tmp, "sc5_fires.csv"), k1.log)
        back = S5.read_fires(os.path.join(tmp, "sc5_fires.csv"))
        assert [int(r["tercile"]) for r in back] == [1, 0, 2] and float(back[0]["nd"]) == nd and float(back[0]["c42"]) == k1.log[0]["c42"]
        S5.write_fires(os.path.join(tmp, "empty.csv"), [])
        assert S5.read_fires(os.path.join(tmp, "empty.csv")) == [] and S5.read_fires(os.path.join(tmp, "none.csv")) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ok (3) the correction object (jax CPU, grid %s): hn_inloop's gate_open and LazyLinCorr.correct are the inherited "
          "code; gate 0.4 (upper bound 2.5), ALT: no fire on the pass right after a fire, no_dprev counted and not fired, "
          "counters shared with hn_inloop's object, recorder called per fire; fire log rows (fire, pass, q_gate, nd, c42, "
          "tercile, nd_check, w); three fires at CFL 0.9 / 1.1 / 1.5 pick terciles 0 / 1 / 2 and equal the algebraic form "
          "with that weight set (max relative deviation %.2e); charge K1: 350 + 1 + 7 axpy, 10 scale, 1 + 1 norm; K2: 350 "
          "+ 1 axpy, 10 scale, 1 norm (C-3 deviation %.2e); no jax before the first correct()" % (GRID, max(seen), dv3))


def test_cfl():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import v2_unroll as VU
    rng = np.random.default_rng(21)
    gamma, worst, n, bit = 1.4, 0.0, 0, 0
    for dx in ((0.1, 0.13, 0.17), (2 * math.pi / 64,) * 3):
        f5 = S5.composed_fn(S5.OFF7, dx, gamma)
        cj = jax.jit(lambda u_, h_, dx=dx: S5.cfl(u_, h_, dx, gamma))
        for _ in range(3):
            u = S5.valid_state(rng, GRID, gamma)
            uj = jnp.asarray(u)
            d = jnp.asarray(rng.normal(size=(5,) + GRID))
            for h in (1e-3, 7.3e-3, 4.1e-2):
                ref = float(VU.raw_consts_j(h, 1.7, VU.axis_speeds_j(uj, gamma), dx, 0.6)[2])
                got = [float(S5.cfl(uj, h, dx, gamma)), float(cj(uj, h)),
                       float(f5(jnp.zeros((3, 5, 70)), jnp.ones(5), d, d, 1.0, uj, h)[1])]
                assert abs(ref - np_c42(u, h, dx, gamma)) <= 1e-13
                for g in got:
                    worst = max(worst, abs(g - ref))
                    bit += int(g == ref)
                    n += 1
                    assert abs(g - ref) <= 1e-15, (g, ref)
    tj = jax.jit(S5.tercile_j)
    binf = CF._tercile(np.asarray(S5.EDGES), 2)
    e0, e1 = S5.EDGES
    for x in (-0.2, e0 - 1e-12, np.nextafter(e0, -1), e0, np.nextafter(e0, 1), 0.05, np.nextafter(e1, -1), e1, np.nextafter(e1, 1), 0.3):
        b = binf(dict(c4=np.array([0.0, 0.0, x, 0.0])))
        assert S5.tercile(x) == b == int(tj(float(x))) == int(S5.tercile_j(float(x))), x
    assert [S5.tercile(x) for x in (-1.0, e0, 0.05, e1, 1.0)] == [0, 1, 1, 2, 2]
    print("ok (2) jax CPU: cfl(u, h, dx, gamma) (plain, jitted, and inside the composed fire call) == "
          "v2_unroll.raw_consts_j(h, kmax, axis_speeds_j(u, gamma), dx, q)[2] on valid states: max |difference| %.1e, "
          "bit for bit in %d of %d (limit 1e-15); the tercile (host and device) == j4_cf._tercile(EDGES, 2) at and "
          "around both edges (a value equal to an edge goes to the upper set)" % (worst, bit, n))


def test_map(cf2):
    import jax
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(7)
    sts = {nm: S5.load_stencil5(nm, cf2) for nm in S5.STENCILS5}
    assert np.array_equal(S5.cf_task(sts["C-5"])["cols"], CF2.AL1) and np.array_equal(CF2.AL1, CF.cols(range(10), CF.offs_of((1,))))
    assert [CF.COLS[i] for i in CF2.AL1[:8]] == [(0, o) for o in S5.OFF7] + [(1, (None, 0))]     # g-major, then offset
    tj = jax.jit(S5.tercile_j)
    binf = CF._tercile(np.asarray(S5.EDGES), 2)
    fns = {nm: S5.map_fn(st["offs"]) for nm, st in sts.items()}
    worst, cs = {nm: [0.0, 0.0] for nm in sts}, {}
    for b, c42 in ((0, -0.03), (1, 0.05), (2, 0.11), (1, S5.EDGES[0]), (2, S5.EDGES[1])):
        d = rng.normal(size=(5,) + GRID) * rng.uniform(1e-7, 1e-5, 5)[:, None, None, None]
        dp = rng.normal(size=(5,) + GRID) * 3e-6
        sd = np.max(np.abs(d), axis=(1, 2, 3))
        F = np.concatenate([d / sd[:, None, None, None], dp / sd[:, None, None, None], rng.normal(size=(10,) + GRID)], axis=0)
        w = rng.uniform(0.5, 2.0, 5) * np.array([1e-3, 2e-3, 8e-3, 4e-2, 8e-4])
        r = dict(rid="r%d" % b, sd=sd, w=w, q_k=0.7, c4=np.array([-2.3, 1.1, c42, -0.2]),
                 nd=math.sqrt(float(np.sum(w ** 2 * np.sum(d.reshape(5, -1) ** 2, axis=1)))))
        bc = int(tj(float(r["c4"][2])))
        assert bc == b == binf(r) == S5.tercile(c42)
        for nm, st in sts.items():
            bb = bc if st["nb"] > 1 else 0
            dv, l2 = S5.check1_one(st, fns[nm], r, F, sd, bb)
            assert dv <= S5.CHECK1_TOL and l2 <= S5.CHECK1_TOL, (nm, b, dv, l2)
            worst[nm] = [max(worst[nm][0], dv), max(worst[nm][1], l2)]
            c = np.asarray(fns[nm](st["Weff"], w, d, dp, r["nd"], bb))
            hd = hand(st["Weff"][bb], w, d, dp)
            assert float(np.max(np.abs(c - hd)) / np.max(np.abs(hd))) <= 1e-12            # sd and nd cancel
            c_nd = np.asarray(fns[nm](st["Weff"], w, d, dp, 3.7 * r["nd"], bb))
            assert float(np.max(np.abs(c_nd - c)) / np.max(np.abs(c))) <= 1e-12
            if nm == "C-5" and b == 1 and c42 == 0.05:
                cs = {k: np.asarray(fns[nm](st["Weff"], w, d, dp, r["nd"], k)) for k in range(3)}
                cs[3] = np.asarray(fns["C-3"](sts["C-3"]["Weff"], w, d, dp, r["nd"], 0))
    rel = lambda x, y: float(np.max(np.abs(x - y)) / np.max(np.abs(y)))                    # noqa: E731
    assert min(rel(cs[0], cs[1]), rel(cs[1], cs[2]), rel(cs[0], cs[2]), rel(cs[3], cs[1])) > 1e-3   # four different maps
    # the record choice of check 1: 3 per tercile from the fit set and from the H set, sorted by rid
    recs = [dict(rid="%s|%03d" % (s, i), set=s, c4=np.array([0.0, 0.0, (-0.05, 0.05, 0.2)[i % 3], 0.0]))
            for s in ("fit", "V", "H") for i in range(30, 0, -1)]
    pick, short = S5.check1_pick(recs, binf)
    assert not short and len(pick) == 18 and [(s, b) for s, b, _ in pick] == [(s, b) for s in ("fit", "H") for b in range(3) for _ in range(3)]
    assert [r["rid"] for _, _, r in pick[:3]] == ["fit|003", "fit|006", "fit|009"] and all(r["set"] != "V" for _, _, r in pick)
    assert S5.check1_pick(recs[:40], binf)[1] == ["H tercile 0: 0 records", "H tercile 1: 0 records", "H tercile 2: 0 records"]
    print("ok (1) jax CPU: the child's map with the REAL files == j4_cf.apply_direct (a_in = s_out = 'S') on synthetic "
          "records, each of the three C-5 weight sets (tercile by the child's own function == I-G4's bin, also at both "
          "edges) and C-3: max relative deviation C-5 %.2e (L2 %.2e), C-3 %.2e (L2 %.2e), limit 1e-12; columns = "
          "j4_cf.cols(range(10), offsets) = j4_cf2.AL1 (g-major, then offset); the algebraic form holds (nd and sd "
          "cancel); the three weight sets and C-3 are four different maps; check 1's record choice (3 per tercile, fit "
          "and H, sorted by rid)" % (worst["C-5"][0], worst["C-5"][1], worst["C-3"][0], worst["C-3"][1]))


def main():
    root = tempfile.mkdtemp(prefix="j4sc5_test_")
    try:
        cf2, src = real_cf2(root)
        print("== real CF2 files from %s" % src)
        test_plan(root)
        test_others_unchanged(root)
        test_guards(root, cf2)
        test_check2(root)
        test_tables(root)
        test_real_prep()
        assert "jax" not in sys.modules, "jax was imported by S-c5's own code before the solver-side tests ended"
        test_corr(cf2)
        test_cfl()
        test_map(cf2)
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
