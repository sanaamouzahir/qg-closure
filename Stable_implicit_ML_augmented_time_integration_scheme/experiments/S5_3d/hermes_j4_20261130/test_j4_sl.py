"""test_j4_sl.py -- laptop tests of S-large (TO_LANE_047 section 4) on the REAL j4_sc / j4_sc5 / j4_sx / hn_inloop
modules.  Tiny: no solver run, no field, no jax (asserted at the end: nothing of this job needs it outside a child).
 (1) the plan: 56 runs, HERM, AA1, C2, K1 over the 14 rungs; the child and the arguments of each; four folders under
     sl/runs; `plan` writes nothing
 (2) the smoke list: S-cheap's two identity pairs (the very entries, the same commands); wave 2 = HERM, AA1, C2, K1 on
     TGVk0p2_64 N 130 and K1 on KHr_64 N 160, K1 with --check-fires; the K1 smoke rungs' stored records; check 2
 (3) S-cheap's and S-c5's module objects unchanged after this job's plan and swaps, also after an exception; S-cheap's
     121-run plan and S-c5's 56-run plan unchanged
 (4) the fire-price dispatcher: A-L1 rows read done/sc_timing.json, C-5 rows done/sc5_timing.json (synthetic files, a
     synthetic pricer); the price check; the timing record
 (5) cost_rule / solve_record_passes from synthetic solves_k_check.json; fit_rule from a synthetic fit table
 (6) `tables` end to end on a synthetic night (the price functions stubbed): column order, ratios to HERM and AA1,
     r_eps_vs_AA1, ppafs empty with the note when no full step was accepted, fire counts, fires per tercile, the
     by-arm file's footnote note, the status file
 (7) consistency: sweep10 (synthetic csv with a mismatch), the census constants (== the laptop csv when it exists),
     the row identities
 (8) guards: the output folder on every read folder -> exit 2; a wrong A-L1 / C-5 / C-3 sha256 -> exit 2; a file
     changed between two segments -> exit 2
 (9) the K1 child's class is j4_sc5.Sc5Corr
(10) the K1 smoke rungs' records on the laptop prep copies (n, c42 range, tercile 2), when present
Real files: $SC5_CF2 (CF2's folder: W/C-5.npz, W/C-3.npz, fit_info.json) or the laptop copy HERMES_Sc5_facts_20261201.  The launch
variables of the job (NIGHT, S5_CODE_ROOT, HN_TREE, SL_SUB) are never read.
    python -B test_j4_sl.py"""
import csv
import json
import os
import shutil
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_sl as SL  # noqa: E402  (j4_sc5 -> j4_sc -> j4_sx -> hn_inloop: no jax)
import numpy as np  # noqa: E402

SC, SC5, SX, HI, J8 = SL.SC, SL.SC5, SL.SX, SL.HI, SL.J8
assert "jax" not in sys.modules, "the S-large modules imported jax"
FACTS = [p for p in ("/mnt/c/Users/mouza/Downloads/HERMES_Sc5_facts_20261201", r"C:\Users\mouza\Downloads\HERMES_Sc5_facts_20261201")
         if os.path.isdir(p)]
TAGS = dict(HERM="HERM_exiton_hn_inloop", AA1="AA1_exiton_hn_inloop", C2="C2_AL1_ALT_g0p4_exiton", K1="K1_C5_ALT_g0p4_exiton")
W_REC = [0.0009534786777, 0.001907787979, 0.007789702886, 0.04487608527, 0.0007658064942]
RA, RB = ("TGVk0p2_64", 130), ("KHr_64", 160)


def ns(night, **kw):
    d = dict(night=night, j2="j2r2", sq="sq", sc="sc", sc5="sc5", sg="sg", cf=None, cf2=None, cpus=16, sub="sl", only=None,
             sweep10=None)
    d.update(kw)
    return types.SimpleNamespace(**d)


def real_cf2(root):
    """CF2's real C-5 and C-3 files copied into root/cf2 in ORCD's layout (W/<name>.npz, fit_info.json)"""
    for p in [os.environ.get("SC5_CF2")] + [os.path.join(f, "cf2_W") for f in FACTS]:
        if not p:
            continue
        for wd in (os.path.join(p, "W"), p):
            if all(os.path.exists(os.path.join(wd, "%s.npz" % nm)) for nm in SC5.STENCILS5) and os.path.exists(
                    os.path.join(p, "fit_info.json")):
                dst = os.path.join(root, "cf2")
                os.makedirs(os.path.join(dst, "W"))
                for nm in SC5.STENCILS5:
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
        assert ex.code == code, (what, ex.code)
        return
    raise AssertionError("%s was accepted" % what)


def wcsv(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(o, open(p, "w"))


def tree_of(d):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs)


def sc_state():
    return (SC.ARMS, SC.ARM, SC.cmd_of, SC.plan, SC.STENCILS, SC.SMOKE_RUNS, SC.fire_price, SC.sg_root)


# ------------------------------------------------------------------------------------------------ (1)
def test_plan(root):
    a = ns(os.path.join(root, "night"))
    H = os.path.join(a.night, "sl")
    P = SL.plan14(a, H)
    assert len(P) == 56 and len({p[0] for p in P}) == 56 and len(SL.RUNGS14) == 14
    assert [p[1] for p in P] == ["HERM"] * 14 + ["AA1"] * 14 + ["C2"] * 14 + ["K1"] * 14
    assert all([(p[2], p[3]) for p in P[i:i + 14]] == SL.RUNGS14 for i in (0, 14, 28, 42))
    assert SL.RUNGS14 == [("TGVk0p2_64", 123), ("TGVk0p2_64", 130), ("TGVk0p2_64", 138), ("TGVk0p252_64", 123),
                          ("TGVk0p252_64", 130), ("TGVk0p252_64", 138), ("KHr_64", 151), ("KHr_64", 160), ("KHr_64", 170),
                          ("KHr_64", 181), ("KHk0p0336_64", 151), ("KHk0p0336_64", 160), ("KHk0p0336_64", 170),
                          ("KHk0p0336_64", 181)]
    assert not set(SL.RUNGS14) & set(SC.RUNGS28)         # above the ladder: no rung of the ladder
    assert not any(SX.JC.is_sealed(c) for c, _ in SL.RUNGS14)
    bases = set()
    for tid, arm, c, N, cmd, env, base in P:
        g = lambda k: cmd[cmd.index(k) + 1]              # noqa: E731
        assert cmd[3] == "run" and (g("--case"), int(g("--N")), g("--exit")) == (c, N, "on")
        assert g("--lin") == os.path.join(a.night, "lin", "lin_W.npz") and "--max-steps" not in cmd and "--check-fires" not in cmd
        assert tid == "%s_%s_N%04d" % (TAGS[arm], c, N)
        assert os.path.abspath(base) == os.path.abspath(os.path.join(H, "runs", TAGS[arm]))
        assert os.path.abspath(g("--out-root")).startswith(os.path.abspath(base) + os.sep)
        bases.add(base)
        if arm in ("HERM", "AA1"):                       # hn_inloop's own child, as the ladder ran it
            assert cmd[2] == os.path.join(HI.CODE, "hn_inloop.py") and g("--arm") == arm
            assert "--stencil" not in cmd and "--cf" not in cmd and "--cf2" not in cmd
            assert _nort(cmd) == _nort(HI.child_cmd(a, c, N, arm, "on", "x")[0]) == _nort(SC.cmd_of(a, H, c, N, plain=arm)[0])
        elif arm == "C2":                                # S-cheap's child, S-cheap's own command
            assert cmd[2] == os.path.join(CODE, "j4_sc.py") and (g("--stencil"), g("--arm")) == ("A-L1", "LIN_ALT_g0.4")
            assert g("--cf") == os.path.join(a.night, "j4a", "cf") and "--cf2" not in cmd
            assert _nort(cmd) == _nort(SC.cmd_of(a, H, c, N, aid="C2")[0])
        else:                                            # S-c5's child, S-c5's own command
            assert cmd[2] == os.path.join(CODE, "j4_sc5.py") and (g("--stencil"), g("--arm")) == ("C-5", "LIN_ALT_g0.4")
            assert g("--cf2") == os.path.join(a.night, "af", "cf2") and "--cf" not in cmd
            with SC5.sc5():
                assert _nort(cmd) == _nort(SC.cmd_of(a, H, c, N, aid="K1")[0])
    assert len(bases) == 4
    assert SL.ARMS_SL[0][:5] == SC.ARM["C2"][:5] == ("C2", "A-L1", "ALT", "0.4", "on")
    assert SL.ARMS_SL[1][:5] == SC5.ARM_K["K1"][:5] == ("K1", "C-5", "ALT", "0.4", "on")
    assert all(x[5] is SL.RUNGS14 for x in SL.ARMS_SL)
    with SL.sl():
        assert SC.label_of("C2") == "C2 A-L1 ALT gate 0.4" and SC.label_of("K1") == "K1 C-5 ALT gate 0.4"
    assert SL.main(["plan", "--night", a.night]) == 0 and not os.path.exists(a.night)       # prints, writes nothing
    print("ok (1) plan: 56 runs in the order HERM, AA1, C2, K1 over the 14 rungs (none on the ladder, none sealed); HERM / "
          "AA1 = hn_inloop.py run --arm HERM / AA1 --exit on (hn_inloop.child_cmd's command, S-cheap's plain cmd_of); C2 = "
          "j4_sc.py --stencil A-L1 --arm LIN_ALT_g0.4 --cf (S-cheap's own command); K1 = j4_sc5.py --stencil C-5 --arm "
          "LIN_ALT_g0.4 --cf2 (S-c5's own command), no --check-fires on full runs; four folders under sl/runs: %s; `plan` "
          "writes nothing" % ", ".join(TAGS[k] for k in SL.ARM_ORDER))


# ------------------------------------------------------------------------------------------------ (2)
def write_prep(d, case, rows):
    wcsv(os.path.join(d, "%s.csv" % case), [dict(rid="%s|%d|%d" % (case, N, i), case=case, N=N, split=sp, c42=c42,
         **{"w%d" % k: W_REC[k] for k in range(5)}) for i, (N, sp, c42) in enumerate(rows)])


def fire(i, t, c42, dev=1e-15):
    r = dict(fire=i, it=2 * i, qg=0.6, nd=1e-7, c42=c42, tercile=t, nd_check=1e-7, nd_rel_dev=dev)
    r.update({"w%d" % k: W_REC[k] for k in range(5)})
    return r


def test_smoke_list(root):
    a = ns(os.path.join(root, "night"))
    H = os.path.join(a.night, "sl")
    keys = [[k for k, _, _ in w] for w in SL.SMOKE_RUNS_SL]
    assert keys == [["hn_ONE_g0.5", "new_ONE_g0.5", "hn_ONE_g0.4", "new_ONE_g0.4"], ["HERM", "AA1", "C2", "K1", "K1_KHr"]]
    assert all(x is y for x, y in zip(SL.SMOKE_RUNS_SL[0], SC.SMOKE_RUNS_SG[0])) and len(SL.SMOKE_RUNS_SL[0]) == 4
    assert all(x is y for x, y in zip(SL.SMOKE_RUNS_SL[0], SC.SMOKE_RUNS[0][:4]))
    assert all(ka in keys[0] and kb in keys[0] for _, ka, kb in SC.IDENTITIES)
    assert [r for _, _, r in SL.SMOKE_RUNS_SL[1]] == [RA] * 4 + [RB] and RA in SL.RUNGS14 and RB in SL.RUNGS14
    assert SC.J.SMOKE_STEPS == 3
    for key, kw, (c, N) in SL.SMOKE_RUNS_SL[0]:          # the same commands as S-cheap's own cmd_of gives
        with SL.sl():
            mine = SC.cmd_of(a, H, c, N, max_steps=3, **kw)[0]
        assert _nort(mine) == _nort(SC.cmd_of(a, H, c, N, max_steps=3, **kw)[0]) and "--check-fires" not in mine
    with SL.sl():
        for key, kw, (c, N) in SL.SMOKE_RUNS_SL[1]:
            cmd, env, base = SC.cmd_of(a, H, c, N, max_steps=3, **kw)
            g = lambda k: cmd[cmd.index(k) + 1]          # noqa: E731
            assert g("--max-steps") == "3" and (g("--case"), int(g("--N"))) == (c, N) and g("--exit") == "on"
            arm = kw.get("plain") or kw["aid"]
            assert os.path.abspath(base) == os.path.abspath(os.path.join(H, "smoke", TAGS[arm]))
            if kw.get("plain"):
                assert cmd[2].endswith("hn_inloop.py") and g("--arm") == arm and "--check-fires" not in cmd
            elif arm == "C2":
                assert cmd[2].endswith("j4_sc.py") and g("--stencil") == "A-L1" and "--check-fires" not in cmd
            else:
                assert cmd[2].endswith("j4_sc5.py") and g("--stencil") == "C-5" and "--check-fires" in cmd
    # the stored records of the K1 smoke rungs (synthetic prep csvs), a rung without a record refused
    p1 = os.path.join(root, "s_src", "prep")
    write_prep(p1, RA[0], [(130, "fit", 0.1332), (130, "held", 0.1496), (156, "fit", 0.06)])
    write_prep(p1, RB[0], [(160, "fit", 0.1755), (160, "fit", 0.1943)])
    SC5._PREP.clear()
    ok, recs = SL.smoke_rungs([p1])
    assert ok and sorted(recs) == ["K1", "K1_KHr"]
    assert (recs["K1"]["n_records"], recs["K1"]["n_per_tercile"], recs["K1"]["tercile"]) == (2, [0, 0, 2], 2)
    assert np.allclose(recs["K1"]["c42_range_widened"], [0.1032, 0.1796], atol=1e-12)
    assert np.allclose(recs["K1_KHr"]["c42_range_widened"], [0.1455, 0.2243], atol=1e-12) and recs["K1_KHr"]["tercile"] == 2
    SC5._PREP.clear()
    p2 = os.path.join(root, "s_src2", "prep")
    write_prep(p2, RA[0], [(130, "fit", 0.14)])
    assert SL.smoke_rungs([p2])[0] is False              # KHr_64 N 160 has no stored record there: refused
    SC5._PREP.clear()

    def sm_of(k1, khr, tag):                             # a smoke record as j4_sc.smoke returns it
        runs = [dict(run="hn_ONE_g0.5", case="TGVk0p2_64", N=156, sc=None, dir="x", ok=True, lin_cnt=dict(fires=3, gate_open=4)),
                dict(run="new_ONE_g0.5", case="TGVk0p2_64", N=156, sc=dict(stencil="LADDER", mode="ONE", gate=0.5), dir="x",
                     ok=True, lin_cnt=dict(fires=3)),
                dict(run="HERM", case=RA[0], N=RA[1], sc=None, dir="x", ok=True, lin_cnt=None),
                dict(run="AA1", case=RA[0], N=RA[1], sc=None, dir="x", ok=True, lin_cnt=None),
                dict(run="C2", case=RA[0], N=RA[1], sc=dict(stencil="A-L1", mode="ALT", gate=0.4, exit="on"), dir="x", ok=True,
                     lin_cnt=dict(fires=2))]
        for key, (c, N), log in (("K1", RA, k1), ("K1_KHr", RB, khr)):
            d = os.path.join(root, "c2_%s" % tag, key)
            if log is not None:
                SC5.write_fires(os.path.join(d, "sc5_fires.csv"), log)
            runs.append(dict(run=key, case=c, N=N, dir=d, ok=True, sc=dict(stencil="C-5", mode="ALT", gate=0.4, exit="on"),
                             lin_cnt=dict(fires=len(log or []))))
        return dict(ok=True, runs=runs)
    sm = sm_of([fire(1, 2, 0.14), fire(2, 2, 0.15)], [], "a")
    c2 = SC5.check2(sm, recs)
    assert c2["ok"] and [x["run"] for x in c2["runs"]] == ["K1", "K1_KHr"] and c2["k1_smoke_runs_that_fired"] == 1
    assert c2["runs"][0]["verdict"] == "pass" and c2["runs"][0]["fires_per_tercile"] == [0, 0, 2]
    ln = {x["run"]: x for x in SL.smoke_lines(sm, c2)}
    assert list(ln) == ["hn_ONE_g0.5", "new_ONE_g0.5", "HERM", "AA1", "C2", "K1", "K1_KHr"]
    assert all(x["rule"] == "exit rule ON" for x in ln.values())
    assert (ln["HERM"]["arm"], ln["HERM"]["child"], ln["HERM"]["mode"], ln["HERM"]["fires"]) == ("HERM", "hn_inloop.py", None, None)
    assert (ln["AA1"]["arm"], ln["C2"]["arm"], ln["C2"]["child"], ln["C2"]["stencil"], ln["C2"]["gate"], ln["C2"]["fires"]) == (
        "AA1", "C2", "j4_sc.py", "A-L1", 0.4, 2)
    assert ln["C2"]["check2"].startswith("not applicable") and ln["HERM"]["check2"].startswith("not applicable")
    assert (ln["K1"]["child"], ln["K1"]["mode"], ln["K1"]["gate"], ln["K1"]["fires"], ln["K1"]["fires_per_tercile"],
            ln["K1"]["check2"]) == ("j4_sc5.py", "ALT", 0.4, 2, [0, 0, 2], "pass")
    assert ln["K1_KHr"]["check2"] == "check 2 not exercised on this rung (0 fires)"
    assert (ln["hn_ONE_g0.5"]["arm"], ln["hn_ONE_g0.5"]["mode"], ln["hn_ONE_g0.5"]["gate"]) == ("LIN_ONE_g0.5", "ONE", "0.5")
    assert not SC5.check2(sm_of([fire(1, 1, 0.14)], [], "b"), recs)["ok"]                  # tercile 1 used at c42 0.14
    assert not SC5.check2(sm_of([fire(1, 2, 0.19)], [], "c"), recs)["ok"]                  # c42 outside the rung's range
    assert not SC5.check2(sm_of([], [], "d"), recs)["ok"]                                  # no K1 smoke run fired: stop
    assert SC5.check2(sm_of([], [fire(1, 2, 0.18)], "e"), recs)["ok"]
    print("ok (2) smoke list: wave 1 = S-cheap's two identity pairs (the same entries, the same commands); wave 2 = HERM, "
          "AA1 (hn_inloop.py), C2 (j4_sc.py, A-L1), K1 (j4_sc5.py, C-5, --check-fires) on TGVk0p2_64 N 130 and K1 on KHr_64 "
          "N 160, three steps, under sl/smoke; the K1 smoke rungs' stored records give check 2's range (widened 0.03), a "
          "K1 smoke rung with no record is refused; S-c5's check 2 passes on fires in tercile 2 inside the range, stops on "
          "another tercile, on a c42 outside the range and when no K1 smoke run fired; per smoke run arm, mode, gate, "
          "fires, fires per tercile, the check-2 verdict, exit rule ON")


# ------------------------------------------------------------------------------------------------ (3)
def others_state(a):
    P = SC.plan(a, os.path.join(a.night, "sc"))
    K = SC5.plan5(a, os.path.join(a.night, "sc5"))
    return [[p[0] for p in P], [(p[1], p[2], p[3], _nort(p[4]), p[6]) for p in P], [p[0] for p in K],
            [(p[1], p[2], p[3], _nort(p[4]), p[6]) for p in K], [[k for k, _, _ in w] for w in SC.SMOKE_RUNS],
            [x[:5] for x in SC.ARMS], list(SC.ARM), SC.STENCILS, [[k for k, _, _ in w] for w in SC5.SMOKE_RUNS5],
            [x[:5] for x in SC5.ARMS5], SC5.STENCILS5]


def test_unchanged(root):
    a = ns(os.path.join(root, "night"))
    H = os.path.join(a.night, "sl")
    st0, s0 = sc_state(), others_state(a)
    assert len(s0[0]) == 121 and len(s0[2]) == 56 and s0[6] == ["C1", "C5", "C2", "C3", "C4"] and s0[7] == ("A-L1", "LIN5")
    assert SL._SC_CMD_OF is SC.cmd_of and SL._SC_FIRE_PRICE is SC.fire_price and SC5._SC_CMD_OF is SC.cmd_of
    assert len(SL.plan14(a, H)) == 56
    with SL.sl():
        assert SC.ARMS is SL.ARMS_SL and list(SC.ARM)[-2:] == ["K1", "K2"] and SC.cmd_of is SL.cmd_of_sl
        assert SC.plan is SL.plan_sl and SC.STENCILS == ("A-L1", "C-5") and SC.SMOKE_RUNS is SL.SMOKE_RUNS_SL
        assert SC.fire_price is SL.fire_price_sl and SC.sg_root is SL.root_sl and SC.sg_root(a, H, "C2") == H == SC.sg_root(a, H, "K1")
        assert len(SC.plan(a, H)) == 56
    assert all(x is y for x, y in zip(sc_state(), st0))
    try:
        with SL.sl():
            assert SC.plan is SL.plan_sl
            raise ValueError("x")
    except ValueError:
        pass
    assert all(x is y for x, y in zip(sc_state(), st0)) and others_state(a) == s0
    assert "K1" not in SC.ARM and "K1" not in SC.ARM_SG and SC.ARM["C2"][5] is SC.RUNGS28
    print("ok (3) S-cheap and S-c5 unchanged after importing j4_sl and running its plan and its swap: ARMS, ARM, cmd_of, "
          "plan, STENCILS, SMOKE_RUNS, fire_price, sg_root are the same objects as before (also after an exception inside "
          "the swap); S-cheap's 121 run ids and commands and S-c5's 56 are the same; inside the swap they are this job's")


# ------------------------------------------------------------------------------------------------ pricing stubs
class FakeP(object):
    """a pricer with hl_v2price.WPPrice's surface: P(counts), net_price, fits, ag, WR"""
    net_price = 0.3
    PR = dict(axpy=0.01, scale=0.005, norm=0.0)

    def __init__(self, fits=None):
        wp = os.path.join(HI.S5, "nn2_inloop1", "wp16")
        if wp not in sys.path:
            sys.path.insert(0, wp)
        import wp_report as WR
        self.WR, self.ag = WR, {}
        self.fits = fits if fits is not None else {("hermes_r", 130): dict(joint=dict(a=1.0), table="main"),
                                                   ("hermes_c", 130): dict(joint=dict(a=1.0), table="main")}

    def __call__(self, counts):
        return sum(n * self.PR[k[1].split("[")[0]] for k, n in counts.items())


def with_stubs(fn, price_row=None, fits=None, raising=False):
    p0, r0 = J8.price8, SX.price_row

    def price8(hl, case, N=None, run_dir=None, wp_out=None):
        if raising:
            raise OSError("no staged table on this machine")
        return FakeP(fits)
    try:
        J8.price8 = price8
        if price_row is not None:
            SX.price_row = price_row
        SL._FIT.clear()
        return fn()
    finally:
        J8.price8, SX.price_row = p0, r0
        SL._FIT.clear()


OPS_AL1 = 351 * 0.01 + 10 * 0.005                        # A-L1's charge at FakeP's prices
OPS_C5 = 358 * 0.01 + 10 * 0.005                         # C-5's (7 more axpy: the CFL), the norm priced 0
PT_AL1, PT_C5 = 0.7 * 0.3 + 0.01, 1.3 * 0.3 + 0.01       # ratio x N2 price + 1 axpy


def write_timing(H):
    wjson(os.path.join(H, "done", "sc_timing.json"), dict(ratio_to_N2={"A-L1": 0.7, "LIN5": 2.0, "N2": 1.0},
                                                           seconds={"A-L1": 0.0005, "N2": 0.0007}))
    wjson(os.path.join(H, "done", "sc5_timing.json"), dict(ratio_to_N2={"C-5": 1.3, "C-3": 1.2, "A-L1": 0.714, "N2": 1.0},
                                                            seconds={"C-5": 0.001, "N2": 0.0007}))


def write_variants(d, stencil):
    v = dict(stencil=stencil, exit="on", mode="ALT", gate=0.4,
             charge_per_fire=(SC.charge_of(7) if stencil == "A-L1" else SC5.charge5(7, True)))
    wjson(os.path.join(d, "sc_variant.json"), v)
    if stencil == "C-5":
        wjson(os.path.join(d, "sc5_variant.json"), v)


# ------------------------------------------------------------------------------------------------ (4)
def test_fire_price(root):
    H = os.path.join(root, "night_p", "sl")
    d1, d5 = os.path.join(root, "p_c2"), os.path.join(root, "p_k1")
    write_variants(d1, "A-L1")
    write_variants(d5, "C-5")
    write_timing(H)

    def price(st, d):
        with SL.sl():
            return SC.fire_price(dict(C_ops=100.0, fires=4, nof=None), H, RA[0], RA[1], d, st)

    def run():
        x, y = price("A-L1", d1), price("C-5", d5)
        assert abs(x["price_fire_ops"] - OPS_AL1) < 1e-12 and abs(x["price_fire_measured"] - PT_AL1) < 1e-12
        assert abs(x["C"] - (100.0 - 4 * OPS_AL1 + 4 * PT_AL1)) < 1e-9 and x["ratio_map_over_N2"] == 0.7 and x["t_map_ms"] == 0.5
        assert abs(y["price_fire_ops"] - OPS_C5) < 1e-12 and abs(y["price_fire_measured"] - PT_C5) < 1e-12
        assert abs(y["C"] - (100.0 - 4 * OPS_C5 + 4 * PT_C5)) < 1e-9 and y["ratio_map_over_N2"] == 1.3 and y["t_map_ms"] == 1.0
        assert x["n2_price"] == y["n2_price"] == 0.3
        with SL.sl():
            z = SC.fire_price(dict(C_ops=100.0, fires=0, nof=None), H, RA[0], RA[1], d1, "A-L1")
            u = SC.fire_price(dict(C_ops=100.0, fires=1, nof=None), H, RA[0], RA[1], d1, "LIN5")
        assert z["C"] == z["C_without_fire"] == 100.0 and "price_fire_measured" not in z
        assert u["C"] is None and "no fire price for stencil 'LIN5'" in u["nof"]
        sm = dict(runs=[dict(run="hn_ONE_g0.5", case="TGVk0p2_64", N=156, C=50.0, sc=None, dir="x"),
                        dict(run="new_ONE_g0.5", case="TGVk0p2_64", N=156, C=50.0, sc=dict(stencil="LADDER"), dir="x"),
                        dict(run="HERM", case=RA[0], N=RA[1], C=60.0, sc=None, dir="x"),
                        dict(run="C2", case=RA[0], N=RA[1], C=50.0, sc=dict(stencil="A-L1"), dir=d1),
                        dict(run="K1", case=RA[0], N=RA[1], C=51.0, sc=dict(stencil="C-5"), dir=d5),
                        dict(run="K1_KHr", case=RB[0], N=RB[1], C=52.0, sc=dict(stencil="C-5"), dir=d5)])
        a = ns(os.path.dirname(H))
        assert SL.price_check_sl(a, H, sm) is True
        pc = SC.J.rjson(os.path.join(H, "done", "sc_price_check.json"))
        assert [(r["run"], r["stencil"]) for r in pc["rows"]] == [("C2", "A-L1"), ("K1", "C-5"), ("K1_KHr", "C-5")]
        assert abs(pc["rows"][0]["price_fire_measured"] - PT_AL1) < 1e-12 and abs(pc["rows"][1]["price_fire_measured"] - PT_C5) < 1e-12
        assert SL.price_check_sl(a, H, dict(runs=sm["runs"][:4])) is False       # no K1 smoke run priced: stop
        tr = SL.timing_record(H)
        assert tr["ok"] and (tr["ratio_C2_AL1_over_N2"], tr["ratio_K1_C5_over_N2"], tr["ratio_AL1_over_N2_in_sc5_timing"]) == (
            0.7, 1.3, 0.714) and abs(tr["AL1_ratio_rel_diff_between_the_two_files"] - 0.02) < 1e-12
        # each stencil reads ITS OWN timing file
        os.remove(os.path.join(H, "done", "sc5_timing.json"))
        assert price("A-L1", d1)["C"] is not None and price("C-5", d5)["C"] is None and not SL.timing_record(H)["ok"]
        write_timing(H)
        os.remove(os.path.join(H, "done", "sc_timing.json"))
        assert price("A-L1", d1)["C"] is None and abs(price("C-5", d5)["price_fire_measured"] - PT_C5) < 1e-12
        assert not SL.timing_record(H)["ok"]
    with_stubs(run)
    assert SC.fire_price is SL._SC_FIRE_PRICE
    print("ok (4) fire price by stencil (synthetic timing files, synthetic pricer): an A-L1 row is priced by S-cheap's "
          "fire_price with the A-L1 ratio of done/sc_timing.json (0.7) and A-L1's charge (351 axpy, 10 scale, 1 norm); a "
          "C-5 row by S-c5's fire_price5 with the C-5 ratio of done/sc5_timing.json (1.3) and its charge with the CFL (358 "
          "axpy); each fails alone when its own file is absent; another stencil is refused; the price check needs both "
          "stencils priced on the smoke runs; the timing record holds both A-L1 ratios (0.7 used, 0.714 beside)")


# ------------------------------------------------------------------------------------------------ (5)
def test_rules(root):
    def mk(name, chk, csv_):
        d = os.path.join(root, "r_%s" % name)
        os.makedirs(d)
        if chk is not None:
            open(os.path.join(d, "solves_k_check.json"), "w").write(chk)
        if csv_:
            open(os.path.join(d, "solves_k.csv"), "w").write("g,k\nr,3\n")
        return d
    PS, KB = "wp C_v2 per solve", "wp C_v2_kbar (fallback: record failed)"
    assert (SL.COST_PER_SOLVE, SL.COST_KBAR) == (PS, KB)
    src = open(os.path.join(HI.S5, "hermlocked", "hl_price10kb.py")).read()
    assert '"%s"' % PS in src and '"%s"' % KB in src       # the exact strings of sweep10's pricing
    assert SL.cost_rule_of(mk("ok", '{"ok": true}', True)) == (PS, 1)
    assert SL.cost_rule_of(mk("nocsv", '{"ok": true}', False)) == (KB, 0)
    assert SL.cost_rule_of(mk("failed", '{"ok": false, "why": "x"}', True)) == (KB, 0)
    assert SL.cost_rule_of(mk("nojson", None, True)) == (KB, 0)
    assert SL.cost_rule_of(mk("badjson", "{not json", True)) == (KB, 0)
    assert SL.cost_rule_of(None) == (None, None)

    def fits_run():
        own = SL.fit_rule_of(RA[0], 130)
        near = SL.fit_rule_of(RA[0], 123)
        assert own == ("r (hermes_r, joint): per-rung fit (own N) [N_fit 130]; c (hermes_c, joint): per-rung fit (own N) "
                       "[N_fit 130]"), own
        assert near.startswith("r (hermes_r, joint): nearest measured dt (N 130; per-rung fit of N 123 not measured) [N_fit 130]"), near
        return own, near
    with_stubs(fits_run)
    assert with_stubs(lambda: SL.fit_rule_of(RA[0], 130), fits={}) == ("r (hermes_r, joint): no fit [N_fit None]; c (hermes_c, "
                                                                     "joint): no fit [N_fit None]")
    x = with_stubs(lambda: SL.fit_rule_of(RA[0], 130), raising=True)
    assert x == "not available: OSError: no staged table on this machine", x
    print("ok (5) recorded rules: cost_rule = '%s' / solve_record_passes 1 only when solves_k_check.json has ok true AND "
          "solves_k.csv exists, else '%s' / 0 (missing or unreadable json, ok false, no csv); the two strings are those of "
          "hl_price10kb.py; fit_rule from wp_report.choose_fit per solve family: own-N fit, nearest measured dt (N_fit "
          "named), no fit; a pricer that raises is written in the cell, no stop" % (PS, KB))


# ------------------------------------------------------------------------------------------------ (6)
def fake_run(night, sub, tag, case, N):
    import hl_driver as D
    d = D.run_folder(os.path.join(night, sub, "runs", tag, "a1_0_1"), HI.ARM, case, N)
    os.makedirs(os.path.join(d, "hl_records"), exist_ok=True)
    open(os.path.join(d, "hl_records", "runs.csv"), "w").write("x\n")
    return d


SYN = {  # (arm id, rung): the scalars of j4_sx.price_row's row
    ("HERM", RA): dict(C_ops=1000.0, eps=2e-8, steps=127, full_steps_accepted=1, steps_fell_back=126, passes_total=900,
                       passes_accepted_full=7, passes_pieces=700, fires=0, rejected_after_fire=0),
    ("AA1", RA): dict(C_ops=800.0, eps=1e-8, steps=127, full_steps_accepted=20, steps_fell_back=107, passes_total=700,
                      passes_accepted_full=100, passes_pieces=500, fires=0, rejected_after_fire=0),
    ("C2", RA): dict(C_ops=500.0, eps=4e-8, steps=2, full_steps_accepted=1, steps_fell_back=1, passes_total=9,
                     passes_accepted_full=4, passes_pieces=3, fires=3, rejected_after_fire=1),
    ("K1", RA): dict(C_ops=600.0, eps=3e-8, steps=2, full_steps_accepted=0, steps_fell_back=2, passes_total=12,
                     passes_accepted_full=0, passes_pieces=8, fires=2, rejected_after_fire=2),
    ("HERM", RB): dict(C_ops=3000.0, eps=5e-7, steps=157, full_steps_accepted=0, steps_fell_back=157, passes_total=1500,
                       passes_accepted_full=0, passes_pieces=1100, fires=0, rejected_after_fire=0)}
SYN_PASSES = [(0, 0, "full", 0, 0, "", ""), (0, 0, "full", 2, 1, "", ""), (0, 0, "full", 3, 0, "stop", ""),
              (1, 0, "full", 2, 1, "", ""), (1, 0, "full", 4, 1, "reject", "pass_budget")]


def fake_price_row(H, arm, case, N, d, label):
    """j4_sx.price_row's row from SYN (the arm id from the run folder's tag); the real j4_sx.fire_price after it"""
    row = dict(label=label, arm=arm, exit="on", rule="exit rule ON", case=case, N=N, run=d,
               gate=(arm.split("_g")[-1] if arm.startswith("LIN_") else ""))
    aid = next((k for k, t in TAGS.items() if d and (os.sep + t + os.sep) in d), None)
    s = SYN.get((aid, (case, N)))
    if s is None or not os.path.exists(os.path.join(d, "hl_records", "runs.csv")):
        return dict(row, ok=False, status="no records")
    row.update(s, ok=True, nof=None, fires_per_step=s["fires"] / float(s["steps"]), pps_with_start=s["passes_total"] / float(s["steps"]),
               ppafs=(s["passes_accepted_full"] / float(s["full_steps_accepted"]) if s["full_steps_accepted"] else None))
    return SX.fire_price(row, H, case, N, d, s["fires"])


def test_tables(root):
    night = os.path.join(root, "night_t")
    H = os.path.join(night, "sl")
    dirs = {}
    for (aid, (c, N)) in SYN:
        d = dirs[(aid, c, N)] = fake_run(night, "sl", TAGS[aid], c, N)
        wcsv(os.path.join(d, "hl_records_v2", "runs.csv"), [dict(C=SYN[(aid, (c, N))]["C_ops"], C_pieces=11.5, C_rejected_attempts=7.25)])
    wjson(os.path.join(dirs[("HERM",) + RA], "solves_k_check.json"), dict(ok=True))
    open(os.path.join(dirs[("HERM",) + RA], "solves_k.csv"), "w").write("g,k\nr,3\n")
    wjson(os.path.join(dirs[("C2",) + RA], "solves_k_check.json"), dict(ok=False))
    write_variants(dirs[("C2",) + RA], "A-L1")
    write_variants(dirs[("K1",) + RA], "C-5")
    wcsv(os.path.join(dirs[("C2",) + RA], "passes.csv"), [dict(step=s, solve=v, kind=kind, k=k, net_on=on, act=act, reject=rj)
                                                          for s, v, kind, k, on, act, rj in SYN_PASSES])
    SC5.write_fires(os.path.join(dirs[("K1",) + RA], "sc5_fires.csv"), [fire(1, 2, 0.14), fire(2, 2, 0.15)])
    write_timing(H)
    prep = os.path.join(root, "t_src", "prep")
    write_prep(prep, RA[0], [(130, "fit", 0.1332), (130, "held", 0.1496)])
    wjson(os.path.join(night, "af", "cf2", "report", "cf2_info.json"), dict(sources=["%s=first" % os.path.dirname(prep)], data="-"))
    os.makedirs(os.path.join(night, "lin"))
    sw = os.path.join(root, "sweep10.csv")
    wcsv(sw, [dict(arm="herm_lock6", case=RA[0], N=130, cost_rule="wp C_v2 per solve", C=1000.0, err_rel_l2=2e-8),
              dict(arm="herm_lock6", case=RB[0], N=160, cost_rule="wp C_v2 per solve", C=3000.5, err_rel_l2=5e-7)])
    SC5._PREP.clear()
    st0 = sc_state()
    before = {s: tree_of(os.path.join(night, s)) for s in ("af", "lin")}
    rc = with_stubs(lambda: SL.main(["tables", "--night", night, "--sweep10", sw]), price_row=fake_price_row)
    assert rc == 5                                       # 51 of the 56 runs do not exist: failed rows, no crash
    assert all(x is y for x, y in zip(sc_state(), st0)) and {s: tree_of(os.path.join(night, s)) for s in before} == before
    assert sorted(os.listdir(night)) == ["af", "lin", "sl"]
    rep = os.path.join(H, "report")
    assert sorted(os.listdir(rep)) == ["sl_by_arm.csv", "sl_consistency.csv", "sl_fire_counts.csv", "sl_status.json",
                                       "sl_table_A.csv", "sl_tercile_counts.csv"]
    rows = HI._rcsv(os.path.join(rep, "sl_table_A.csv"))
    assert len(rows) == 56 and list(rows[0])[:len(SL.FIRST_COLS)] == list(SL.FIRST_COLS)
    assert SL.FIRST_COLS[:12] == ("label", "case", "N", "arm", "arm_id", "stencil", "mode", "gate", "exit", "rule", "ok", "status")
    assert all(r["rule"] == "exit rule ON" and r["exit"] == "on" and r["label"] == "S-large" for r in rows)
    assert [r["arm_id"] for r in rows] == ["HERM", "AA1", "C2", "K1"] * 14
    assert [(r["case"], int(r["N"])) for r in rows[0::4]] == SL.RUNGS14
    f = lambda r, k: float(r[k])                         # noqa: E731
    i = 4 * SL.RUNGS14.index(RA)
    herm, aa1, c2, k1 = rows[i:i + 4]
    assert (herm["arm"], aa1["arm"], c2["arm"], k1["arm"]) == ("HERM (plain, lock6)", "AA1 (Anderson depth 1)",
                                                               "C2 A-L1 ALT gate 0.4", "K1 C-5 ALT gate 0.4")
    assert (c2["stencil"], c2["mode"], c2["gate"], k1["stencil"], k1["mode"], k1["gate"], herm["stencil"], herm["gate"]) == (
        "A-L1", "ALT", "0.4", "C-5", "ALT", "0.4", "", "")
    assert all(r["ok"] == "True" for r in (herm, aa1, c2, k1))
    assert f(herm, "C") == 1000.0 == f(herm, "C_ops") and herm["r_C"] == "" and herm["C_AA1"] == "" and herm["fires"] == "0"
    assert f(aa1, "C") == 800.0 and f(aa1, "r_C") == 0.8 and f(aa1, "C_HERM") == 1000.0 and f(aa1, "r_eps") == 0.5
    assert aa1["r_C_vs_AA1"] == "" and aa1["r_eps_vs_AA1"] == ""
    C2 = 500.0 - 3 * OPS_AL1 + 3 * PT_AL1
    assert abs(f(c2, "C") - C2) < 1e-6 and abs(f(c2, "C_without_fire") - (500.0 - 3 * OPS_AL1)) < 1e-6 and f(c2, "C_ops") == 500.0
    assert abs(f(c2, "r_C") - C2 / 1000.0) < 1e-9 and abs(f(c2, "r_C_vs_AA1") - C2 / 800.0) < 1e-9 and f(c2, "C_AA1") == 800.0
    assert abs(f(c2, "r_C_without_fire_vs_AA1") - (500.0 - 3 * OPS_AL1) / 800.0) < 1e-9
    assert f(c2, "r_eps") == 2.0 and f(c2, "eps_AA1") == 1e-8 and f(c2, "r_eps_vs_AA1") == 4.0
    assert abs(f(c2, "price_fire_measured") - PT_AL1) < 1e-9 and f(c2, "ratio_map_over_N2") == 0.7
    assert (c2["full_steps_accepted"], c2["steps_fell_back"], c2["steps"], c2["fires"], c2["rejected_after_fire"]) == ("1", "1", "2", "3", "1")
    assert f(c2, "ppafs") == 4.0 and f(c2, "fires_per_step") == 1.5 and f(c2, "pps_with_start") == 4.5 and c2["status"] == ""
    K1 = 600.0 - 2 * OPS_C5 + 2 * PT_C5
    assert abs(f(k1, "C") - K1) < 1e-6 and abs(f(k1, "r_C") - K1 / 1000.0) < 1e-9 and abs(f(k1, "r_C_vs_AA1") - K1 / 800.0) < 1e-9
    assert abs(f(k1, "price_fire_measured") - PT_C5) < 1e-9 and f(k1, "ratio_map_over_N2") == 1.3 and f(k1, "r_eps_vs_AA1") == 3.0
    assert k1["ppafs"] == "" and k1["status"] == "no accepted full step" and k1["full_steps_accepted"] == "0"
    assert f(herm, "ppafs") == 7.0 and herm["status"] == ""
    hb = rows[4 * SL.RUNGS14.index(RB)]
    assert hb["ok"] == "True" and hb["ppafs"] == "" and hb["status"] == "no accepted full step" and hb["steps_fell_back"] == "157"
    assert (herm["cost_rule"], herm["solve_record_passes"]) == ("wp C_v2 per solve", "1")
    assert (c2["cost_rule"], c2["solve_record_passes"]) == ("wp C_v2_kbar (fallback: record failed)", "0")
    assert (aa1["cost_rule"], aa1["solve_record_passes"]) == ("wp C_v2_kbar (fallback: record failed)", "0")
    assert herm["fit_rule"].startswith("r (hermes_r, joint): per-rung fit (own N) [N_fit 130]")
    assert "nearest measured dt (N 130" in hb["fit_rule"]
    assert f(c2, "C_pieces") == 11.5 and f(k1, "C_rejected_attempts") == 7.25 and f(herm, "C_pieces") == 11.5
    assert "done/sc_timing.json" in c2["note"] and "done/sc5_timing.json" in k1["note"]
    miss = [r for r in rows if r["status"] == "no records"]
    assert len(miss) == 51 and all(r["ok"] == "False" and r["cost_rule"] == "" for r in miss)
    assert rows[4 * SL.RUNGS14.index(RB) + 3]["arm"] == "K1 C-5 ALT gate 0.4"
    # table 2: the fire counts of C2 and K1 per rung
    fc = HI._rcsv(os.path.join(rep, "sl_fire_counts.csv"))
    assert len(fc) == 28 and [r["arm_id"] for r in fc] == ["C2", "K1"] * 14 and all(r["rule"] == "exit rule ON" for r in fc)
    x = {r["arm_id"]: r for r in fc if (r["case"], r["N"]) == (RA[0], str(RA[1]))}
    assert (x["C2"]["attempts_total"], x["C2"]["attempts_f1"], x["C2"]["attempts_f2"], x["C2"]["rejected_f2"], x["C2"]["fires_full"],
            x["C2"]["rejected_f1plus"], x["C2"]["fc_ok"]) == ("2", "1", "1", "1", "3", "1", "True")
    assert x["C2"]["source"] == os.path.join(dirs[("C2",) + RA], "passes.csv") and x["K1"]["fc_status"] == "no passes.csv"
    assert x["K1"]["source"].startswith(os.path.join(H, "runs", TAGS["K1"]))
    # table 3: the fires per tercile of every K1 run
    tc = HI._rcsv(os.path.join(rep, "sl_tercile_counts.csv"))
    assert len(tc) == 14 and list(tc[0]) == list(SC5.TC_COLS) and all(r["arm_id"] == "K1" for r in tc)
    t = [r for r in tc if (r["case"], r["N"]) == (RA[0], str(RA[1]))][0]
    assert (t["fires_total"], t["fires_t0"], t["fires_t1"], t["fires_t2"], t["records_n"], t["records_t2"], t["records_tercile"],
            t["fires_in_a_tercile_without_records"]) == ("2", "0", "0", "2", "2", "2", "2", "0")
    assert t["source"] == os.path.join(dirs[("K1",) + RA], "sc5_fires.csv")
    # table 5: the footnote aggregate
    ba = HI._rcsv(os.path.join(rep, "sl_by_arm.csv"))
    assert [(r["arm_id"], r["rungs"], r["rungs_ok"]) for r in ba] == [("HERM", "14", "2"), ("AA1", "14", "1"), ("C2", "14", "1"),
                                                                     ("K1", "14", "1")]
    assert all(r["note"].startswith("FOOTNOTE aggregate only") and r["rule"] == "exit rule ON" for r in ba)
    assert float(ba[0]["sum_C"]) == 4000.0 and float(ba[0]["sum_steps_fell_back"]) == 283.0 and float(ba[2]["sum_fires"]) == 3.0
    # table 4: consistency (record only)
    cons = HI._rcsv(os.path.join(rep, "sl_consistency.csv"))
    assert list(cons[0]) == list(SL.CONS_COLS) and all(r["rule"] == "exit rule ON" for r in cons)
    k = lambda ch, c, N, q, arm="HERM": [r for r in cons if r["check"].startswith(ch) and (r["case"], r["N"], r["quantity"],   # noqa: E731
                                                                                         r["arm_id"]) == (c, str(N), q, arm)][0]
    assert k("4a", RA[0], 130, "C")["ok"] == "True" and float(k("4a", RA[0], 130, "C")["rel_dev"]) == 0.0
    assert "DIFFERS from the spec's constant 25735.529700986976" in k("4a", RA[0], 130, "C")["status"]
    assert k("4a", RA[0], 130, "err_rel_l2")["ok"] == "True" and k("4a", RA[0], 130, "cost_rule")["ok"] == "True"
    assert k("4a", RB[0], 160, "C")["ok"] == "False" and abs(float(k("4a", RB[0], 160, "C")["rel_dev"]) - 0.5 / 3000.5) < 1e-9
    assert k("4a", RB[0], 160, "cost_rule")["ok"] == "False"                              # this job's HERM there: no solve record
    assert k("4a", "TGVk0p252_64", 130, "C")["status"].startswith("not available: no herm_lock6 row")
    assert [k("4b", RA[0], 130, q)["ok"] for q in ("steps", "full_steps_accepted", "steps_fell_back")] == ["True"] * 3
    assert [k("4b", RB[0], 160, q)["this_job"] for q in ("steps", "full_steps_accepted", "steps_fell_back")] == ["157", "0", "157"]
    assert k("4b", "KHr_64", 181, "steps")["ok"] == "" and k("4b", "KHr_64", 181, "steps")["reference"] == "178"
    idq = "steps == full_steps_accepted + steps_fell_back"
    assert k("4c", RA[0], 130, idq)["ok"] == "True" and k("4c", RA[0], 130, idq, "K1")["ok"] == "True"
    assert k("4c", RA[0], 130, "fires == 0")["ok"] == "True" and k("4c", RA[0], 130, "fires == 0", "AA1")["ok"] == "True"
    assert k("4c", RA[0], 130, "C == C_without_fire + fires x price_fire_measured", "C2")["ok"] == "True"
    assert k("4c fire", RA[0], 130, "fc_ok", "C2")["ok"] == "True" and k("4c fire", RA[0], 130, "fc_ok", "K1")["ok"] == "False"
    st = SC.J.rjson(os.path.join(rep, "sl_status.json"))
    assert len(st["failed"]) == 51 and st["runs"] == 56 and st["rule"].startswith("exit rule ON")
    assert sorted(st["arms"]) == ["AA1", "C2", "HERM", "K1"] and st["arms"]["K1"] == "K1 C-5 ALT gate 0.4"
    assert len(st["consistency_failed"]) == 3 and any("fc_ok" in x for x in st["consistency_failed"])
    assert sum("4a" in x for x in st["consistency_failed"]) == 2 and st["consistency_note"].startswith("record only")
    assert st["sweep10"]["sha256"] == SC.sha256(sw) and st["sweep10"]["present"] and st["sweep10"]["rows_herm_lock6"] == 2
    assert st["census"]["laptop_copy_sha256"] == SL.CENSUS_SRC["laptop_copy_sha256"] and st["census"]["constants"]["KHr_64 N 181"] == [178, 1, 177]
    assert st["note_tercile"] == SL.NOTE_TERCILE and "tercile 2" in st["note_tercile"] and "held out" in st["note_tercile"]
    assert st["timing"]["ratio_C2_AL1_over_N2"] == 0.7 and st["timing"]["ratio_AL1_over_N2_in_sc5_timing"] == 0.714
    assert st["timing"]["sc5_timing_json"]["ratio_to_N2"]["C-5"] == 1.3 and st["cf2_info"]["sha256"]
    assert len(st["tercile_rows_without_fire_log"]) == 13 and "cost_rule" in st["columns"] and "fit_rule" in st["columns"]
    assert not os.path.exists(os.path.join(H, "done", "DONE"))
    # sweep10's file absent, CF2's record absent: said in the rows, never a crash
    os.remove(os.path.join(night, "af", "cf2", "report", "cf2_info.json"))
    SC5._PREP.clear()
    rc = with_stubs(lambda: SL.main(["tables", "--night", night, "--sub", "sl_b", "--sweep10", os.path.join(root, "absent.csv")]),
                    price_row=fake_price_row)
    assert rc == 5
    cons = HI._rcsv(os.path.join(night, "sl_b", "report", "sl_consistency.csv"))
    a4 = [r for r in cons if r["check"].startswith("4a")]
    assert len(a4) == 3 and all(r["status"].startswith("not available: sweep10's file is absent") and r["ok"] == "" for r in a4)
    assert sorted(float(r["reference"]) for r in a4) == sorted(SL.SWEEP10_EXPECT.values())
    tc = HI._rcsv(os.path.join(night, "sl_b", "report", "sl_tercile_counts.csv"))
    assert all("no record of CF2's sources" in r["status"] for r in tc)
    assert SC.J.rjson(os.path.join(night, "sl_b", "report", "sl_status.json"))["sweep10"]["present"] is False
    SC5._PREP.clear()
    print("ok (6) 'tables' on a synthetic night (price functions stubbed): sl_table_A.csv 56 rows, per rung HERM, AA1, C2, "
          "K1, label S-large, 'exit rule ON' on every row, the first columns in the order of the spec; C2 priced with the "
          "A-L1 ratio and K1 with the C-5 ratio; r_C (to HERM), r_C_vs_AA1, r_C_without_fire_vs_AA1, r_eps, r_eps_vs_AA1 "
          "formed (AA1 row: ratios to HERM only; HERM row: none); ppafs empty with status 'no accepted full step' when 0 "
          "accepted (K1 TGVk0p2_64 N 130, HERM KHr_64 N 160); cost_rule / solve_record_passes / fit_rule / C_pieces / "
          "C_rejected_attempts per row; sl_fire_counts.csv 28 rows (C2, K1 per rung); sl_tercile_counts.csv 14 rows; "
          "sl_by_arm.csv with the footnote note; sl_consistency.csv and sl_status.json written; 51 absent runs = failed "
          "rows, rc 5, no DONE; a missing sweep10 file / CF2 record named, no crash; nothing written outside sl/")


# ------------------------------------------------------------------------------------------------ (7)
def test_consistency(root):
    hrow = lambda c, N, C, eps=1e-8, **kw: dict(dict(ok=True, C=C, eps=eps, cost_rule=SL.COST_PER_SOLVE, steps=SL.CENSUS[(c, N)][0],   # noqa: E731
                                                     full_steps_accepted=SL.CENSUS[(c, N)][1], steps_fell_back=SL.CENSUS[(c, N)][2]), **kw)
    E = SL.SWEEP10_EXPECT
    assert E == {("TGVk0p2_64", 130): 25735.529700986976, ("TGVk0p252_64", 130): 28043.144972998794,
                 ("KHk0p0336_64", 160): 45593.759836869795} and SL.SWEEP10_TOL == 1e-9 and HI.ARM == "herm_lock6"
    assert SL.SWEEP10.endswith("/hermlocked3d/sweep10/price10_fallback_kbar/runs10_fallback_kbar.csv")
    sw = os.path.join(root, "sweep10_c.csv")
    wcsv(sw, [dict(arm="herm_lock6", case=c, N=N, cost_rule=SL.COST_PER_SOLVE, C=C, err_rel_l2=1e-8) for (c, N), C in E.items()]
         + [dict(arm="hermes_lock6", case="TGVk0p2_64", N=130, cost_rule=SL.COST_PER_SOLVE, C=1.0, err_rel_l2=1.0),
            dict(arm="herm_lock6", case="TGVk0p2_64", N=116, cost_rule=SL.COST_PER_SOLVE, C=2.0, err_rel_l2=1.0),
            dict(arm="herm_lock6", case="KHr_64", N=160, cost_rule=SL.COST_KBAR, C=3.0, err_rel_l2="")])
    herm = {("TGVk0p2_64", 130): hrow("TGVk0p2_64", 130, E[("TGVk0p2_64", 130)]),
            ("TGVk0p252_64", 130): hrow("TGVk0p252_64", 130, E[("TGVk0p252_64", 130)] * (1 + 1e-6), eps=1.1e-8),
            ("KHk0p0336_64", 160): dict(ok=False, status="no records"),
            ("KHr_64", 160): hrow("KHr_64", 160, 3.0)}
    rows, src = SL.sweep10_rows(sw, herm)
    assert src["present"] and src["sha256"] == SC.sha256(sw) and src["rows_herm_lock6"] == 5
    assert len(rows) == 12 and {(r["case"], r["N"]) for r in rows} == set(E) | {("KHr_64", 160)}       # N 116 and the other arm: not read
    g = lambda c, N, q: [r for r in rows if (r["case"], r["N"], r["quantity"]) == (c, N, q)][0]       # noqa: E731
    x = g("TGVk0p2_64", 130, "C")
    assert x["ok"] is True and x["rel_dev"] == 0.0 and x["this_job"] == x["reference"] == "25735.529700986976"
    assert x["status"] == "sweep10's C equals the spec's constant 25735.529700986976"
    assert g("TGVk0p2_64", 130, "err_rel_l2")["ok"] is True and g("TGVk0p2_64", 130, "cost_rule")["ok"] is True
    y = g("TGVk0p252_64", 130, "C")
    assert y["ok"] is False and abs(y["rel_dev"] - 1e-6) < 1e-12 and g("TGVk0p252_64", 130, "err_rel_l2")["ok"] is False
    z = g("KHk0p0336_64", 160, "C")
    assert z["ok"] is None and z["status"].startswith("not available: no priced HERM row of this job")
    assert g("KHk0p0336_64", 160, "cost_rule")["ok"] is None
    w = g("KHr_64", 160, "err_rel_l2")
    assert w["ok"] is None and "no number in sweep10's row" in w["status"] and g("KHr_64", 160, "cost_rule")["ok"] is False
    rows, src = SL.sweep10_rows(os.path.join(root, "nowhere.csv"), herm)
    assert not src["present"] and len(rows) == 3 and all(r["ok"] is None and "absent" in r["status"] for r in rows)
    # the census: constants, a matching and a deviating HERM row
    full = {k: hrow(k[0], k[1], 1.0) for k in SL.RUNGS14}
    cr = SL.census_rows(full)
    assert len(cr) == 42 and all(r["ok"] is True for r in cr) and set(SL.CENSUS) == set(SL.RUNGS14)
    full[("KHr_64", 181)] = hrow("KHr_64", 181, 1.0, full_steps_accepted=2, steps_fell_back=176)
    full[("KHr_64", 170)] = dict(ok=False)
    cr = SL.census_rows(full)
    bad = [(r["case"], r["N"], r["quantity"], r["this_job"], r["reference"]) for r in cr if r["ok"] is False]
    assert bad == [("KHr_64", 181, "full_steps_accepted", 2, 1), ("KHr_64", 181, "steps_fell_back", 176, 177)]
    assert sum(1 for r in cr if r["ok"] is None) == 3
    assert all(s == a + r for s, a, r in SL.CENSUS.values())
    # the row identities
    base = dict(case=RA[0], N=RA[1], ok=True, run="d")
    rows = [dict(base, arm_id="HERM", steps=127, full_steps_accepted=1, steps_fell_back=126, fires=0),
            dict(base, arm_id="AA1", steps=127, full_steps_accepted=2, steps_fell_back=126, fires=1),
            dict(base, arm_id="C2", steps=10, full_steps_accepted=9, steps_fell_back=1, fires=4, C=104.0, C_without_fire=100.0,
                 price_fire_measured=1.0),
            dict(base, arm_id="K1", steps=10, full_steps_accepted=9, steps_fell_back=1, fires=4, C=105.0, C_without_fire=100.0,
                 price_fire_measured=1.0),
            dict(case=RB[0], N=RB[1], arm_id="K1", ok=False, status="no records")]
    fc = [dict(arm_id="C2", case=RA[0], N=RA[1], fc_ok=True, fc_status=None, source="p"),
          dict(arm_id="K1", case=RA[0], N=RA[1], fc_ok=False, fc_status="fc_fires_ok FAILED", source="p")]
    ir = SL.identity_rows(rows, fc)
    v = [(r["arm_id"], r["quantity"].split(" ")[0], r["ok"]) for r in ir]
    assert v == [("HERM", "steps", True), ("HERM", "fires", True), ("AA1", "steps", False), ("AA1", "fires", False),
                 ("C2", "steps", True), ("C2", "C", True), ("C2", "fc_ok", True), ("K1", "steps", True), ("K1", "C", False),
                 ("K1", "fc_ok", False), ("K1", "all", None)], v
    # the constants against the laptop copy of the census
    p = next((os.path.join(f, "census_large_steps_HERM.csv") for f in FACTS
              if os.path.exists(os.path.join(f, "census_large_steps_HERM.csv"))), None)
    if p is None:
        tail = "the census constants against the laptop csv: SKIPPED (HERMES_Sc5_facts_20261201 is not on this machine)"
    else:
        tab = {(r["case"], int(r["N"])): (int(r["steps"]), int(r["accepted_full"]), int(r["rejected"])) for r in HI._rcsv(p)}
        assert all(tab[k] == SL.CENSUS[k] for k in SL.RUNGS14) and SC.sha256(p) == SL.CENSUS_SRC["laptop_copy_sha256"]
        tail = "the 14 census constants (steps, accepted, rejected) equal %s (sha256 %s...)" % (p, SC.sha256(p)[:12])
    print("ok (7) consistency (record only): sweep10 rows of herm_lock6 on this job's rungs compared (C, err_rel_l2 to 1e-9 "
          "relative, cost_rule): equal -> ok, a 1e-6 deviation -> not ok, no priced HERM row / no file / no number -> 'not "
          "available'; other arms and rungs outside the 14 not read; sweep10's C checked against the three constants of "
          "the spec; census: 42 rows, a deviating count named; row identities: steps = accepted + redone, HERM / AA1 fires "
          "= 0, C = C_without_fire + fires x price, the fire-count checks; %s" % tail)


# ------------------------------------------------------------------------------------------------ (8)
def write_w(cf, name, W, sig, offs):
    """a stencil file as j4_cf.save_fits writes it ('max' scaling, one bin)"""
    os.makedirs(os.path.join(cf, "W"), exist_ok=True)
    p = os.path.join(cf, "W", "%s.npz" % name)
    np.savez(p, W=W[None], sigma=sig[None], offs=np.array([[-1 if ax is None else ax, o] for ax, o in offs], np.int64),
             a_in="max", s_out="max")
    return p


def test_guards(root, cf2):
    night = os.path.join(root, "night_g")
    a0 = ns(night)
    for sub in ("", "af", os.path.join("af", "cf2"), "j4a", os.path.join("j4a", "cf"), "lin", "sc", "sc5", "sg", "j2r2"):
        expect_exit(lambda sub=sub: SL.out_guard(a0, os.path.join(night, sub) if sub else night), 2, "the output folder %r" % sub)
    SL.out_guard(a0, os.path.join(night, "sl"))
    SL.out_guard(a0, os.path.join(night, "sl_smoke"))
    expect_exit(lambda: SL.out_guard(ns(night, sc="scX", sc5="k5", j2="lad"), os.path.join(night, "k5")), 2, "--sc5's folder")
    expect_exit(lambda: SL.out_guard(ns(night, cf2=os.path.join(root, "elsewhere")), os.path.join(root, "elsewhere")), 2, "--cf2")
    for sub in ("sc", "sc5", "lin", "j2r2"):
        expect_exit(lambda sub=sub: SL.main(["tables", "--night", night, "--sub", sub]), 2, "tables --sub %s" % sub)
        expect_exit(lambda sub=sub: SL.main(["all", "--night", night, "--sub", sub]), 2, "all --sub %s" % sub)
        expect_exit(lambda sub=sub: SL.main(["plan", "--night", night, "--sub", sub]), 2, "plan --sub %s" % sub)
    assert not os.path.exists(night)                     # a refusal writes nothing
    os.makedirs(os.path.join(night, "sl"))
    assert SL.main(["all", "--night", night]) == 2       # lin/DONE missing: refused before anything runs
    # the files: A-L1 must be J4a's, C-5 must be CF2's
    rng = np.random.default_rng(7)
    cf = os.path.join(root, "cf_g")
    OFF19 = [(ax, int(o)) for ax, o in SX.JC.TG.offsets()]
    write_w(cf, "A-L1", rng.normal(size=(5, 70)), rng.uniform(0.5, 2.0, 5), SC5.OFF7)
    p19 = write_w(cf, "LIN5", rng.normal(size=(5, 190)), rng.uniform(0.5, 2.0, 5), OFF19)
    os.makedirs(os.path.join(night, "lin"))
    np.savez(os.path.join(night, "lin", "lin_W.npz"), W_a=rng.normal(size=(5, 190)), sigma=np.ones(5))
    a = ns(night, cf=cf, cf2=cf2)
    H = os.path.join(night, "sl")
    os.makedirs(os.path.join(H, "done"), exist_ok=True)
    expect_exit(lambda: SL.stencils_sl(a, H), 2, "an A-L1 that is not J4a's")
    assert SC.AL1_SHA_PREFIX == "084780b8" and SC5.SHA["C-5"].startswith("70fe1fe3")
    bad = os.path.join(root, "cf2_wrong")                # a C-5 file in the right format that is not the order's file
    os.makedirs(os.path.join(bad, "W"))
    np.savez(os.path.join(bad, "W", "C-5.npz"), W=rng.normal(size=(3, 5, 70)), sigma=np.ones((3, 5)),
             offs=np.array([[-1 if ax is None else ax, o] for ax, o in SC5.OFF7], np.int64), a_in="S", s_out="S")
    shutil.copy(os.path.join(cf2, "fit_info.json"), os.path.join(bad, "fit_info.json"))
    p0 = SC.AL1_SHA_PREFIX
    try:
        SC.AL1_SHA_PREFIX = SC.sha256(os.path.join(cf, "W", "A-L1.npz"))[:8]
        expect_exit(lambda: SL.stencils_sl(ns(night, cf=cf, cf2=bad), H), 2, "a C-5 that is not CF2's")
        expect_exit(lambda: SL.stencils_sl(ns(night, cf=cf, cf2=os.path.join(root, "cf2_absent")), H), 2, "a missing C-5")
        bad3 = os.path.join(root, "cf2_wrong3")              # the right C-5, a C-3 that is not the order's file
        shutil.copytree(cf2, bad3)
        np.savez(os.path.join(bad3, "W", "C-3.npz"), W=rng.normal(size=(1, 5, 70)), sigma=np.ones((1, 5)),
                 offs=np.array([[-1 if ax is None else ax, o] for ax, o in SC5.OFF7], np.int64), a_in="S", s_out="S")
        expect_exit(lambda: SL.stencils_sl(ns(night, cf=cf, cf2=bad3), H), 2, "a C-3 that is not CF2's")
        os.remove(os.path.join(bad3, "W", "C-3.npz"))
        expect_exit(lambda: SL.stencils_sl(ns(night, cf=cf, cf2=bad3), H), 2, "a missing C-3")
        assert not os.path.exists(os.path.join(H, "done", "sl_stencils.json"))
        rec = SL.stencils_sl(a, H)
        assert sorted(rec) == ["A-L1", "C-3", "C-5", "LIN5", "cf2_info", "fit_info", "ladder_lin_W"]
        assert rec["C-3"]["sha256"] == SC5.SHA["C-3"] and SC5.SHA["C-3"].startswith("b3d4e58a")
        assert rec["C-5"]["sha256"] == SC5.SHA["C-5"] and rec["C-5"]["charge_per_fire"]["cfl_axpy"] == 7 and rec["C-5"]["nb"] == 3
        assert rec["A-L1"]["sha256"] == SC.sha256(os.path.join(cf, "W", "A-L1.npz")) and rec["LIN5"]["sha256"] == SC.sha256(p19)
        assert sorted(SC.J.rjson(os.path.join(H, "done", "sc_stencils.json"))) == ["A-L1", "LIN5", "ladder_lin_W"]
        assert SL.stencils_sl(a, H) == rec               # a second segment: the same files
        write_w(cf, "LIN5", rng.normal(size=(5, 190)), rng.uniform(0.5, 2.0, 5), OFF19)
        expect_exit(lambda: SL.stencils_sl(a, H), 2, "a LIN5 file changed in a later segment")
        os.remove(p19)
        expect_exit(lambda: SL.stencils_sl(a, H), 2, "a missing LIN5")
    finally:
        SC.AL1_SHA_PREFIX = p0
    print("ok (8) guards: the output folder equal to a folder the job reads (NIGHT, af, af/cf2, j4a, j4a/cf, lin, sc, sc5, "
          "sg, j2r2, also when named by --sc5 / --cf2) -> exit 2 for all / tables / plan, nothing written; lin/DONE missing "
          "-> rc 2; an A-L1 that is not J4a's (084780b8...) -> exit 2; a C-5 that is not CF2's (70fe1fe3...) or missing -> "
          "exit 2; a C-3 that is not CF2's (b3d4e58a...; S-c5's timing loads it) or missing -> exit 2; the files' sha256 "
          "recorded in done/sl_stencils.json (A-L1, C-5, C-3, LIN5, fit_info, cf2_info, lin_W) and "
          "S-cheap's own record in done/sc_stencils.json; a file changed between two segments or a missing LIN5 -> exit 2")


# ------------------------------------------------------------------------------------------------ (9)
def test_k1_class(root, cf2):
    assert SL.Sc5Corr is SC5.Sc5Corr and issubclass(SL.Sc5Corr, SC.StencilCorr) and issubclass(SL.Sc5Corr, HI.LinCorr)
    assert SL.k1_guard() is True
    a = ns(os.path.join(root, "night"))
    with SL.sl():
        cmd = SC.cmd_of(a, os.path.join(a.night, "sl"), RA[0], RA[1], aid="K1")[0]
    assert cmd[2] == os.path.join(CODE, "j4_sc5.py") and cmd[2] == os.path.abspath(SC5.__file__)
    st = SC5.load_stencil5("C-5", cf2)
    rec = types.SimpleNamespace(note_fire=lambda *x: None)
    lin = HI.LazyLinCorr(np.zeros((5, 190)), np.ones(5), "ALT", 0.4, rec)                  # what hn_inloop.run_one builds
    k1 = SL.Sc5Corr.from_lin(lin, st)
    assert type(k1) is SC5.Sc5Corr and (k1.mode, k1.g, k1.name, k1.tercile, k1.nb) == ("ALT", 0.4, "sc5:C-5", True, 3)
    assert k1.cnt is lin.cnt and k1.rec is rec and k1.charge_n == SC5.charge5(7, True)
    assert "jax" not in sys.modules, "jax imported at the construction of the correction object"
    c0 = SC5.Sc5Corr
    try:
        SC5.Sc5Corr = type("Other", (SC.StencilCorr,), {})
        expect_exit(SL.k1_guard, 2, "another class under the name j4_sc5.Sc5Corr")
    finally:
        SC5.Sc5Corr = c0
    assert SL.k1_guard() is True
    print("ok (9) the K1 child: its command runs j4_sc5.py, whose run_child builds Sc5Corr.from_lin; the class imported by "
          "j4_sl is j4_sc5.Sc5Corr itself (a subclass of j4_sc.StencilCorr and hn_inloop.LinCorr); built from the real C-5 "
          "file on hn_inloop's own object: ALT, gate 0.4, three weight sets, the charge with the CFL; no jax at "
          "construction; the guard stops (exit 2) when the name holds another class")


# ------------------------------------------------------------------------------------------------ (10)
def test_real_prep():
    f = next((p for p in FACTS if all(os.path.isdir(os.path.join(p, s)) for s in ("first", "later", "later8"))), None)
    if f is None:
        print("ok (10) real prep csvs: SKIPPED (the laptop copy HERMES_Sc5_facts_20261201 is not on this machine)")
        return
    dirs = [os.path.join(f, s) for s in ("first", "later", "later8")]
    SC5._PREP.clear()
    ok, recs = SL.smoke_rungs(dirs)
    assert ok and sorted(recs) == ["K1", "K1_KHr"]
    a, b = recs["K1"], recs["K1_KHr"]
    assert (a["n_records"], a["n_per_tercile"], a["tercile"]) == (46, [0, 0, 46], 2), a
    assert (b["n_records"], b["n_per_tercile"], b["tercile"]) == (16, [0, 0, 16], 2), b
    assert abs(a["c42_min"] - 0.1332) < 5e-5 and abs(a["c42_max"] - 0.1496) < 5e-5
    assert abs(b["c42_min"] - 0.1755) < 5e-5 and abs(b["c42_max"] - 0.1943) < 5e-5
    assert a["c42_range_widened"] == [a["c42_min"] - 0.03, a["c42_max"] + 0.03] and a["c42_range_widened"][0] > SC5.EDGES[1]
    assert b["c42_range_widened"][0] > SC5.EDGES[1] and a["w_max_rel_spread"] == 0.0 and b["w_max_rel_spread"] == 0.0
    n = {}
    for c, N in SL.RUNGS14:                              # NOTE_TERCILE: the stored records of all 14 rungs are tercile 2
        r = SC5.rung_records(dirs, c, N)
        assert r["n_records"] > 0 and r["n_per_tercile"][:2] == [0, 0] and r["tercile"] == 2, (c, N, r["n_per_tercile"])
        n[(c, N)] = r["n_records"]
    SC5._PREP.clear()
    print("ok (10) real prep csvs (%s): TGVk0p2_64 N 130: 46 records, c42 %.4f to %.4f, all tercile 2; KHr_64 N 160: 16 "
          "records, c42 %.4f to %.4f, all tercile 2; check 2's ranges (widened by 0.03) [%.4f, %.4f] and [%.4f, %.4f], both "
          "above the upper edge %.4f; record w constant per rung; the stored records of all 14 rungs are in tercile 2 "
          "(records per rung %d to %d)" % (f, a["c42_min"], a["c42_max"], b["c42_min"], b["c42_max"], a["c42_range_widened"][0],
                                           a["c42_range_widened"][1], b["c42_range_widened"][0], b["c42_range_widened"][1],
                                           SC5.EDGES[1], min(n.values()), max(n.values())))


def main():
    root = tempfile.mkdtemp(prefix="j4sl_test_")
    try:
        cf2, src = real_cf2(root)
        print("== real CF2 files (C-5, C-3) from %s" % src)
        test_plan(root)
        test_smoke_list(root)
        test_unchanged(root)
        test_fire_price(root)
        test_rules(root)
        test_tables(root)
        test_consistency(root)
        test_guards(root, cf2)
        test_k1_class(root, cf2)
        test_real_prep()
        assert "jax" not in sys.modules, "jax was imported by S-large's own code (no test of this file needs it)"
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
