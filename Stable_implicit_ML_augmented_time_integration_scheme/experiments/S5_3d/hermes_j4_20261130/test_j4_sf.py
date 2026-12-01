"""test_j4_sf.py -- laptop tests of S-fit (TO_LANE_057 section 3, TO_LANE_058) on the REAL modules (j4_cf, j4_data,
j4_common, j4_af, j4_sc, j4_sc5, j4_ss, d1_score, hn_inloop) and synthetic records (j4_synth, test_j4_af.make_set);
jax on CPU only in the LAST test, after every solver-side module is imported (as in the solver).
 (1) plan: 60 runs (F1 R-1 on 28 rungs, F2 C-1 and F3 C-2 on the 14 Kelvin-Helmholtz rungs + TGVk0p252_64 N 156, 165),
     LIN_ALT_g0.4, exit on, the entry file with the child named (sc / sc5), --cf / --cf2 per stencil, outputs under
     sfit/runs; the smoke list (S-cheap's two identity pairs, the same entries and commands; F1..F3 on KHr_64 N 203);
     S-cheap's / S-c5's module names unchanged after (also after an exception)
 (2) guards: C-2 refused while C2_SHA is open or another file is given (exit 2, also through the entry's command
     line); R-1 refused without S-fit's fit record or with another file; the output-folder guard; no ORCD constant open;
     'all' refuses when one is reopened (exit 2); the counts EXPECTED = 2,505 + 181 + 126 + 193 + 127 = 3,132
 (3) the fit step end to end on a synthetic night (five FIT cases, two held-out cases, the two D1 cases in D1's layout
     NIGHT/d1/prep/<it>/<case>, the merged index NIGHT/d1/index/merged): held-out guard clean (and it catches an H / V
     record); the reproduction of J4a's A-L1 (made here by j4_cf's own fit) <= 1e-12 before R-1; R-1 on the seven cases
     (first and later), its file and sha256 in done/r1_fit.json; a count that differs -> exit 5; a changed A-L1 ->
     exit 5 and no R-1 file
 (4) the offline table on the same night: r and r per field of A-L1, R-1, C-1, C-2, C-3, C-5 == the direct
     application (j4_cf.apply_direct) per field; A-L1 here == J4a's rec csv; S-X3 records (test_j4_af's synthetic
     folders): j4_af's check held, A-L1 == j4_af.r_of; C-5 not computed where the rung's records are absent
 (5) tables on a synthetic night: per rung HERM, AA1, C2, K1, K2 (read) then F1 / F2 / F3; C / AA1, C / C2 with the
     error ratios; the stop columns of j4_ss.stop_stats; nothing written in a read folder
 (6) the slurm: 14-node exclude list, one L40S, 4 h, requeue; none of MAIN, D, POOLR, SCR, LAD, IL2_GUARD; the D1 paths
     equal D1_PREP_RUN / D1_MERGED_INDEX; the unit-test line holds this file
 (8) F1T3: the entry's S-stop child (R-1 + T3 only, R-1 guarded, j4_ss.parser extended in memory and restored) and
     the smoke check of an F1T3 run's sstop_variant.json (TO_LANE_061)
 (7) jax CPU: check 1 (the children's maps == j4_cf.apply_direct on 9 stored records, 1e-12) with R-1 (fitted in
     (3)), a synthetic C-2 and C-1 (the REAL laptop copy when found: its sha256 == C1_SHA); the entry's in-memory
     extension of the two children's lists
    python -B test_j4_sf.py          (SF_CF2 = a folder holding C-1.npz [W/C-1.npz] to check C1_SHA against)"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import j4_sf as SF  # noqa: E402  (j4_sf_entry -> j4_sc / j4_sc5 -> j4_sx -> hn_inloop: no jax)
import j4_cf as CF  # noqa: E402
import j4_data as JD  # noqa: E402
import j4_synth as SY  # noqa: E402
import numpy as np  # noqa: E402

E, SC, SC5, SX, HI, JC = SF.E, SF.SC, SF.SC5, SF.SX, SF.HI, SF.JC
TG = JC.TG
assert "jax" not in sys.modules, "the S-fit modules imported jax"
FACTS = [p for p in ("/mnt/c/Users/mouza/Downloads/HERMES_Sc5_facts_20261201",
                     r"C:\Users\mouza\Downloads\HERMES_Sc5_facts_20261201") if os.path.isdir(p)]


def ns(night, **kw):
    d = dict(night=night, j2="j2r2", sq="sq", sc="sc", sg="sg", cf=None, cf2=None, cpus=16, workers=0, max_records=0,
             only=None, sub="sfit", smoke_only=False)
    d.update(kw)
    return types.SimpleNamespace(**d)


def expect_exit(fn, code, what):
    try:
        fn()
    except SystemExit as ex:
        assert ex.code == code, (what, ex.code)
        return
    raise AssertionError("%s was accepted" % what)


def _nort(cmd):
    return [x for i, x in enumerate(cmd) if cmd[i - 1] != "--out-root"]


def sc_state():
    return (SC.ARMS, dict(SC.ARM), SC.STENCILS, SC.cmd_of, SC.SMOKE_RUNS, SC.fire_price, SC5.STENCILS5, dict(SC5.NB),
            dict(SC5.SHA))


# ------------------------------------------------------------------------------------------------ (1)
def test_plan(root):
    a = ns(os.path.join(root, "night"))
    H = SF.job_dir(a)
    before = sc_state()
    P = SF.plan(a, H)
    assert sc_state() == before
    assert len(P) == 88 and len({p[0] for p in P}) == 88
    assert [p[1] for p in P] == ["F1"] * 28 + ["F1T3"] * 28 + ["F2"] * 16 + ["F3"] * 16
    assert [(p[2], p[3]) for p in P[:28]] == SC.RUNGS28 == [(p[2], p[3]) for p in P[28:56]]
    r16 = [(c, N) for c, N in SC.RUNGS28 if c.startswith("KH")] + [("TGVk0p252_64", 156), ("TGVk0p252_64", 165)]
    assert len(r16) == 16 and [(p[2], p[3]) for p in P[56:72]] == r16 == [(p[2], p[3]) for p in P[72:]]
    want = dict(F1=("sc", "R-1", "--cf", H, "F1_R1_ALT_g0p4_exiton"),
                F1T3=("ss", "R-1", "--cf", H, "F1T3_R1_ALT_g0p4_exiton"),
                F2=("sc5", "C-1", "--cf2", os.path.join(a.night, "af", "cf2"), "F2_C1_ALT_g0p4_exiton"),
                F3=("sc", "C-2", "--cf", os.path.join(a.night, "af", "cf2"), "F3_C2_ALT_g0p4_exiton"))
    for tid, aid, c, N, cmd, env, base in P:
        g = lambda k: cmd[cmd.index(k) + 1]              # noqa: E731
        kind, st, opt, d, tag = want[aid]
        assert cmd[2] == SF.ENTRY and cmd[3] == kind and cmd[4] == "run" and cmd[2].endswith("j4_sf_entry.py")
        assert (g("--stencil"), g("--arm"), g("--exit"), g(opt)) == (st, "LIN_ALT_g0.4", "on", d)
        assert (g("--case"), int(g("--N"))) == (c, N) and g("--lin") == os.path.join(a.night, "lin", "lin_W.npz")
        assert tid == "%s_%s_N%04d" % (tag, c, N) and SF.tag_sf(aid) == tag
        assert os.path.abspath(g("--out-root")).startswith(os.path.abspath(os.path.join(H, "runs", tag)))
        assert "--max-steps" not in cmd and "--check-fires" not in cmd and "--check" not in cmd
        assert ("--cf2" in cmd) == (kind == "sc5") and ("--cf" in cmd) == (kind in ("sc", "ss"))
        if kind == "ss":                                 # S-stop's child: j4_ss.cmd_ss's own arguments
            assert (g("--child"), g("--variant")) == ("sc", "T3")
        else:
            assert "--variant" not in cmd and "--child" not in cmd
    with SF.sf():
        for aid in SF.ARM_F:
            assert SC.tag_of(aid) == SF.tag_sf(aid)
            assert SF.label_sf(aid) == SC.label_of(aid) + (" T3" if aid == "F1T3" else "")
        assert SC.label_of("C2") == "C2 A-L1 ALT gate 0.4"
    keys = [[k for k, _, _ in w] for w in SF.SMOKE_RUNS_SF]
    assert keys == [["hn_ONE_g0.5", "new_ONE_g0.5", "hn_ONE_g0.4", "new_ONE_g0.4"], ["F1", "F2", "F3", "F1T3"]]
    assert all(x is y for x, y in zip(SF.SMOKE_RUNS_SF[0], SC.SMOKE_RUNS[0][:4]))
    assert all(r == (("KHk0p0336_64", 192) if k == "F1T3" else ("KHr_64", 203)) for k, _, r in SF.SMOKE_RUNS_SF[1])
    assert ("KHr_64", 203) in SC.RUNGS28 and ("KHk0p0336_64", 192) in SC.RUNGS28
    with SF.sf():
        for key, kw, (c, N) in SF.SMOKE_RUNS_SF[1]:
            cmd, env, base = SC.cmd_of(a, H, c, N, max_steps=3, **kw)
            assert cmd[cmd.index("--max-steps") + 1] == "3" and (("--check-fires" in cmd) == (kw["aid"] == "F2"))
            assert ("--check" in cmd) == (kw["aid"] == "F1T3")
            assert os.path.abspath(base) == os.path.abspath(os.path.join(H, "smoke", want[kw["aid"]][4]))
    for key, kw, (c, N) in SF.SMOKE_RUNS_SF[0]:          # the same commands as S-cheap's own cmd_of
        with SF.sf():
            c5 = SC.cmd_of(a, H, c, N, max_steps=3, **kw)[0]
        assert _nort(c5) == _nort(SC.cmd_of(a, H, c, N, max_steps=3, **kw)[0])
    try:
        with SF.sf():
            raise KeyError("x")
    except KeyError:
        pass
    assert sc_state() == before and SC.STENCILS == ("A-L1", "LIN5") and "F1" not in SC.ARM
    print("ok (1) plan: 88 runs (F1 R-1 x 28, F1T3 R-1 under T3 x 28, F2 C-1 x 16, F3 C-2 x 16: the 14 "
          "Kelvin-Helmholtz rungs + TGVk0p252_64 N 156, 165), LIN_ALT_g0.4, exit on, j4_sf_entry.py + child sc / ss / "
          "sc5, --cf NIGHT/sfit (R-1) / --cf NIGHT/af/cf2 (C-2) / --cf2 (C-1), F1T3 with --child sc --variant T3, outputs "
          "under sfit/runs/<tag> (= j4_sc.tag_of); smoke = S-cheap's two identity pairs (same entries, same commands) + "
          "F1..F3 three steps on KHr_64 N 203 (C-1 with --check-fires) + F1T3 three steps on KHk0p0336_64 N 192 with "
          "--check; S-cheap's and S-c5's names restored (also after an exception)")


# ------------------------------------------------------------------------------------------------ (2)
def write_w(d, name, W, sig, scaling, offs=None):
    offs = offs or SF.OFF7
    os.makedirs(os.path.join(d, "W"), exist_ok=True)
    np.savez(os.path.join(d, "W", "%s.npz" % name), W=W, sigma=sig,
             offs=np.array([[-1 if ax is None else ax, o] for ax, o in offs], np.int64), a_in=scaling, s_out=scaling)
    return os.path.join(d, "W", "%s.npz" % name)


def test_guards(root):
    rng = np.random.default_rng(3)
    d = os.path.join(root, "g")
    p2 = write_w(d, "C-2", 0.01 * rng.normal(size=(1, 5, 70)), np.ones((1, 5)), "max")
    assert E.C2_SHA == "81dc0cff9d806223fdf3101f0552bf6bac9ecbb3ec6fc66d1d7859a0059712ff" and E.C1_SHA_CONFIRMED_ON_ORCD
    old = E.C2_SHA
    try:
        E.C2_SHA = None
        expect_exit(lambda: E.guard_sc("C-2", d), 2, "C-2 while C2_SHA is open")
    finally:
        E.C2_SHA = old
    expect_exit(lambda: E.guard_sc("C-2", d), 2, "a C-2 file that is not CF2's (C2_SHA pinned)")
    r = subprocess.run([sys.executable, "-B", SF.ENTRY, "sc", "run", "--stencil", "C-2", "--cf", d, "--case", "KHr_64",
                        "--N", "203"], capture_output=True, text=True)
    assert r.returncode == 2 and "STOP" in r.stdout, (r.returncode, r.stdout, r.stderr)
    r = subprocess.run([sys.executable, "-B", SF.ENTRY, "sc", "run", "--stencil", "C-1", "--cf", d], capture_output=True,
                       text=True)
    assert r.returncode == 1 and "S-c5's child" in r.stderr
    old = E.C2_SHA
    try:
        E.C2_SHA = SC.sha256(p2)
        assert E.guard_sc("C-2", d) == E.C2_SHA
        E.C2_SHA = "0" * 64
        expect_exit(lambda: E.guard_sc("C-2", d), 2, "another C-2 file")
    finally:
        E.C2_SHA = old
    p1 = write_w(d, "R-1", 0.01 * rng.normal(size=(1, 5, 70)), np.ones((1, 5)), "max")
    expect_exit(lambda: E.guard_sc("R-1", d), 2, "R-1 without the fit record")
    os.makedirs(os.path.join(d, "done"))
    json.dump(dict(ok=True, r1_sha256=SC.sha256(p1)), open(os.path.join(d, E.R1_FIT_RECORD), "w"))
    assert E.guard_sc("R-1", d) == SC.sha256(p1)
    json.dump(dict(ok=False, r1_sha256=SC.sha256(p1)), open(os.path.join(d, E.R1_FIT_RECORD), "w"))
    expect_exit(lambda: E.guard_sc("R-1", d), 2, "R-1 with a fit record that is not ok")
    json.dump(dict(ok=True, r1_sha256="1" * 64), open(os.path.join(d, E.R1_FIT_RECORD), "w"))
    expect_exit(lambda: E.guard_sc("R-1", d), 2, "another R-1 file")
    assert E.guard_sc("A-L1", d) is None and E.guard_sc("LADDER", d) is None
    # the output-folder guard and the ORCD constants
    night = os.path.join(root, "night_g")
    expect_exit(lambda: SF.out_guard(ns(night), os.path.join(night, "sc")), 2, "output = S-cheap's folder")
    expect_exit(lambda: SF.out_guard(ns(night), os.path.join(night, "other")), 2, "output not NIGHT/sfit")
    SF.out_guard(ns(night), os.path.join(night, "sfit"))
    assert SF.orcd_open() == [], SF.orcd_open()                                 # filled in on ORCD, 1 Dec 2026
    keep = (E.C2_SHA, E.C1_SHA_CONFIRMED_ON_ORCD, SF.D1_LAYOUT_CONFIRMED_ON_ORCD, SF.REF_PATHS_CONFIRMED_ON_ORCD)
    try:
        E.C2_SHA, E.C1_SHA_CONFIRMED_ON_ORCD = None, False
        SF.D1_LAYOUT_CONFIRMED_ON_ORCD = SF.REF_PATHS_CONFIRMED_ON_ORCD = False
        op = SF.orcd_open()
        assert len(op) == 4 and any("C2_SHA" in x for x in op) and any("D1_PREP_RUN" in x for x in op)
        assert SF.main(["all", "--night", night]) == 2 and not os.path.exists(
            os.path.join(night, "sfit", "done", "r1_fit.json"))
    finally:
        E.C2_SHA, E.C1_SHA_CONFIRMED_ON_ORCD, SF.D1_LAYOUT_CONFIRMED_ON_ORCD, SF.REF_PATHS_CONFIRMED_ON_ORCD = keep
    assert sum(SF.EXPECTED.values()) == 3132 and sum(SF.EXPECTED_AL1.values()) == 2505
    assert [SF.EXPECTED_D1[(c, it)] for c in SF.D1_CASES for it in SF.ITS] == [181, 126, 193, 127]
    assert SF.FIT7 == tuple(JC.FIT5) + ("KHk0p048_64", "TGVk0p4_64") and not set(SF.FIT7) & set(JC.HSET)
    print("ok (2) guards: C-2 refused while C2_SHA is open, with another file, and from the entry's command line (exit "
          "2); C-1 refused by S-cheap's child; R-1 refused without / with a not-ok / with another fit record; output "
          "folder must be NIGHT/sfit and not a read folder; no ORCD constant open (C2_SHA 81dc0cff...); 'all' refuses "
          "when the %d are reopened (exit 2, nothing written); EXPECTED = 2505 + 181 + 126 + 193 + 127 = 3132" % len(op))


# ------------------------------------------------------------------------------------------------ (3)
def make_night(root):
    """a synthetic night: J4a's A-L1 (j4_cf's own fit and score on the five FIT cases), CF2's sources, D1's two cases
    in D1's layout, the merged index, CF2's C-1 / C-2 / C-3 / C-5 files (synthetic weights)"""
    rng = np.random.default_rng(0)
    night = os.path.join(root, "night")
    old = os.path.join(root, "old")
    data, idx, sel, _ = SY.synth(old, rng)
    src = SY.sources(old, data, idx, sel, later_split="TGVk0p8_64")
    specs = [src["first"] + "=first", src["later"] + "=later", src["later8"] + "=later"]
    args = sum((["--src", s] for s in specs), [])
    cfj = os.path.join(night, "j4a", "cf")
    assert CF.main(["fit"] + args + ["--data", data, "--out", cfj, "--workers", "0"]) == 0
    assert CF.main(["score"] + args + ["--out", cfj, "--workers", "0"]) == 0
    cases0 = SY.CASES
    SY.CASES = list(SF.D1_CASES)
    try:
        d1root = os.path.join(root, "d1gen")
        d1data, d1idx, d1sel, _ = SY.synth(d1root, np.random.default_rng(1))
    finally:
        SY.CASES = cases0
    for c in SF.D1_CASES:
        s = SY.sources(os.path.join(root, "d1src", c), d1data, [r for r in d1idx if r["case"] == c], d1sel)
        for it in SF.ITS:
            dst = os.path.join(night, SF.D1_PREP_RUN.format(it=it, case=c))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.rename(s[it], dst)
    mi = os.path.join(night, SF.D1_MERGED_INDEX)
    os.makedirs(mi)
    JC.write_csv(os.path.join(mi, "record_index.csv"), JC.read_csv(os.path.join(data, "record_index.csv")) + d1idx)
    os.makedirs(os.path.join(night, "af", "cf2", "report"))
    json.dump(dict(sources=specs, data=data), open(os.path.join(night, "af", "cf2", "report", "cf2_info.json"), "w"))
    cf2 = os.path.join(night, "af", "cf2")
    W = {}
    for nm, sc_, nb in (("C-1", "S", 1), ("C-2", "max", 1), ("C-3", "S", 1), ("C-5", "S", 3)):
        W[nm] = 0.02 * rng.normal(size=(nb, 5, 70))
        write_w(cf2, nm, W[nm], rng.uniform(0.5, 1.5, (nb, 5)), sc_)
    real = real_c1()
    if real:
        shutil.copy(real, os.path.join(cf2, "W", "C-1.npz"))
    return night, data, specs, cfj


def real_c1():
    for p in [os.environ.get("SF_CF2")] + [os.path.join(f, "cf2_W") for f in FACTS]:
        for q in ((os.path.join(p, "W", "C-1.npz"), os.path.join(p, "C-1.npz")) if p else ()):
            if os.path.exists(q):
                return q
    return None


def synth_expected():
    return {(c, it): 8 for c in SF.FIT7 for it in SF.ITS}           # steps 1..10, n % 5 != 0: 8 per case and iteration


def test_fit(root):
    night, data, specs, cfj = make_night(root)
    a = ns(night)
    H = SF.job_dir(a)
    for s in ("done", "W", "log"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    # a count that differs stops before any fit
    bad = dict(synth_expected())
    bad[("KHk0p048_64", "later")] = 9
    assert SF.fit_step(a, expected=bad) == 5
    rec = json.load(open(os.path.join(H, E.R1_FIT_RECORD)))
    assert not rec["ok"] and "record counts" in rec["why"] and not os.path.exists(os.path.join(H, "W", "R-1.npz"))
    os.remove(os.path.join(H, E.R1_FIT_RECORD))
    # a filter that silently drops a whole case (e.g. TGVk0p4_64, labelled 'test_case_records' by D1's index gate)
    # stops before any fit: the per-(case, iteration) count gate names it
    keep_f = SF.fit_of_r1
    try:
        SF.fit_of_r1 = lambda r: keep_f(r) and r["case"] != "TGVk0p4_64"
        assert SF.fit_step(a, expected=synth_expected()) == 5
    finally:
        SF.fit_of_r1 = keep_f
    rec = json.load(open(os.path.join(H, E.R1_FIT_RECORD)))
    assert not rec["ok"] and "TGVk0p4_64|first" in rec["why"] and "TGVk0p4_64|later" in rec["why"]
    assert not os.path.exists(os.path.join(H, "W", "R-1.npz"))
    os.remove(os.path.join(H, E.R1_FIT_RECORD))
    # the real run of the step
    assert SF.fit_step(a, expected=synth_expected()) == 0
    rec = json.load(open(os.path.join(H, E.R1_FIT_RECORD)))
    assert rec["ok"] and rec["reproduction"]["max_rel_dev"] <= 1e-12, rec["reproduction"]
    assert rec["reproduction"]["n_records"] == rec["reproduction"]["n_records_j4a"] == 80
    assert rec["r1_n_records"] == 112 == rec["counts"]["r1_total"] and rec["counts"]["al1_total"] == 80
    assert all(rec["counts"]["r1"]["%s|%s" % (c, it)] == 8 for c in SF.FIT7 for it in SF.ITS)   # every case kept
    assert all(v["n_problems"] == 0 for v in rec["held_out_guard"].values()) and rec["universe"]["held_out_records"] > 0
    assert rec["r1_sha256"] == SC.sha256(os.path.join(H, "W", "R-1.npz")) and E.r1_sha(H) == rec["r1_sha256"]
    z = np.load(os.path.join(H, "W", "R-1.npz"))
    assert z["W"].shape == (1, 5, 70) and str(z["a_in"]) == "max" and str(z["s_out"]) == "max"
    assert [tuple(x) for x in z["offs"].tolist()] == [(-1 if ax is None else ax, o) for ax, o in SF.OFF7]
    assert rec["r1_vs_al1_max_rel_diff"] > 1e-6                     # the two cases changed the fit
    # R-1 = the same normal equations with the seven cases: refit by hand from the per-record pieces (fit_chunk)
    recs, _ = SF.universe(a)
    seeds = JD.seed_index(os.path.join(night, SF.D1_MERGED_INDEX))
    t = SF.task_of("x", SF.fit_of_r1, "")
    CF._init(specs + SF.d1_specs(a), None, {}, seeds, [t], None)
    fr = [r for r in recs if SF.fit_of_r1(r)]
    acc = CF.fit_chunk(fr)[0]["x"]
    W1 = CF.solve(acc[0], acc[1])[0]
    assert np.max(np.abs(W1 - z["W"][0] * z["sigma"][0][:, None])) <= 1e-12 * np.max(np.abs(W1))
    assert {r["case"] for r in fr} == set(SF.FIT7) and all(r["set"] == "fit" and r["step"] % 5 for r in fr)
    assert sum(1 for r in recs if r["case"] in SF.D1_CASES and r["set"] == "V") == 2 * 2 * 2   # 2 cases x steps 5, 10 x 2 iterations
    # the guard catches a held-out or a V record
    b, n = SF.held_out_guard(recs, lambda r: r["set"] in ("fit", "H", "V"))
    assert n > 112 and {x["why"].split(";")[0] for x in b} >= {"held-out case", "set V"}
    assert SF.fit_step(a) == 0                                                     # done already: no work, file kept
    # a changed J4a A-L1 stops the step before R-1 (exit 5, no R-1 file)
    n2 = os.path.join(root, "night2")
    shutil.copytree(night, n2, ignore=shutil.ignore_patterns("sfit"))
    p = os.path.join(n2, "j4a", "cf", "W", "A-L1.npz")
    zz = dict(np.load(p))
    zz["W"] = zz["W"] * (1.0 + 1e-9)
    np.savez(p, **zz)
    a2 = ns(n2)
    os.makedirs(os.path.join(SF.job_dir(a2), "done"))
    assert SF.fit_step(a2, expected=synth_expected()) == 5
    r2 = json.load(open(os.path.join(SF.job_dir(a2), E.R1_FIT_RECORD)))
    assert not r2["ok"] and "reproduction" in r2["why"] and r2["reproduction"]["max_rel_dev"] > 1e-12
    assert not os.path.exists(os.path.join(SF.job_dir(a2), "W", "R-1.npz"))
    shutil.rmtree(n2)
    print("ok (3) fit step on a synthetic night: held-out guard clean (%d + %d records; it catches H and V records); "
          "reproduction of J4a's A-L1 %.1e (<= 1e-12, 80 records = J4a's) BEFORE R-1; R-1 on 112 records of the seven "
          "cases (first and later) == the normal equations of j4_cf.fit_chunk solved by hand; W/R-1.npz in save_fits' "
          "format, sha256 in done/r1_fit.json; a count != EXPECTED -> exit 5 before any fit; a filter dropping all of "
          "TGVk0p4_64 -> exit 5 naming it, no R-1 file; A-L1 changed by 1e-9 -> "
          "exit 5, no R-1 file" % (rec["held_out_guard"]["A-L1-rep"]["n"], rec["held_out_guard"]["R-1"]["n"],
                                   rec["reproduction"]["max_rel_dev"]))
    return night, specs


# ------------------------------------------------------------------------------------------------ (4)
def test_offline(root, night, specs):
    import test_j4_af as TAF
    s3, _ = TAF.make_set(os.path.join(root, "sx3gen"))
    shutil.move(os.path.join(s3, "sx"), os.path.join(night, "sx"))
    os.makedirs(os.path.join(night, "lin"), exist_ok=True)
    shutil.copy(os.path.join(s3, "lin", "lin_W.npz"), os.path.join(night, "lin", "lin_W.npz"))
    a = ns(night, workers=2)
    assert SF.offline_step(a) == 0
    H = SF.job_dir(a)
    info = json.load(open(os.path.join(H, "done", "offline.json")))
    assert info["written"] and info["errors"] == [], info["errors"]
    xc = info["cross_checks"]["A_L1_vs_j4a_rec"]
    assert xc["ok"] and xc["n"] == xc["n_there"] > 0 and xc["max_abs_dev"] <= 1e-8, xc
    O = os.path.join(H, "offline")
    rows = {nm: {r["rid"]: r for r in JC.read_csv(os.path.join(O, "rec", "%s.csv" % nm))} for nm in SF.OFFLINE_STENCILS}
    assert all(len(v) == info["prep_records"]["n_scored"] > 0 for v in rows.values())
    recs, _ = SF.universe(a)
    CF._init(specs + SF.d1_specs(a), None, {}, None, None, None)
    dirs = SF.offline_dirs(a)
    W = {nm: CF.load_fits(dirs[nm], [SF.offline_task(nm)])[nm] for nm in SF.OFFLINE_STENCILS}
    n = 0
    for r in [x for x in recs if x["set"] in ("V", "H")][::7]:
        F, e, x, rms, _ = CF._fields(r)
        sc = CF.scales(r, rms)
        for nm in SF.OFFLINE_STENCILS:
            t = SF.offline_task(nm)
            b = 0 if t["binf"] is None else t["binf"](r)
            c = CF.apply_direct(t, W[nm][b], sc, F)
            row = rows[nm][r["rid"]]
            assert abs(TG.nrm(e - c, r["w"]) / TG.nrm(e, r["w"]) - float(row["r"])) < 1e-8
            for i in range(5):
                rf = np.linalg.norm(e[i] - c[i]) / np.linalg.norm(e[i])
                assert abs(rf - float(row["r_f%d" % i])) < 1e-8 * max(1.0, rf), (nm, i, rf, row["r_f%d" % i])
        n += 1
    a10 = JC.read_csv(os.path.join(O, "sf_offline_a10.csv"))
    assert {r["task"] for r in a10} == {"R-1", "C-1", "C-2", "C-3", "C-5"} and {r["reference"] for r in a10} == {"A-L1"}
    assert any(r["case"] == "KHk0p0336_64" and r["set"] == "H" and r["iteration"] == "first" and int(r["n"]) > 0 for r in a10)
    assert any(r["case"] == "KHk0p048_64" and r["set"] == "V" and int(r["n"]) > 0 for r in a10)
    fl = JC.read_csv(os.path.join(O, "sf_offline_fields.csv"))
    one = [r for r in fl if r["stencil"] == "A-L1" and r["set"] == "H" and r["case"] == "TGVk0p252_64" and r["iteration"] == "first"][0]
    assert abs(float(one["rho_vs_AL1_median"]) - 1.0) < 1e-12 and abs(float(one["rho_f3_vs_AL1_median"]) - 1.0) < 1e-12
    g = [float(rows["R-1"][rid]["r_f2"]) for rid, x in rows["R-1"].items() if x["set"] == "H" and x["case"] == "KHk0p0336_64"
         and x["iteration"] == "later"]
    r1k = [r for r in fl if r["stencil"] == "R-1" and r["set"] == "H" and r["case"] == "KHk0p0336_64" and r["iteration"] == "later"][0]
    assert abs(float(r1k["r_f2_median"]) - float(np.median(g))) < 1e-8 and int(r1k["n"]) == len(g)
    # S-X3
    sx = info["sx3"]
    assert sx["check"]["ok"] and sx["records"] > 0 and sx["A_L1_vs_safter_af_records"]["note"] == "file absent"
    s3r = JC.read_csv(os.path.join(O, "sx3_records.csv"))
    assert len(s3r) == len(SF.OFFLINE_STENCILS) * sx["records"]
    import j4_af as JAF
    files = JAF.list_files(os.path.join(night, "sx", "sx3"))
    af0, _, Wl, sl = JAF.load_af0(SF.cf_dir(a), os.path.join(night, "lin", "lin_W.npz"))
    ar = JAF.load_records(types.SimpleNamespace(workers=1), files, Wl, sl)
    t, Wa = af0["AF-0_A-L1"]
    mine = {r["rid"]: r for r in s3r if r["stencil"] == "A-L1"}
    assert max(abs(JAF.r_of(r, t, Wa) - float(mine[r["rid"]]["r"])) for r in ar) < 1e-8
    assert all(r["r"] == "" and r["note"].startswith("not computed") for r in s3r if r["stencil"] == "C-5")
    assert all(r["r"] != "" for r in s3r if r["stencil"] in ("R-1", "C-1", "C-2", "C-3"))
    sf3 = JC.read_csv(os.path.join(O, "sx3_fields.csv"))
    assert {(r["case"], r["N"]) for r in sf3} == {(c, str(N)) for c, N in JAF.RUNGS}
    assert SF.offline_step(a) == 0                                                 # done already
    print("ok (4) offline (record only): %d V / H records x 6 stencils; r and r per field == j4_cf.apply_direct per "
          "field (C-5 by tercile); A-L1 here == J4a's rec csv (%.1e); A10 rows vs A-L1 for R-1, C-1, C-2, C-3, C-5 (held-out "
          "cases, D1's V steps); per-field medians; S-X3: j4_af's check held, %d records, A-L1 == j4_af.r_of, C-5 not "
          "computed where the rung has no stored record" % (info["prep_records"]["n_scored"], xc["max_abs_dev"],
                                                           sx["records"]))


# ------------------------------------------------------------------------------------------------ (5)
PCOLS = ("step", "solve", "kind", "k", "net_on", "act", "reject", "stop", "e_ref", "nd_stop", "q_stop", "q_phi", "D", "d", "q_D")
PASSES = [(0, 0, "full", 0, 0, "", "", "", 1.0, 2.0, "", "", 2.0, 2.0, ""), (0, 0, "full", 1, 1, "", "", "", 1.0, 1.0, "", 0.5,
                                                                            1.5, 1.0, 0.5),
          (0, 0, "full", 2, 0, "stop", "", "theta", 1.0, 0.2, 0.3, "", 0.2, 0.2, 0.2),
          (1, 0, "full", 0, 0, "", "", "", 1.0, 3.0, "", "", 3.0, 3.0, ""), (1, 0, "full", 1, 1, "", "", "", 1.0, 1.0, "", 0.6,
                                                                              1.0, 1.0, 1.2),
          (1, 0, "full", 2, 0, "reject", "rate_gt1", "", 1.0, 1.0, "", "", 1.0, 1.0, 1.0)]


def fake_run(night, sub, tag, case, N):
    import hl_driver as D
    return D.run_folder(os.path.join(night, sub, "runs", tag, "a1_0_1"), HI.ARM, case, N)


def tree_of(d):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs)


def test_tables(root):
    night = os.path.join(root, "night_t")
    import hl_driver as D
    R = ("KHr_64", 271)
    for arm, C in (("HERM", 200.0), ("AA1", 100.0)):
        d = D.run_folder(os.path.join(night, "j2r2", "runs", HI.tag_of(arm, "on"), "a1_0_1"), HI.ARM, *R)
        os.makedirs(os.path.join(d, "hl_records"))
        os.makedirs(os.path.join(d, "hl_records_v2"))
        open(os.path.join(d, "hl_records", "runs.csv"), "w").write("x\n")
        JC.write_csv(os.path.join(d, "hl_records_v2", "runs.csv"), [dict(C=C, counted_steps=10, passes_total=80,
                     passes_accepted_full=60, full_steps_accepted=10, steps_fell_back=0, err_rel_l2=1e-8, q_k=0.8)])
    sc_src = os.path.join(night, "sc", "report", "sc_table_A.csv")
    os.makedirs(os.path.dirname(sc_src))
    JC.write_csv(sc_src, [dict(label="S-cheap", case=R[0], N=R[1], arm="C2 A-L1 ALT gate 0.4", arm_id="C2", C=80.0,
                               C_without_fire=78.0, ok=True, r_C=0.4, eps=2e-8, fires=3, gate=0.4, rule="exit rule ON",
                               max_rate_after_fire_median=0.1)])
    k_src = os.path.join(night, "sc5", "report", "sc5_table_A.csv")
    os.makedirs(os.path.dirname(k_src))
    JC.write_csv(k_src, [dict(label="S-c5", case=R[0], N=R[1], arm_id="K1", C=96.0, C_without_fire=90.0, ok=True, r_C=0.48,
                              eps=1e-8, max_rate_after_fire_median=0.8),
                         dict(label="S-c5", case=R[0], N=R[1], arm_id="K2", C=120.0, C_without_fire=110.0, ok=True, r_C=0.6,
                              eps=4e-8),
                         dict(label="ladder", case=R[0], N=R[1], arm_id="", arm="HERM", C=1.0)])
    a3_src = os.path.join(night, "sstop", "report", "ss_table.csv")
    os.makedirs(os.path.dirname(a3_src))
    JC.write_csv(a3_src, [dict(label="S-stop", case=R[0], N=R[1], arm_id="A3", C=64.0, C_without_fire=60.0, ok=True,
                               r_C=0.32, eps=4e-8, variant="T3"),
                          dict(label="S-stop", case=R[0], N=R[1], arm_id="A1", C=1.0, ok=True, eps=1.0)])
    for sub, tag in (("sc", SF.C2_TAG), ("sc5", SF.K_TAG["K1"]), ("sstop", SF.A3_TAG)):
        d = fake_run(night, sub, tag, *R)
        os.makedirs(d)
        JC.write_csv(os.path.join(d, "passes.csv"), [dict(zip(PCOLS, x)) for x in PASSES], list(PCOLS))
    a = ns(night)
    H = SF.job_dir(a)
    os.makedirs(H)
    before = {s: tree_of(os.path.join(night, s)) for s in ("sc", "sc5", "j2r2", "sstop")}
    bad = SF.tables(a, H)
    assert {s: tree_of(os.path.join(night, s)) for s in before} == before
    assert len(bad) == 88 and SC.STENCILS == ("A-L1", "LIN5") and "F1" not in SC.ARM
    rows = HI._rcsv(os.path.join(H, "report", "sf_table.csv"))
    assert len(rows) == 28 * 6 + 88 and list(rows[0])[:len(SF.FIRST)] == list(SF.FIRST)
    assert all(r["rule"] == "exit rule ON" and r["exit"] == "on" for r in rows)
    i = sum(6 + sum(1 for x in SF.ARMS_SF if rg in x[5]) for rg in SC.RUNGS28[:SC.RUNGS28.index(R)])
    blk = rows[i:i + 10]
    assert [r["arm_id"] for r in blk] == ["HERM", "AA1", "C2", "K1", "K2", "A3", "F1", "F1T3", "F2", "F3"], \
        [r["arm_id"] for r in blk]
    herm, aa1, c2, k1, k2, a3, f1, f1t3, f2, f3 = blk
    assert a3["note"].startswith("READ from S-stop's table") and a3["variant"] == "T3"
    assert float(a3["r_C_vs_AA1"]) == 0.64 and float(a3["r_C_vs_C2"]) == 0.8 and float(a3["r_eps_vs_C2"]) == 2.0
    assert (a3["stop_theta"], a3["attempts_total"]) == ("1", "2")
    assert (f1t3["label"], f1t3["stencil"], f1t3["variant"], f1t3["status"], f1t3["ok"]) == (
        "S-fit", "R-1", "T3", "no records", "False") and f1t3["arm"] == "F1T3 R-1 ALT gate 0.4 T3"
    assert float(aa1["r_C"]) == 0.5 and float(c2["r_C_vs_AA1"]) == 0.8 and float(c2["r_eps_vs_AA1"]) == 2.0
    assert float(k1["r_C_vs_C2"]) == 96.0 / 80.0 and float(k1["r_eps_vs_C2"]) == 0.5 and float(k2["r_C_vs_AA1"]) == 1.2
    assert k1["note"].startswith("READ from S-c5's table") and float(k1["max_rate_after_fire_median"]) == 0.8
    for r in (c2, k1):
        assert (r["stop_theta"], r["theta_after_fire"], r["rejected_f1"], r["attempts_total"]) == ("1", "1", "1", "2"), r
        assert float(r["med_q_g_after_fire"]) == 0.5 and float(r["share_rate1_gt1"]) == 0.5
    assert k2["stops_status"] == "no passes.csv" and herm["stops_status"] == "no passes.csv"
    assert (f1["label"], f1["stencil"], f1["status"], f1["ok"]) == ("S-fit", "R-1", "no records", "False")
    assert (f2["stencil"], f3["stencil"]) == ("C-1", "C-2")
    tg = [r["arm_id"] for r in rows if (r["case"], r["N"]) == ("TGVk0p2_64", "156")]
    assert tg == ["HERM", "AA1", "C2", "K1", "K2", "A3", "F1", "F1T3"]
    st = json.load(open(os.path.join(H, "report", "sf_status.json")))
    assert st["runs"] == 88 and st["s_c5_table"]["sha256"] == SC.sha256(k_src) and len(st["read_rows_missing"]) == 27 * 4
    assert st["s_stop_table"]["sha256"] == SC.sha256(a3_src) and "A3" in st["references_read"]
    # the F1T3 row rule and its ratio to A3 (j4_ss.own_row's rule; JSS.vs), on a row dict
    r = dict(ok=True, C=32.0, C_without_fire=30.0, eps=8e-8)
    SF.JSS.vs(r, dict(ok=True, C=64.0, eps=4e-8), "A3")
    assert r["r_C_vs_A3"] == 0.5 and r["r_eps_vs_A3"] == 2.0
    fc = HI._rcsv(os.path.join(H, "report", "sf_fire_counts.csv"))
    assert len(fc) == len(rows)
    print("ok (5) tables on a synthetic night: 256 rows; per rung HERM, AA1, C2 (S-cheap's table), K1, K2 (S-c5's "
          "table), A3 (S-stop's table), then F1, F1T3 (28 rungs), F2 / F3 (16 rungs); C / AA1 and C / C2 with the error "
          "ratio beside each (C2 0.8 / 2.0; K1 vs C2 1.2 / 0.5; A3 vs C2 0.8 / 2.0); F1T3 vs A3 by j4_ss.vs; the stop "
          "columns of j4_ss.stop_stats and the rejections by number of fires from each run's passes.csv; 'exit rule ON' "
          "everywhere; nothing written under sc/, sc5/, j2r2/, sstop/")


# ------------------------------------------------------------------------------------------------ (6)
def test_slurm():
    s = open(os.path.join(CODE, "j4_sf.slurm")).read()
    ss = open(os.path.join(CODE, "j4_ss.slurm")).read()
    ex = re.search(r"^#SBATCH --exclude=(\S+)$", s, re.M).group(1)
    assert ex == re.search(r"^#SBATCH --exclude=(\S+)$", ss, re.M).group(1) and len(ex.split(",")) == 14
    for line in ("#SBATCH --gres=gpu:l40s:1", "#SBATCH --time=04:00:00", "#SBATCH --requeue", "#SBATCH -p mit_normal_gpu"):
        assert line in s.splitlines(), line
    body = "\n".join(x for x in s.splitlines() if not x.lstrip().startswith("#"))
    for nm in ("MAIN", "D", "POOLR", "SCR", "LAD", "IL2_GUARD"):
        assert not re.search(r"(^|[^A-Za-z0-9_])%s([^A-Za-z0-9_]|$)" % nm, body), nm
    assert "$NIGHT/d1/prep/$it/$c/prep/$c.csv" in s and SF.D1_PREP_RUN == os.path.join("d1", "prep", "{it}", "{case}")
    assert "$NIGHT/d1/index/merged/record_index.csv" in s and SF.D1_MERGED_INDEX == os.path.join("d1", "index", "merged")
    assert "test_j4_sf.py" in s and "H=$NIGHT/sfit" in s and "j4_sf.py all" in s
    assert "C2_SHA" in s and "sha256sum -c --quiet" in s
    print("ok (6) slurm: the 14-node exclude list of j4_ss.slurm, one L40S, 4 h, requeue; the shell names none of MAIN, D, "
          "POOLR, SCR, LAD, IL2_GUARD; its D1 paths == D1_PREP_RUN / D1_MERGED_INDEX; C-1 / C-2 sha256 checked from the "
          "pinned constants; the unit-test line runs this file")


# ------------------------------------------------------------------------------------------------ (7)
def test_check1_and_extend(root, night):
    a = ns(night)
    cf2 = SF.cf2_dir(a)
    sha1 = SC.sha256(os.path.join(cf2, "W", "C-1.npz"))
    real = real_c1()
    old = (E.C1_SHA, E.C2_SHA)
    try:
        if real:
            assert sha1 == E.C1_SHA == SC.sha256(real), "the laptop copy of C-1 is not C1_SHA"
            real2 = os.path.join(os.path.dirname(real), "C-2.npz")
            if os.path.exists(real2):
                assert SC.sha256(real2) == old[1], "the laptop copy of C-2 is not C2_SHA"
        else:
            E.C1_SHA = sha1
        E.C2_SHA = SC.sha256(os.path.join(cf2, "W", "C-2.npz"))
        assert SF.check1_step(a) == 0
        ck = json.load(open(os.path.join(SF.job_dir(a), "done", "sf_check1.json")))
        assert ck["ok"] and ck["n_records"] == 9 and {r["set"] for r in ck["records"]} == {"fit", "V", "H"}
        mx = max(max(r["max_dev_%s" % nm], r["l2_dev_%s" % nm]) for r in ck["records"] for nm in ("R-1", "C-1", "C-2"))
        assert mx <= 1e-12
        assert "R-1" in SC.STENCILS and "C-2" in SC.STENCILS and "C-1" in SC5.STENCILS5
        assert SC5.NB["C-1"] == 1 and SC5.SHA["C-1"] == E.C1_SHA
        n = len(SC.STENCILS)
        E.extend()
        assert len(SC.STENCILS) == n                                               # idempotent
        st = SC5.load_stencil5("C-1", cf2)
        assert st["nb"] == 1 and st["Weff"].shape == (1, 5, 70)
        SC5.SHA["C-1"] = "0" * 64
        expect_exit(lambda: SC5.load_stencil5("C-1", cf2), 2, "another C-1 file")
    finally:
        E.C1_SHA, E.C2_SHA = old
        SC5.SHA["C-1"] = E.C1_SHA
    print("ok (7) jax CPU: check 1 held on 9 stored records (3 fit, 3 V, 3 H): R-1 and C-2 by j4_taskp.roll_fn, C-1 by "
          "j4_sc5.map_fn == j4_cf.apply_direct, largest deviation %.1e (limit 1e-12); C-1 = %s; the entry's extension of "
          "j4_sc.STENCILS / j4_sc5.STENCILS5 / NB / SHA in memory (idempotent), C-1 with another sha256 refused (exit 2)"
          % (mx, "the REAL laptop copy, sha256 == C1_SHA (c5e4cd96...)" if real else "synthetic (no laptop copy found)"))


# ------------------------------------------------------------------------------------------------ (8)
def test_ss_child(root):
    """F1T3: the entry's S-stop child (guards, j4_ss.parser's choices extended in memory and restored, j4_ss.main and
    run_child reached with R-1 / T3, j4_ss.py unchanged on disk) and the smoke check of sstop_variant.json"""
    import j4_ss as SS
    d = os.path.join(root, "ss")
    rng = np.random.default_rng(5)
    p1 = write_w(d, "R-1", 0.01 * rng.normal(size=(1, 5, 70)), np.ones((1, 5)), "max")
    base = ["run", "--stencil", "R-1", "--cf", d, "--child", "sc", "--variant", "T3", "--case", "KHk0p0336_64",
            "--N", "192", "--arm", "LIN_ALT_g0.4", "--exit", "on", "--out-root", os.path.join(d, "out"), "--max-steps", "3",
            "--check"]
    sha_ss = SC.sha256(os.path.join(CODE, "j4_ss.py"))
    expect_exit(lambda: E.main(["ss"] + base), 2, "R-1 without S-fit's fit record (ss child)")
    os.makedirs(os.path.join(d, "done"))
    json.dump(dict(ok=True, r1_sha256=SC.sha256(p1)), open(os.path.join(d, E.R1_FIT_RECORD), "w"))
    for bad, what in ((["--variant", "T1"], "variant T1"), (["--variant", "off"], "variant off"),
                      (["--stencil", "C-2"], "stencil C-2"), (["--stencil", "A-L1"], "stencil A-L1"),
                      (["--child", "x"], "child x")):
        argv = list(base)
        argv[argv.index(bad[0]) + 1] = bad[1]
        try:
            E.main(["ss"] + argv)
        except SystemExit as ex:
            assert ex.code not in (0, None), what
        else:
            raise AssertionError("%s accepted" % what)
    got, orig_rc, orig_p = {}, SS.run_child, SS.parser
    SS.run_child = lambda a: got.update(vars(a)) or 0
    try:
        assert E.main(["ss"] + base) == 0
        assert SS.parser is orig_p                                            # restored after the call
    finally:
        SS.run_child = orig_rc
    assert (got["stencil"], got["variant"], got["child"], got["check"], got["cf"]) == ("R-1", "T3", "sc", True, d)
    assert "R-1" in SC.STENCILS and SS.parser is orig_p
    ap = SS.parser()
    assert [x.choices for x in ap._actions if x.dest == "stencil"][0] == ("A-L1", SC.LADDER)   # j4_ss's own, unchanged
    assert SC.sha256(os.path.join(CODE, "j4_ss.py")) == sha_ss
    # the smoke check of an F1T3 run (S-stop's smoke 2 conditions)
    rd = os.path.join(root, "t3run")
    os.makedirs(rd)
    good = dict(variant="T3", check=True, violations=0, gate_open_after_fire=0, after_fire_logged=4, schemes=1,
                counts=dict(theta_added=0, theta_removed=0, changed=0), cross_check=dict(ok=True, problems=[]))
    json.dump(good, open(os.path.join(rd, "sstop_variant.json"), "w"))
    assert SF.t3_check(rd)["ok"]
    for k, v in (("variant", "T1"), ("check", False), ("violations", 1), ("gate_open_after_fire", 1),
                 ("after_fire_logged", 0), ("counts", dict(theta_added=1)), ("cross_check", dict(ok=False))):
        json.dump(dict(good, **{k: v}), open(os.path.join(rd, "sstop_variant.json"), "w"))
        assert not SF.t3_check(rd)["ok"], k
    assert not SF.t3_check(os.path.join(root, "none"))["ok"]
    print("ok (8) F1T3 child: j4_sf_entry.py ss refuses R-1 without the fit record (exit 2), variants T1 / off, stencils "
          "C-2 / A-L1, a child other than sc; with R-1 + T3 it reaches j4_ss.main -> run_child with --check, j4_ss.parser's "
          "--stencil choices extended only for the call (restored; j4_ss.py's bytes unchanged); the smoke check of "
          "sstop_variant.json holds on S-stop's conditions and fails on each one broken")


def main():
    root = tempfile.mkdtemp(prefix="j4sf_test_")
    try:
        test_plan(root)
        test_guards(root)
        night, specs = test_fit(root)
        test_offline(root, night, specs)
        test_tables(root)
        test_slurm()
        test_check1_and_extend(root, night)
        test_ss_child(root)
        print("ALL OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
