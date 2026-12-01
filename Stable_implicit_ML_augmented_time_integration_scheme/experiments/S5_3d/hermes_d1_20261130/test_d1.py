"""test_d1.py -- tiny CPU tests of job D1's driver (d1_job.py), its child entry (d1_entry.py) and the smoke score
(d1_score.py).  Synthetic inputs only (a made-up census, 2^3 arrays, 10^3 prepared records); no solver, no GPU, no ORCD.
The REAL existing modules are used wherever they are pure python / numpy: bn_select + v2_stageb (select, tasks, index),
v2_job (phase B_select, gen_cmd, stat_ok), bn_khk (wrap), bn_lock_run (check_config, WP_CASES), bn_aprime
(lock_code_ok), j4_prep8 (the plan, as a child process), j4_data.seed_index, j4_cf (the LIN5 score).  What needs the
card is replaced by a stand-in IN THE TEST ONLY: v2_job.pack (writes gen_stat / index parts), the t2_prep 'case' child
(writes the prep csv), bn_aprime.case_inputs (the case folders live on ORCD).
    python test_d1.py"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import d1_job as D  # noqa: E402
import d1_entry as E  # noqa: E402

M = D.mods()
D.POLL_S = 0.01
KH48, TGV4, TGC, KH24 = D.ORDER
N_STEPS = (0, 6, 10, 15, 22)            # + three late steps per rung (the last 20 % of the window -> split SELECT)


# ------------------------------------------------------------------------------------------------ synthetic inputs
def crow(case, flow, k0, split, rung, n, kind):
    """one census steps.csv row (the columns of bn_census.STEP_COLS); kinds as test_v2_stageb's"""
    if kind == "S":
        cls, reason, rates, passes = "S", "theta", [None] + [0.8] * 11, 12
    elif kind == "M":
        cls, reason, rates, passes = "M", "theta", [None] + [0.6] * 7, 8
    elif kind == "L":
        cls, reason, rates, passes = "W", "pass_budget", [None] + [0.95] * 7, 8
    else:
        cls, reason, rates, passes = "W", "pass_budget", [None, 0.5, 0.97, 0.98], 4
    dof = [100.0 / (1 + i) for i in range(passes)]
    ks = [k for k, r in enumerate(rates) if k >= 2 and r is not None and 0.4 < r <= 2.5]
    return dict(case=case, flow=flow, kappa0=repr(k0), split=split, rung=str(rung), dt="0.01", n=str(n),
                t_mid=repr(1.2 + 0.01 * (n + 0.5)), third=str(1 + min(2, 3 * n // rung)), **{"class": cls},
                class_alt17=cls, passes=str(passes), reject_pass="", reason=reason, late_rate="", max_rate_from2="",
                w_kind="", gate_open_passes_G1_G5=str(len(ks)), gate_open_ks=json.dumps(ks), rates=json.dumps(rates),
                d_over_floor=json.dumps(dof), ch19_25_gate_open="[]")


def census_of(case, flow, k0, split, rungs):
    rows = []
    for rung in rungs:
        for i, n in enumerate(list(N_STEPS) + [rung // 2, rung - 20, rung - 3]):
            rows.append(crow(case, flow, k0, split, rung, n, "SMLE"[(i + rung) % 4]))
    return rows


def index_row(p, cls, split, flow, k0, i):
    """a record_index row (v2_stageb.INDEX_COLS) for one selected pass"""
    c, rung, n, k = p["case"], int(p["rung"]), int(p["n"]), int(p["k"])
    q = 0.35 + 0.05 * ((n + 3 * k + rung) % 16)
    return dict(rid="%s|%d|%d|%d|netoff|0" % (c, rung, n, k), case=c, kappa0=k0, flow=flow, rung=rung, dt=0.01, n=n,
                level="full", k=k, source="net-off", round=0, split=split, twin_class=cls, class_index_k=cls,
                class_count_k1=cls, twin_passes=8, twin_reject_pass="", q_phi=q, q_D=q, q_d=q, d_over_floor=50.0,
                D_over_floor=50.0, Dprev_over_floor=60.0, net_prev=0, ch19=-2.0, ch20=0.5, ch21=0.1, ch22=float(np.log10(q)),
                ch23=float(k), ch24=0.0, ch25=0.0, solve_tol=1e-12, ustar_residual_over_nu=5e-13, ustar_method="picard",
                label_rule="picard_converged", fallback_last3="", seed=1, sha256="%s-%d-%d-%d-%d" % (c, rung, n, k, i),
                c7_rel=1e-4, census_d_over_floor=50.0, step_file="steps/%s_N%04d_s%05d.npz" % (c, rung, n),
                rec_file="recs/%s_N%04d_s%05d_k%02d.npz" % (c, rung, n, k), net_sha256="", nonconverged=0, c8_off=0,
                fd_map_residual=5e-13, fd_map_residual_source="test", fd_off=0)


def make_night(root, name="night"):
    """a NIGHT with the inputs D1 reads, all synthetic: arm A (census with TGVk0p4_64 as TEST + another case, a
    record index), khk6 (three KH cases, split NEW), the TGC setup record, a prep column reference, a LIN5 file"""
    night = os.path.join(root, name)
    P = {k: os.path.join(root, name + "_" + k) for k in ("arma", "khk", "aprime", "tgc", "ref_prep")}
    P["lin_cf"] = os.path.join(night, "j4a", "cf")
    X = D.Ctx(night, "d1", P)
    cfg0 = json.load(open(os.path.join(D.BNV, "bn_config_khk.json")))
    rt, rk = M.BA.rungs_all(cfg0, "TGV"), M.BA.rungs_all(cfg0, "KH")
    os.makedirs(os.path.join(P["arma"], "data_r0"))
    D.write_csv(os.path.join(P["arma"], "census_v2_steps.csv"),
                census_of(TGV4, "TGV", 0.4, "TEST", rt) + census_of("TGVk0p1_64", "TGV", 0.1, "FIT", rt), M.BN.STEP_COLS)
    os.makedirs(os.path.join(P["khk"], "census"))
    D.write_csv(os.path.join(P["khk"], "census", "steps.csv"),
                sum((census_of(c, "KH", k, "NEW", rk) for c, k in ((KH48, 0.048), (KH24, 0.024), ("KHk0p006_64", 0.006))), []),
                M.BN.STEP_COLS)
    old, i = [], 0
    for c in ("TGVL_64", "TGVk0p8_64", "TGVk0p317_64", "KHr_64", "TGVk0p8_64", "TGVk0p252_64"):
        for n in (5, 6, 7):
            old.append(index_row(dict(case=c, rung=130, n=n + 10 * i, k=2), "S", "FIT", "TGV", "0.1", i))
            i += 1
    M.B.write_csv(os.path.join(P["arma"], "data_r0", "record_index.csv"), old, M.B.INDEX_COLS)
    os.makedirs(os.path.join(P["tgc"], "cases", "TGC_64"))
    json.dump(dict(complete=True, kappa0=1.242, words="synthetic"), open(os.path.join(P["tgc"], "cases", "TGC_64", "setup.json"), "w"))
    os.makedirs(P["ref_prep"])
    import t2_prep as TP
    D.write_csv(os.path.join(P["ref_prep"], "KHk0p0336_64.csv"), [], TP.PREP_COLS)
    os.makedirs(os.path.join(P["lin_cf"], "W"))
    np.savez(os.path.join(P["lin_cf"], "W", "LIN5.npz"), W=np.zeros((1, 5, 190)))
    return X, P


def fake_inputs(cfg):
    return {c: dict(reference="ref/%s.json" % c, reference_ok=True, setup=None, setup_ok=True, ok=True)
            for c in cfg["a_prime"]["case_roots"]}


class Env(object):
    """os.environ changes of one test, undone afterwards"""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        for k, v in self.kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **kw)
    return out, buf.getvalue()


# ------------------------------------------------------------------------------------------------ tests
def test_config():
    base_p = os.path.join(D.BNV, "bn_config_khk.json")
    sha0 = D.sha_file(base_p)
    base = json.load(open(base_p))
    v2 = json.load(open(os.path.join(D.BNV, "bn_config_v2.json")))
    c = D.build_config(D.default_paths("/n"))
    assert D.config_text(c) == D.config_text(D.build_config(D.default_paths("/n")))
    assert set(c) - set(base) == {"d1"} and D.sha_file(base_p) == sha0 == D.KHK_SHA
    # TO_LANE_033 point 1: the census config of the KH cases (khk) against arm A's (v2): only the block 'khk' is added
    assert [(p, a) for p, a, _b in D.config_diff(v2, base)] == [("khk", "<absent>")]
    ok, rec = D.config_checks(c)
    assert ok and [x["key"] for x in rec["khk_vs_v2"]] == ["khk"] and not rec["d1_vs_khk_not_allowed"]
    assert sorted(x["key"] for x in rec["d1_vs_khk"]) == sorted(D.D1_DIFF_OK)
    d = {x["key"]: (x["bn_config_khk"], x["d1_config"]) for x in rec["d1_vs_khk"]}
    assert d["quotas.fit_per_case_per_round.M"] == (150, 75) and d["quotas.fit_per_case_per_round.S"] == (200, 100)
    assert d["quotas.fit_per_case_per_round.L"] == (150, 75) and d["stage_b.min_distinct_steps_per_cell"] == (100, 50)
    bad = json.loads(json.dumps(c))
    bad["gate"]["G3_q_lower"] = 0.5                         # a scheme key that differs is not allowed (stage refuses)
    bad["twin"]["pass_cap"] = 61
    okb, recb = D.config_checks(bad)
    assert not okb and recb["d1_vs_khk_not_allowed"] == ["gate.G3_q_lower", "twin.pass_cap"]
    for k in ("gate", "classes", "classes_alt17", "twin", "floor_over_nu", "pass_cap", "stage_c", "stage_d", "split",
              "ladders", "eval_extra_rungs", "checks", "use_nn1", "selection", "khk"):
        assert c[k] == base[k], k
    assert c["quotas"]["select"] == base["quotas"]["select"] and c["stage_b"]["seed"] == base["stage_b"]["seed"]
    assert c["stage_b"]["drop_first_steps"] == base["stage_b"]["drop_first_steps"]
    q = c["d1"]["quota"]
    assert q["fit_per_case_per_round"] == dict(M=75, S=100, L=75, E=75) and q["E_quota"] == 75 == D.half(M.B.E_QUOTA)
    assert q["full"] == dict(fit_per_case_per_round=dict(M=150, S=200, L=150, E=150), min_distinct_steps_per_cell=100)
    assert (D.half(150), D.half(75), D.half(17), D.half(1)) == (75, 38, 9, 1)             # rounded up
    add = set(c["a_prime"]["case_roots"]) - set(base["a_prime"]["case_roots"])
    assert add == {KH48, KH24, TGC}
    assert {k: v for k, v in c["a_prime"].items() if k != "case_roots"} == {k: v for k, v in base["a_prime"].items() if k != "case_roots"}
    assert all(c["a_prime"]["case_roots"][k] == v for k, v in base["a_prime"]["case_roots"].items())
    r = c["a_prime"]["case_roots"]
    assert r[KH48]["LTJ_CASE_ROOT"].endswith("inloop1/khk6_1/cases") and r[TGC]["LTJ_CASE_ROOT"].endswith("hermlocked3d/run_1/cases")
    assert r[TGC]["HL_PRICE_TABLE"].endswith("inputs/v2/TGC_64.json")
    assert [x["case"] for x in c["d1"]["cases"]] == list(D.ORDER)
    assert M.BL.check_config(c) == (True, [])
    print("ok config: bn_config_khk.json (sha unchanged; == bn_config_v2.json + block khk) + case roots of %s + half "
          "quotas (M 75, S 100, L 75, E 75, 50 steps per cell) + block d1; every scheme key equal; a changed scheme "
          "key is refused; deterministic; lock6 / no NN1" % sorted(add))



def test_stage(X, P):
    src = [os.path.join(P["arma"], "census_v2_steps.csv"), os.path.join(P["khk"], "census", "steps.csv")]
    sh = [D.sha_file(p) for p in src]
    ci = M.BA.case_inputs
    M.BA.case_inputs = fake_inputs
    try:
        rc, _ = quiet(D.stage, X)
        assert rc == 0, json.dumps(D.rjson(D.marker(X, "stage")), indent=1)[:3000]
        rc2, _ = quiet(D.stage, X)                         # a second run keeps the same files (never overwritten)
        assert rc2 == 0 and D.rjson(D.marker(X, "stage"))["config_file"] == "kept"
    finally:
        M.BA.case_inputs = ci
    assert [D.sha_file(p) for p in src] == sh              # the sources are untouched
    rows = D.read_csv(X.p("inputs", "census_base_steps.csv"))
    assert D.header_of(X.p("inputs", "census_base_steps.csv")) == list(M.BN.STEP_COLS) + ["split_orig"]
    assert {r["case"] for r in rows} == {KH48, TGV4, KH24}             # only D1's cases; TGVk0p1_64 / KHk0p006_64 left out
    assert {r["split"] for r in rows} == {"FIT"}
    assert {(r["case"], r["split_orig"]) for r in rows} == {(KH48, "NEW"), (KH24, "NEW"), (TGV4, "TEST")}
    n_src = sum(1 for p in src for r in D.read_csv(p) if r["case"] in (KH48, TGV4, KH24))
    assert len(rows) == n_src
    orig = {(r["case"], r["rung"], r["n"]): r for p in src for r in D.read_csv(p)}
    for r in rows:                                          # every other column is the source's
        o = orig[(r["case"], r["rung"], r["n"])]
        assert all(r[k] == o[k] for k in M.BN.STEP_COLS if k != "split")
    st = D.rjson(D.marker(X, "stage"))
    assert st["ok"] and st["lock_code_ok"] and st["tgc"]["ok"] and st["census_ok"]
    sha = D.rjson(X.p("inputs", "INPUTS_SHA256.json"))
    assert sha["census_khk6"]["sha256"] == sh[1] and sha["d1_config"]["sha256"] == X.cfg["_sha256"]
    assert open(X.cfgp + ".sha256").read().split()[0] == X.cfg["_sha256"]
    print("ok stage / census copy: %d rows of the three cases with a census, split FIT, split_orig NEW / TEST, other "
          "columns and the source files unchanged; config + sha written once; lock code by sha" % len(rows))
    return rows


def test_select_rules(X, rows):
    cfg = dict(X.cfg, _path=X.cfgp)
    tmp = X.p("t_sel")
    cs = D.census_cols()
    D.write_csv(os.path.join(tmp, "all.csv"), rows, cs)
    D.write_csv(os.path.join(tmp, "kh.csv"), [r for r in rows if r["case"] == KH48], cs)
    D.write_csv(os.path.join(tmp, "orig.csv"), [dict(r, split=r["split_orig"]) for r in rows if r["case"] == TGV4], cs)
    (_s, pa, _f), _ = quiet(M.B.select, cfg, os.path.join(tmp, "all.csv"), os.path.join(tmp, "A"))
    (_s, pk, _f), _ = quiet(M.B.select, cfg, os.path.join(tmp, "kh.csv"), os.path.join(tmp, "K"))
    (so, po, _f), _ = quiet(M.B.select, cfg, os.path.join(tmp, "orig.csv"), os.path.join(tmp, "O"))
    key = lambda p: (p["case"], p["rung"], p["n"], p["k"], p["pick"], p["split"], p["class"])     # noqa: E731
    assert sorted(map(key, pk)) == sorted(key(p) for p in pa if p["case"] == KH48) and len(pk) > 20
    sa = D.read_csv(os.path.join(tmp, "A", "selected_steps.csv"))
    sk = D.read_csv(os.path.join(tmp, "K", "selected_steps.csv"))
    assert [dict(r) for r in sk] == [dict(r) for r in sa if r["case"] == KH48]       # the draw of a case: its own rows only
    assert so == [] and po == []                           # with the original label TEST nothing is drawn
    assert {p["pick"] for p in pa} == {"first", "random"} and {p["split"] for p in pa} == {"FIT", "SELECT"}
    rung, ns, why = D.smoke_pick(pa, KH48, X.d1()["smoke"]["max_march_steps"])
    assert (rung, ns) == (151, [6, 10]), (rung, ns, why)   # fit step 6 and held step 10 both hold first + later
    assert D.smoke_pick(pa, KH48, 8)[0] is None            # below n 8 there is no held step: no rung, the smoke fails
    hand = [dict(case="c", rung="200", n=str(n), pick=pk_) for n, pk_ in ((7, "first"), (7, "random"), (10, "first"))] + \
           [dict(case="c", rung="300", n=str(n), pick=pk_) for n in (5, 6) for pk_ in ("first", "random")]
    assert D.smoke_pick(hand, "c", 80)[:2] == (300, [5, 6])       # rung 200 has no later record on a held step
    shutil.rmtree(tmp)
    print("ok selection: a case's draw does not depend on the other cases in the census (KH alone == KH inside the "
          "copy); label TEST draws nothing; smoke rung rule -> rung %d steps %s" % (rung, ns))

def test_half_quota(root, X):
    """TO_LANE_033 section 1 on a census large enough for the quotas to bind (4 rungs x 400 steps, 4 classes)"""
    rows = []
    for rung in (151, 160, 320, 640):
        for n in range(400):
            rows.append(crow(KH48, "KH", 0.048, "FIT", rung, n, "SMLE"[(n + rung) % 4]))
    cen = os.path.join(root, "half_census.csv")
    D.write_csv(cen, rows, D.census_cols())
    cfg_h = dict(X.cfg, _path=X.cfgp)
    cfg_f = dict(json.load(open(os.path.join(D.BNV, "bn_config_khk.json"))), _path="khk")
    with D.quota_setting(X):
        assert M.B.E_QUOTA == 75
        (sh, ph, _f), _ = quiet(M.B.select, cfg_h, cen, os.path.join(root, "sel_half"))
    assert M.B.E_QUOTA == 150
    (sf, pf, _f), _ = quiet(M.B.select, cfg_f, cen, os.path.join(root, "sel_full"))
    key = lambda r: (r["rung"], r["n"])                    # noqa: E731
    for cls in "MSLE":
        h = sorted((r for r in sh if r["class"] == cls and r["split"] == "FIT"), key=lambda r: int(r["draw_order"]))
        f = sorted((r for r in sf if r["class"] == cls and r["split"] == "FIT"), key=lambda r: int(r["draw_order"]))
        assert (len(f), len(h)) == (100, 50), (cls, len(f), len(h))
        assert [key(r) for r in h] == [key(r) for r in f[:50]]          # the half draw = the first half of the full draw
        nh = sum(1 for p in ph if p["class"] == cls and p["split"] == "FIT")
        nf = sum(1 for p in pf if p["class"] == cls and p["split"] == "FIT")
        assert (nf, nh) == ((200, 100) if cls == "S" else (150, 75)), (cls, nf, nh)
    kp = lambda p: (p["rung"], p["n"], p["k"], p["pick"], p["split"], p["class"])     # noqa: E731
    assert set(map(kp, ph)) <= set(map(kp, pf))            # every half-quota record is a full-quota record
    assert {r["rung"] for r in sh} == {"151", "160", "320", "640"}      # every census rung kept
    sel_h = [r for r in sh if r["split"] == "SELECT"]
    sel_f = [r for r in sf if r["split"] == "SELECT"]
    assert sorted(map(key, sel_h)) == sorted(map(key, sel_f)) and sel_h          # the SELECT tail is not a FIT quota
    per_rung = {g: (sum(1 for r in sf if r["rung"] == g and r["split"] == "FIT"), sum(1 for r in sh if r["rung"] == g and r["split"] == "FIT"))
                for g in ("151", "160", "320", "640")}
    assert sum(v[1] for v in per_rung.values()) == 200 and sum(v[0] for v in per_rung.values()) == 400
    dq = json.load(open(os.path.join(root, "sel_half", "cfg_v2_stageb.json")))
    assert dq["quotas"]["fit_per_case_per_round"] == dict(M=75, S=100, L=75, E=75) and dq["stage_b"]["min_distinct_steps_per_cell"] == 50
    print("ok half quotas: per (case, class) cell 50 steps (full 100) and 75 / 100 / 75 / 75 records (full 150 / 200 / "
          "150 / 150), the first half of the full draw; every rung kept; per rung (full, half) FIT steps %s" % per_rung)



def tgc_census(X, ok=True):
    out = X.p("census_tgc", "census")
    os.makedirs(out, exist_ok=True)
    D.write_csv(os.path.join(out, "steps.csv"), census_of(TGC, "TGV", 1.242, "NEW", M.BA.rungs_all(X.cfg, "TGV")), M.BN.STEP_COLS)
    D.mark(X, "census_tgc", dict(status="ok" if ok else "dropped", why="test"))


def test_tgc_path(root, X):
    assert E.route(M.BL) == ("TGVL_64", "KHr_64", TGC) and E.route(M.BL).count(TGC) == 1      # in memory, idempotent
    src = open(os.path.join(D.BNV, "bn_lock_run.py")).read()
    assert 'WP_CASES = ("TGVL_64", "KHr_64")' in src                                            # the file is unchanged
    assert 'if a.case in WP_CASES:' in src and "rc = D.run(ns)" in src
    probe = os.path.join(root, "probe.py")
    open(probe, "w").write("import sys\nsys.path.insert(1, %r)\nimport bn_lock_run\nprint('WP', bn_lock_run.WP_CASES, "
                           "sys.argv[1:], __name__)\n" % D.BNV)
    o1 = subprocess.run([sys.executable, "-B", D.ENTRY, probe, "a", "b"], capture_output=True, text=True)
    o0 = subprocess.run([sys.executable, "-B", probe, "a", "b"], capture_output=True, text=True)
    assert o1.returncode == 0 and TGC in o1.stdout and "['a', 'b'] __main__" in o1.stdout, o1.stdout + o1.stderr
    assert o0.returncode == 0 and TGC not in o0.stdout
    fd = os.path.join(root, "fake_bl")
    os.makedirs(fd)
    open(os.path.join(fd, "bn_lock_run.py"), "w").write(
        "import sys\nWP_CASES = ('TGVL_64', 'KHr_64')\n\ndef main(argv=None):\n    print('routed', 'TGC_64' in WP_CASES, argv)\n"
        "    return 6\n\nif __name__ == '__main__':\n    sys.exit(main())\n")
    o2 = subprocess.run([sys.executable, "-B", D.ENTRY, os.path.join(fd, "bn_lock_run.py"), "run", "--N", "123"],
                        capture_output=True, text=True)
    assert o2.returncode == 6 and "routed True ['run', '--N', '123']" in o2.stdout, o2.stdout + o2.stderr
    cmd = D.tgc_lock_cmd(X, 123, "R", 3)
    assert cmd[2] == D.ENTRY and cmd[3].endswith("bn_lock_run.py") and cmd[-2:] == ["--max-steps", "3"] and TGC in cmd
    assert D.tgc_rungs(X) == [123, 130, 138, 147, 156, 165, 175, 184, 200, 220, 260, 520]
    # the decision at run time: in the plan unless dropped at launch, by the stage check, or by its census
    assert D.tgc_state(X)[0] and D.live_cases(X) == list(D.ORDER) and D.live_cases(X, need_census=True) == [KH48, TGV4, KH24]
    with Env(D1_TGC="0"):
        assert D.tgc_state(X) == (False, "dropped at launch (D1_TGC=0)") and D.live_cases(X) == [KH48, TGV4, KH24]
        rc, out = quiet(D.census_tgc, X)                   # writes the drop, launches nothing, never stops the job
        assert rc == 0 and "TGC_64 DROPPED" in out and D.rjson(D.marker(X, "census_tgc"))["status"] == "dropped"
    assert not D.tgc_state(X)[0] and "census" in D.tgc_state(X)[1]      # a recorded drop is final
    os.remove(D.marker(X, "census_tgc"))
    st = D.rjson(D.marker(X, "stage"))
    D.wjson(D.marker(X, "stage"), dict(st, tgc=dict(st["tgc"], ok=False)))
    assert not D.tgc_state(X)[0] and "stage" in D.tgc_state(X)[1]
    D.wjson(D.marker(X, "stage"), st)
    assert D.tgc_state(X)[0]
    print("ok TGC_64 path: d1_entry routes it to hl_driver.run in memory (import hook for v2_stageb / t2_prep children, "
          "direct import for bn_lock_run.py); bn_lock_run.py unchanged; dropped by D1_TGC=0 / stage / census, the "
          "other three stay")


def test_select(X):
    tgc_census(X)
    (rc), _ = quiet(D.select, X)
    assert rc == 0
    cen = D.read_csv(X.p("inputs", "census_v2_steps.csv"))
    assert [c for i, c in enumerate(r["case"] for r in cen) if i == 0 or cen[i - 1]["case"] != c] == list(D.ORDER)
    assert {(r["split"], r["split_orig"]) for r in cen if r["case"] == TGC} == {("FIT", "NEW")}
    assert open(X.p("inputs", "census_v2_steps.csv"), newline="").read() == open(os.path.join(X.run, "census_v2_steps.csv"), newline="").read()
    for c in D.ORDER:
        assert D.done(X, "select_%s" % c), c
    m = D.rjson(D.marker(X, "select"))
    assert m["ok"] and m["cases"] == list(D.ORDER) and all(v["first"] > 0 and v["later"] > 0 for v in m["per_case"].values())
    assert D.selected_cases(X) == list(D.ORDER)
    assert m["quota_settings_in_selection"] and m["earlier_selection_identical"] is None and m["smoke_selection_identical"]
    z = m["size_check"]["cases"][KH48]
    v = m["per_case"][KH48]
    assert abs(z["generation_gb"] - round((v["records"] * 52.4 + v["steps"] * 94.4) / 1e3, 2)) < 1e-9
    assert abs(z["prep_gb"] - round(v["records"] * 30.4 / 1e3, 2)) < 1e-9 and m["size_check"]["budget_gb"] is None
    assert v["census_rungs"] == sorted(int(r) for r in v["steps_by_rung"]) and len(v["census_rungs"]) == 12      # every rung kept
    pl = [r for r in D.read_csv(X.p("report", "selection_first_k.csv")) if r["set"] == "all"]
    assert [r["case"] for r in pl] == list(D.ORDER) and all(int(r["first_total"]) == m["per_case"][r["case"]]["first"] for r in pl)
    assert all(int(r["first_k2"]) + int(r["first_k3"]) + int(r["first_kge4"]) == int(r["first_total"]) for r in pl)
    print("ok select: census copy of the four cases in the order of value (TGC_64's rows relabelled), v2_job B_select, "
          "one marker per case: %s" % {c: v["records"] for c, v in m["per_case"].items()})


def good_stat(X, case, rung, sel=None, data=None):
    """what a finished generation task leaves: gen_stat (good by v2_job.stat_ok), its index part, tiny arrays"""
    sel, data = sel or X.sel, data or X.data
    ps = [p for p in D.read_csv(os.path.join(sel, "selected_passes_netoff.csv")) if p["case"] == case and int(p["rung"]) == rung]
    st = {(s["rung"], s["n"]): s for s in D.read_csv(os.path.join(sel, "selected_steps.csv")) if s["case"] == case}
    rows = []
    for i, p in enumerate(ps):
        s = st[(p["rung"], p["n"])]
        r = index_row(p, s["class"], s["split"], s["flow"], s["kappa0"], i)
        rows.append(r)
        for f, arr in ((r["step_file"], dict(w=np.ones(5))), (r["rec_file"], dict(u=np.zeros((5, 2, 2, 2))))):
            fp = os.path.join(data, f)
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            if not os.path.exists(fp):
                np.savez(fp, **arr)
    M.B.write_csv(os.path.join(data, "index_parts", "%s_N%04d.csv" % (case, rung)), rows, M.B.INDEX_COLS)
    D.wjson(os.path.join(data, "gen_stat", "%s_N%04d.json" % (case, rung)),
            dict(case=case, rung=rung, rc_twin=5, wall_twin_s=1.0, want_steps=len({p["n"] for p in ps}),
                 got_steps=len({p["n"] for p in ps}), identity_bad=[], target_fail=[], n_records=len(rows),
                 peak_bytes=2.5e9, target_fail_frac=0.0))


class Proc(object):
    def __init__(self, rc):
        self.returncode = rc

    def poll(self):
        return self.returncode


def prep_stand_in(launched, fail=()):
    """the t2_prep 'case' child replaced: writes prep/<case>.csv (+ .json) from the plan's index.csv, or fails"""
    def launch(cmd, env, fh, cwd):
        run, case = cmd[cmd.index("--run") + 1], cmd[cmd.index("--case") + 1]
        which = os.path.basename(os.path.dirname(run))
        launched.append((case, which, cmd, env))
        if (case, which) in fail:
            return Proc(6)
        rows = D.read_csv(os.path.join(run, "index.csv"))
        D.write_csv(os.path.join(run, "prep", "%s.csv" % case), rows, ["rid", "case", "N", "step", "k", "split", "row", "q_k"])
        D.wjson(os.path.join(run, "prep", "%s.json" % case), dict(case=case, n=len(rows), written=len(rows), build_s=1.0, wall_s=2.0))
        return Proc(0)
    return launch


def test_smoke_flow(X):
    """the smoke stage's own path (selection of one case -> one rung, a few steps -> generation -> index -> prep first
    and later -> score -> identity.json), with the three children that need the card / the real arrays replaced"""
    S = X.p("smoke")
    g0, c0 = D.gen_one, D.call_log
    launched, state = [], dict(score_ok=False, gen_ok=False, gen_calls=0)

    def gen_one(X_, run, sel, data, case, rung, log):
        state["gen_calls"] += 1
        cmd = M.VJ.gen_cmd(X_.ns(run), case, rung, data, sel=sel)
        assert cmd[3] == "entry" and cmd[cmd.index("--census") + 1] == os.path.join(run, "census_v2_steps.csv")
        if not state["gen_ok"]:
            return 5, {}, False, 1.0, cmd
        good_stat(X_, case, rung, sel, data)
        sp = os.path.join(data, "gen_stat", "%s_N%04d.json" % (case, rung))
        return 0, D.rjson(sp), M.VJ.stat_ok(sp), 1.0, cmd

    def call_log(cmd, log, env=None, cwd=None):
        if cmd[2] != D.SCORE:
            return c0(cmd, log, env=env, cwd=cwd)
        state["score_cmd"] = cmd
        out = cmd[cmd.index("--out") + 1]
        ok = state["score_ok"]
        D.wjson(out, dict(ok=ok, gate_columns_ok=True, gate_finite_ok=ok, n_records=4, reported=[dict(case="all", n=4)]))
        return (0 if ok else 5), 0.1
    D.gen_one, D.call_log = gen_one, call_log
    try:
        rc, _ = quiet(D.smoke, X, prep_stand_in(launched))
        assert rc == D.RC_SMOKE and not D.done(X, "smoke") and not launched         # generation failed: nothing after it
        pl = D.rjson(os.path.join(S, "plan.json"))
        assert (pl["case"], pl["rung"], pl["steps"]) == (KH48, 151, [6, 10])
        ss = D.read_csv(os.path.join(S, "run", "sel", "selected_steps.csv"))
        sp = D.read_csv(os.path.join(S, "run", "sel", "selected_passes_netoff.csv"))
        assert {(r["case"], r["rung"]) for r in ss + sp} == {(KH48, "151")} and sorted({int(r["n"]) for r in sp}) == [6, 10]
        assert len(sp) == 4 and sorted(p["pick"] for p in sp) == ["first", "first", "random", "random"]
        assert {r["case"] for r in D.read_csv(os.path.join(S, "run", "census_v2_steps.csv"))} == {KH48}
        state["gen_ok"] = True
        rc, _ = quiet(D.smoke, X, prep_stand_in(launched))
        assert rc == D.RC_SMOKE and not D.done(X, "smoke")                           # the score's gate failed -> exit 5
        assert [(c, w) for c, w, _c, _e in launched] == [(KH48, "first"), (KH48, "later")]
        sc = state["score_cmd"]
        assert sc[sc.index("--cf") + 1] == X.d1()["lin_cf"] and sc[sc.index("--ref-prep") + 1] == X.d1()["ref_prep"]
        assert [x for x in sc if x.endswith("=first") or x.endswith("=later")] == [
            os.path.join(S, "prep", "first", KH48) + "=first", os.path.join(S, "prep", "later", KH48) + "=later"]
        for w, n in (("first", 2), ("later", 2)):
            assert len(D.read_csv(os.path.join(S, "prep", w, KH48, "index.csv"))) == n
        assert len(D.read_csv(os.path.join(S, "run", "data_s", "record_index.csv"))) == 4
        state["score_ok"] = True
        n_gen = state["gen_calls"]
        del launched[:]
        rc, _ = quiet(D.smoke, X, prep_stand_in(launched))
        m = D.rjson(D.marker(X, "smoke"))
        assert rc == 0 and D.done(X, "smoke") and state["gen_calls"] == n_gen and not launched     # resumed, not redone
        assert m["peak_bytes"] == 2.5e9 and m["gate_finite"] and m["index_ok"] and m["prep_ok"]
        assert sc[sc.index("--census") + 1] == os.path.join(S, "run", "census_v2_steps.csv")
        assert sc[sc.index("--config") + 1] == os.path.join(S, "run", "sel", "cfg_v2_stageb.json")
        dq = json.load(open(sc[sc.index("--config") + 1]))["quotas"]["fit_per_case_per_round"]
        assert dq == dict(M=75, S=100, L=75, E=75) and M.B.E_QUOTA == 150       # halved in the selection; module restored
        sm_ct = D.read_csv(X.p("report", "smoke_record_counts_by_iter_k_band.csv"))
        assert sum(int(r["total"]) for r in sm_ct) == 4 and {r["laptop_copy_dir"] for r in sm_ct} == {"d1_smoke_prep_first", "d1_smoke_prep_later"}
        assert os.path.exists(X.p("report", "smoke_first_gate_open_k_share.csv"))
        assert not os.path.exists(X.data) and not os.path.exists(X.sel)             # the smoke writes only under smoke/
    finally:
        D.gen_one, D.call_log = g0, c0
    print("ok smoke stage: %s rung %d steps %s (2 first + 2 later records) through generation, index, prep first / "
          "later and the score; a failed generation or a failed gate gives exit 5; resume redoes nothing" % (
              pl["case"], pl["rung"], pl["steps"]))


def test_bsmoke(X):
    ph = M.VJ.phase
    seen = {}

    def phase(a, cfg, p):
        seen.update(p=p, run=a.run, cases={r["case"] for r in D.read_csv(os.path.join(a.run, "census_v2_steps.csv"))})
        return seen["rc"], dict(picks=seen["picks"], tasks=seen["tasks"], labelled_by_class=seen["lab"], peak_bytes=3.0e9)
    M.VJ.phase = phase
    mk = os.path.join(X.run, "done", "B_smoke.json")
    try:
        # class F has no candidate step in these cases: v2_job's own verdict is 5; D1 reads it as reported, not gating
        seen.update(rc=5, picks=dict(F=None, M=(KH48, 151, 6), S=(TGV4, 123, 6), L=(KH48, 160, 6), E=(KH24, 151, 10)),
                    tasks=[dict(case=KH48, rung=151, rc=0), dict(case=TGV4, rung=123, rc=0)], lab=dict(M=1, S=1, L=1, E=1))
        rc, _ = quiet(D.bsmoke, X)
        b = D.rjson(mk)
        assert rc == 0 and b["d1_ok"] and b["classes_without_candidate"] == ["F"] and b["v2_job_rc"] == 5
        assert b["peak_bytes"] == 3.0e9 and b["peak_bytes_smoke_rung"] == 2.5e9      # the larger of the two peaks
        assert seen["p"] == "B_smoke" and seen["run"] == X.p("run_bsmoke") and seen["cases"] == {KH48, TGV4, KH24}
        seen.clear()
        assert quiet(D.bsmoke, X)[0] == 0 and not seen                               # done: not run again
        os.remove(mk)
        seen.update(rc=5, picks=dict(F=None, M=(KH48, 151, 6)), tasks=[dict(case=KH48, rung=151, rc=7)], lab=dict(M=1))
        assert quiet(D.bsmoke, X)[0] == D.RC_SMOKE and not D.rjson(mk)["d1_ok"]      # a task failed
        os.remove(mk)
        seen.update(rc=5, picks=dict(M=(KH48, 151, 6), S=(KH48, 151, 10)), tasks=[dict(case=KH48, rung=151, rc=0)], lab=dict(M=1))
        assert quiet(D.bsmoke, X)[0] == D.RC_SMOKE                                    # a class with a candidate got no label
        os.remove(mk)
    finally:
        M.VJ.phase = ph
    print("ok B_smoke reading: run in run_bsmoke/ on the census without TGC_64; a class with no candidate step is "
          "reported, a failed task or an unlabelled class with a candidate stops (rc 5); peak = max(B_smoke, smoke rung)")


def test_gen(X):
    ns = X.ns()
    c1 = M.VJ.gen_cmd(ns, KH48, 151, X.data)
    c2 = M.VJ.gen_cmd(ns, TGV4, 123, X.data)
    c3 = M.VJ.gen_cmd(ns, TGC, 123, X.data)
    c4 = M.VJ.gen_cmd(ns, KH24, 151, X.data, sel="S")
    for c in (c1, c4):                                      # the new KH labels: through `bn_khk.py entry`
        assert c[1] == "-B" and c[2] == os.path.join(D.BNV, "bn_khk.py") and c[3] == "entry" and c[4].endswith("v2_stageb.py") and c[5] == "gen"
    assert c2[2].endswith("v2_stageb.py") and c2[3] == "gen" and "entry" not in c2     # a stock label: unchanged
    assert c2 == M.VJ.gen_cmd._orig(ns, TGV4, 123, X.data)
    assert c3[2] == D.ENTRY and c3[3].endswith("v2_stageb.py") and c3[4] == "gen"
    assert c1[c1.index("--config") + 1] == X.cfgp and c1[c1.index("--data") + 1] == X.data
    assert c1[c1.index("--census") + 1] == os.path.join(X.run, "census_v2_steps.csv") and c4[c4.index("--sel") + 1] == "S"
    assert D.prep_cmd(X, "D", "R", KH48)[2:5] == [os.path.join(D.BNV, "bn_khk.py"), "entry", os.path.join(D.T2, "t2_prep.py")]
    assert D.prep_cmd(X, "D", "R", TGV4)[2] == os.path.join(D.T2, "t2_prep.py") and D.prep_cmd(X, "D", "R", TGC)[2] == D.ENTRY
    T = D.gen_tasks(X)
    pr = D.prio_tasks(T, list(D.ORDER))
    assert [c for i, c in enumerate(t[0] for t in pr) if i == 0 or pr[i - 1][0] != c] == list(D.ORDER)
    assert sorted((t[0], t[1], t[3], t[4]) for t in pr) == sorted((t[0], t[1], t[3], t[4]) for t in T)
    assert all(a[2] >= b[2] for a, b in zip(pr, pr[1:]))
    # per-case done markers and resume, with a stand-in for v2_job.pack (the card): segment 1 completes two cases and
    # is stopped by the byte budget inside the third; segment 2 completes the rest
    seen = []

    def pack1(a, cfg, data):
        t = M.B.tasks(os.path.join(a.run, "sel"))
        seen.append([x[0] for x in t])
        # budget 180 GB, reserve 12 x 4 + 5: four shares of 31.75 GB; nothing written yet -> margin = 180 - 127
        assert float(os.environ["V2_GEN_MARGIN_GB"]) == 53.0 and os.environ["HL_NPROC_MAX"] == "9"
        assert [c for i, c in enumerate(x[0] for x in t) if i == 0 or t[i - 1][0] != c] == list(D.ORDER)
        for c, r, _mx, _n, _p in t:
            if c in (KH48, TGV4):
                good_stat(X, c, r)
            elif c == TGC and r == 123:
                D.wjson(os.path.join(data, "gen_stat", "%s_N%04d.json" % (c, r)), dict(case=c, rung=r, budget_stop=dict(why="cap")))
        return 1

    def pack2(a, cfg, data):
        for c, r, _mx, _n, _p in M.B.tasks(os.path.join(a.run, "sel")):
            if not M.VJ.stat_ok(os.path.join(data, "gen_stat", "%s_N%04d.json" % (c, r))):
                good_stat(X, c, r)
        seen.append("pack2")
        return 0
    with Env(V2_GEN_FREE_GB=None, V2_GEN_MARGIN_GB=None, HL_NPROC_MAX=None):
        rc, out = quiet(D.gen, X, pack1)
        assert rc == D.RC_CHECK and "V2_GEN_FREE_GB unset" in out and not seen     # no free-space figure, no generation
    D.wjson(os.path.join(X.run, "done", "B_smoke.json"), dict(d1_ok=True, peak_bytes=2.5e9))     # the card smoke: not here
    with Env(V2_GEN_FREE_GB="180", V2_GEN_MARGIN_GB=None, HL_NPROC_MAX=None, D1_RESERVE_GB=None):
        rc, _ = quiet(D.gen, X, pack1)
        assert rc == D.RC_BUDGET and D.gen_done_cases(X) == [KH48, TGV4]
        assert not D.done(X, "gen_%s" % TGC) and not D.done(X, "gen_%s" % KH24)
        g = D.rjson(D.marker(X, "gen"))
        assert g["complete"] == [KH48, TGV4] and g["per_case"][TGC]["budget_stops"] == 1 and not g["ok"]
        assert M.B.tasks.__name__ == "tasks" and not hasattr(M.B.tasks, "_orig")           # v2_stageb.tasks restored
        t0 = os.path.getmtime(D.marker(X, "gen_%s" % KH48))
        rc, _ = quiet(D.gen, X, pack2)
        assert rc == 0 and D.gen_done_cases(X) == list(D.ORDER) and os.path.getmtime(D.marker(X, "gen_%s" % KH48)) == t0
        n = len(seen)
        rc, _ = quiet(D.gen, X, pack2)                     # everything complete: the pool is not started again
        assert rc == 0 and len(seen) == n
        b = D.rjson(D.marker(X, "gen"))["packs"][0]["budget"]
        w = M.VB.run_bytes(X.run) / 1e9                    # the allowance is absolute: what is written counts
        assert abs(b["allowance_gb"] - 127.0) < 1e-9 and b["share_gb_per_case"] == 31.75 and 0 < b["written_gb"] <= w
        assert abs(float(b["V2_GEN_MARGIN_GB"]) - (180.0 - (127.0 - b["written_gb"]))) < 1e-9
        with Env(D1_RESERVE_GB="179.99999"):               # the allowance is used up: nothing is started (rc 8)
            os.remove(D.marker(X, "gen_%s" % KH24))
            os.remove(os.path.join(X.data, "gen_stat", "%s_N0151.json" % KH24))
            rc, out = quiet(D.gen, X, pack2)
            assert rc == D.RC_BUDGET and len(seen) == n and "used up" in out
        rc, _ = quiet(D.gen, X, pack2)
        assert rc == 0 and D.gen_done_cases(X) == list(D.ORDER)
    print("ok generation: KH children start through `bn_khk.py entry`, TGVk0p4_64 unchanged, TGC_64 through d1_entry; "
          "tasks ordered by the value of their case; one done marker per case; budget stop -> rc 8 and resume")

def test_tgc_beside_generation(root):
    """TO_LANE_033 section 3 / point 6: the census of TGC_64 beside the generation of the other cases, then its own
    selection and generation; its budget share is used by nobody else"""
    X, P = make_night(root, "night2")
    ci = M.BA.case_inputs
    M.BA.case_inputs = fake_inputs
    try:
        assert quiet(D.stage, X)[0] == 0
    finally:
        M.BA.case_inputs = ci
    assert quiet(D.select, X)[0] == 0 and D.selected_cases(X) == [KH48, TGV4, KH24]
    ps0 = D.read_csv(os.path.join(X.sel, "selected_passes_netoff.csv"))
    D.wjson(os.path.join(X.run, "done", "B_smoke.json"), dict(d1_ok=True, peak_bytes=2.5e9))
    ts, ct = D.tgc_smoke, D.census_tgc
    ev = []

    class Child(object):
        def __init__(self, ok):
            self.ok = ok

        def wait(self):
            ev.append("census waited")
            tgc_census(X, self.ok)
            return 0

    def spawn_ok(X_, k):
        ev.append("census spawned k=%d" % k)
        return Child(True)

    def pack(a, cfg, data):
        t = M.B.tasks(os.path.join(a.run, "sel"))
        ev.append("pack %s n=%s margin=%s" % (sorted({x[0] for x in t}, key=D.ORDER.index), os.environ["HL_NPROC_MAX"],
                                                os.environ["V2_GEN_MARGIN_GB"]))
        for c, r, _mx, _n, _p in t:
            if not M.VJ.stat_ok(os.path.join(data, "gen_stat", "%s_N%04d.json" % (c, r))):
                good_stat(X, c, r)
        return 0
    D.tgc_smoke = lambda X_: (True, dict(peak_bytes=2.5e9))
    try:
        with Env(V2_GEN_FREE_GB="180", V2_GEN_MARGIN_GB=None, HL_NPROC_MAX=None, D1_RESERVE_GB=None, CS_CARD_MIB="46068"):
            sp = D.card_split(X, 2.5e9, 2.5e9)             # 46 GB card, peaks 2.5 GB: cap 0.094, 4842 MiB per process
            assert sp["ok"] and (sp["n_gen"], sp["k"], sp["n_gen_alone"]) == (5, 3, 8) and sp["need_mib"] <= sp["limit_mib"]
            with Env(CS_CARD_MIB="20000"):
                assert not D.card_split(X, 2.5e9, 2.5e9)["ok"]
            rc, _ = quiet(D.gen, X, pack, spawn_ok)
            assert rc == 0, ev
            # 3 shares while TGC_64 is not selected (margin 180 - 3 x 31.75), 5 generation processes beside 3 census ones
            assert ev[0] == "census spawned k=3" and ev[1] == "pack %s n=5 margin=84.75" % ([KH48, TGV4, KH24],) and ev[2] == "census waited"
            assert ev[3].startswith("pack %s n=9 margin=" % (list(D.ORDER),)) and len(ev) == 4
            g = D.rjson(D.marker(X, "gen"))
            assert g["complete"] == list(D.ORDER) and g["card_split"]["ok"] and g["packs"][2]["budget"]["cases"] == 4
            assert abs(g["packs"][2]["budget"]["allowance_gb"] - 127.0) < 1e-9
            m = D.rjson(D.marker(X, "select"))
            assert m["cases"] == list(D.ORDER) and m["earlier_selection_identical"] is True
            ps1 = D.read_csv(os.path.join(X.sel, "selected_passes_netoff.csv"))
            assert [p for p in ps1 if p["case"] != TGC] == ps0 and any(p["case"] == TGC for p in ps1)
            cen = D.read_csv(os.path.join(X.run, "census_v2_steps.csv"))
            assert [c for i, c in enumerate(r["case"] for r in cen) if i == 0 or cen[i - 1]["case"] != c] == list(D.ORDER)
        # TGC_64 dropped by its census: the others complete, the allowance stays at 3 shares (its share is not given away)
        X2, _P = make_night(root, "night3")
        M.BA.case_inputs = fake_inputs
        try:
            assert quiet(D.stage, X2)[0] == 0
        finally:
            M.BA.case_inputs = ci
        assert quiet(D.select, X2)[0] == 0
        D.wjson(os.path.join(X2.run, "done", "B_smoke.json"), dict(d1_ok=True, peak_bytes=2.5e9))
        del ev[:]

        def pack2(a, cfg, data):
            t = M.B.tasks(os.path.join(a.run, "sel"))
            ev.append("pack %d cases margin=%s" % (len({x[0] for x in t}), os.environ["V2_GEN_MARGIN_GB"]))
            for c, r, _mx, _n, _p in t:
                good_stat(X2, c, r)
            return 0

        def census_drop(X_):
            ev.append("census inline")
            D.mark(X_, "census_tgc", dict(status="dropped", why="test"))
            return 0
        D.census_tgc = census_drop
        with Env(V2_GEN_FREE_GB="180", V2_GEN_MARGIN_GB=None, HL_NPROC_MAX=None, D1_RESERVE_GB=None, CS_CARD_MIB="20000"):
            rc, _ = quiet(D.gen, X2, pack2, spawn_ok)      # the card is too small for both pools: census AFTER the pack
            assert rc == 0 and ev == ["pack 3 cases margin=84.75", "census inline"], ev
            assert D.gen_done_cases(X2) == [KH48, TGV4, KH24] and not D.done(X2, "select_%s" % TGC)
            assert D.rjson(D.marker(X2, "gen"))["packs"][0]["budget"]["allowance_gb"] == 95.25
            rc, _ = quiet(D.gen, X2, pack2, spawn_ok)      # nothing left to do; the drop is final
            assert rc == 0 and len(ev) == 2
    finally:
        D.tgc_smoke, D.census_tgc = ts, ct
    print("ok TGC_64 beside the generation: census pool of 3 with 5 generation processes on a 46 GB card (else after "
          "the generation); the other cases keep their selection when TGC_64 joins; three budget shares until it is "
          "selected, and only three if it is dropped")



def test_index_prep(X):
    # v2_stageb.index's own verdict fails on C10 'test_case_records' (bn_config lists TGVk0p4_64 as a TEST case);
    # D1's gate reads C9 and the other C10 entries
    assert D.index_gate(dict(C9_excluded_present=[], C10=dict(step_in_two_splits=[], duplicate_hash=0,
                                                              test_case_records=[TGV4 + "|1|2|3|netoff|0"])), list(D.ORDER))[0]
    for bad in (dict(C9_excluded_present=["x"], C10={}), dict(C10=dict(duplicate_hash=2)), dict(C10=dict(step_in_two_splits=[1])),
                dict(C10=dict(test_case_records=["TGVk0p317_64|1|2|3|netoff|0"]))):
        assert not D.index_gate(bad, list(D.ORDER))[0], bad
    os.remove(D.marker(X, "gen_%s" % KH24))                # index / prep cover only the cases whose generation is complete
    rc, _ = quiet(D.index, X)
    assert rc == 0
    m = D.rjson(D.marker(X, "index"))
    chk = json.load(open(os.path.join(X.data, "checks_stageB.json")))
    assert m["ok"] and m["cases"] == [KH48, TGV4, TGC] and not chk["ok"] and m["gate"]["test_case_records_d1"] > 0
    assert D.done(X, "index_%s" % KH48) and not D.done(X, "index_%s" % KH24) and m["per_case"][KH24]["gen_complete"] is False
    assert all(v["first"] + v["later"] == v["records"] for v in m["per_case"].values())
    launched, fail = [], {(TGV4, "later")}
    launch = prep_stand_in(launched, fail)
    rc, _ = quiet(D.prep, X, launch)
    assert rc == D.RC_FAILED and len(launched) == 6
    assert [(c, w) for c, w, _c, _e in launched] == [(c, w) for c in (KH48, TGV4, TGC) for w in D.WHICH]     # order of value
    assert D.prepped(X) == [(KH48, "first"), (KH48, "later"), (TGV4, "first"), (TGC, "first"), (TGC, "later")]
    # TO_LANE_033 section 4: the count table is written as each case finishes (not TGVk0p4_64: its later prep failed)
    assert D.done(X, "counts_%s" % KH48) and D.done(X, "counts_%s" % TGC) and not D.done(X, "counts_%s" % TGV4)
    ct = D.read_csv(X.p("report", "record_counts_by_iter_k_band.csv"))
    assert {(r["case"], r["iteration"]) for r in ct} == set(D.prepped(X))
    sh = D.read_csv(X.p("report", "first_gate_open_k_share.csv"))
    mine = [r for r in sh if r["case"] == KH48 and r["set"] == "all"]
    assert [r["source"] for r in mine] == ["selection (planned records)", "prep (prepared records)"]
    assert mine[0]["first_total"] == mine[1]["first_total"] == str(m["per_case"][KH48]["first"]) and mine[0]["share_k_ge3"] == mine[1]["share_k_ge3"]
    assert D.rjson(D.marker(X, "counts_%s" % KH48))["first_gate_open"][0]["first_k_ge3"] == int(mine[1]["first_k_ge3"])
    by = {(c, w): (cmd, env) for c, w, cmd, env in launched}
    assert by[(KH48, "first")][0][2:4] == [os.path.join(D.BNV, "bn_khk.py"), "entry"] and by[(TGC, "later")][0][2] == D.ENTRY
    assert by[(TGV4, "first")][0][2].endswith("t2_prep.py")
    e = by[(KH48, "first")][1]
    assert e["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.25" and e["JAX_ENABLE_X64"] == "1" and e["IL_REC_OFF"] == "1"
    assert e["LTJ_CASE_ROOT"] == X.cfg["a_prime"]["case_roots"][KH48]["LTJ_CASE_ROOT"] and "G10P_PRICE_ROOT" not in e
    pl = json.load(open(X.p("prep", "later", KH48, "plan.json")))
    idx = D.read_csv(X.p("prep", "later", KH48, "index.csv"))
    pick = D.pick_map(D.read_csv(os.path.join(X.sel, "selected_passes_netoff.csv")))
    assert pl["cases"] == [KH48] and len(idx) == m["per_case"][KH48]["later"]
    assert all(pick[(r["case"], r["N"], r["step"], r["k"])] == "random" for r in idx)
    assert np.load(X.p("prep", "first", KH48, "x19_fit.npy"), mmap_mode="r").shape[1:] == (19, 2, 2, 2)
    del launched[:]
    fail.clear()
    rc, _ = quiet(D.prep, X, launch)                       # resume: only what is missing runs
    assert rc == 0 and [(c, w) for c, w, _c, _e in launched] == [(TGV4, "later")] and D.done(X, "counts_%s" % TGV4)
    assert len(D.prepped(X)) == 6 and D.rjson(D.marker(X, "prep"))["ok"]
    del launched[:]
    rc, _ = quiet(D.prep, X, launch)
    assert rc == 0 and not launched
    print("ok index / prep: D1 gate passes where only TGVk0p4_64's 'test case' entry is set; cases with incomplete "
          "generation are left out; j4_prep8 plans first / later per case; t2_prep children via the case's entry, 3 "
          "per card; a failed (case, iteration) is the only one rerun")


def test_merge(X, P):
    import j4_data as JD
    old_p = os.path.join(P["arma"], "data_r0", "record_index.csv")
    raw = open(old_p, "rb").read()
    rc, _ = quiet(D.merge, X)
    assert rc == 0
    c = json.load(open(X.p("index", "merge_check.json")))
    mp = X.p("index", "record_index_merged.csv")
    assert c["ok"] and c["old_bytes_are_prefix"] and open(mp, "rb").read().startswith(raw) and open(old_p, "rb").read() == raw
    old, mer, new = D.read_csv(old_p), D.read_csv(mp), D.read_csv(X.p("index", "record_index_d1.csv"))
    assert mer[:len(old)] == old and [r["rid"] for r in mer[len(old):]] == [r["rid"] for r in new] and len(new) == c["new_rows"] > 0
    assert {r["case"] for r in new} == {KH48, TGV4, TGC}   # KHk0p024_64's generation is not complete in this test
    assert mer[len(old)]["rec_file"] == new[0]["rec_file"] and D.header_of(mp) == D.header_of(old_p)
    s_old = JD.seed_index(os.path.dirname(old_p))
    s_mer = JD.seed_index(X.p("index", "merged"))
    assert all(s_mer[r] == i for r, i in s_old.items()) and len(s_old) == 15       # 18 rows, 3 of the sealed case
    assert {s_old[r["rid"]] >= 10 ** 6 for r in old if r["case"] == "TGVk0p8_64"} == {True}
    assert not any(r["case"] == "TGVk0p317_64" and r["rid"] in s_mer for r in old)
    nw = [s_mer[r["rid"]] for r in new]
    assert len(set(nw)) == len(nw) and not set(nw) & set(s_old.values()) and min(nw) == 9 and c["seed_index_new_min"] == 9      # 9 old rows counted (6 at 10^6 + row, 3 sealed)
    roots = {r["rid"]: r["data_root"] for r in D.read_csv(X.p("index", "record_index_merged_roots.csv"))}
    assert roots[old[0]["rid"]] == P["arma"] + "/data_r0" and roots[new[0]["rid"]] == X.data
    assert os.path.exists(os.path.join(X.data, new[0]["rec_file"]))
    wrong = X.p("t_wrong")                                 # the check has teeth: new rows FIRST moves the old indices
    os.makedirs(wrong)
    M.B.write_csv(os.path.join(wrong, "record_index.csv"), new + old, M.B.INDEX_COLS)
    s_w = JD.seed_index(wrong)
    assert any(s_w[r] != i for r, i in s_old.items())
    shutil.rmtree(wrong)
    print("ok merged index: arm A's bytes first and unchanged, then %d new rows; j4_data.seed_index gives every old "
          "record the same index (new records: %d .. %d, unique, disjoint); new rows first would move them" % (
              len(new), min(nw), max(nw)))


def test_report(X, root):
    assert ",".join(D.COUNT_COLS) == "case,iteration,set,k_bin,band_0.4-0.6,band_0.6-1,band_other,total,laptop_copy_dir"
    hand = os.path.join(root, "hand.csv")
    recs = [(6, 2, 0.4), (6, 3, 0.59999), (7, 2, 0.6), (8, 2, 0.99), (9, 2, 1.0), (11, 2, 0.39), (12, 3, 0.5), (13, 4, 0.7),
            (14, 9, 0.45), (16, 4, 2.0), (5, 2, 0.5), (10, 2, 0.61), (10, 3, 0.3), (15, 5, 0.4), (20, 7, 0.95), (25, 3, "nan")]
    D.write_csv(hand, [dict(step=s, k=k, q_k=q) for s, k, q in recs], ["step", "k", "q_k"])
    got = D.count_rows([("X_64", "first", hand, "lab")])
    want = [("fit", "k=2", 1, 2, 2, 5), ("fit", "k=3", 2, 0, 0, 2), ("fit", "k>=4", 1, 1, 1, 3),
            ("V", "k=2", 1, 1, 0, 2), ("V", "k=3", 0, 0, 2, 2), ("V", "k>=4", 1, 1, 0, 2)]
    assert [(r["set"], r["k_bin"], r["band_0.4-0.6"], r["band_0.6-1"], r["band_other"], r["total"]) for r in got] == want
    assert sum(r["total"] for r in got) == len(recs) and {r["laptop_copy_dir"] for r in got} == {"lab"}
    rc, _ = quiet(D.report, X)
    assert rc == 0
    R = X.p("report")
    rows = D.read_csv(os.path.join(R, "record_counts_by_iter_k_band.csv"))
    assert D.header_of(os.path.join(R, "record_counts_by_iter_k_band.csv")) == D.COUNT_COLS and len(rows) == 3 * 2 * 2 * 3
    for c, w in D.prepped(X):
        n = len(D.read_csv(X.p("prep", w, c, "prep", "%s.csv" % c)))
        assert sum(int(r["total"]) for r in rows if r["case"] == c and r["iteration"] == w) == n > 0
        assert all(int(r["band_0.4-0.6"]) + int(r["band_0.6-1"]) + int(r["band_other"]) == int(r["total"]) for r in rows)
    rep = json.load(open(os.path.join(R, "report.json")))
    assert rep["cases"][KH24]["gen_complete"] is False and rep["cases"][KH48]["prep_later"] and rep["tgc"]["included"]
    cen = D.read_csv(os.path.join(R, "cost_census.csv"))
    assert len(cen) == 4 * 12 and {r["recorded"] for r in cen} == {"False"} and len(rep["not_recorded"]["census"]) == 48
    assert cen[0]["run_dir"].replace("\\", "/").endswith("khk/runs/herm_lock6/%s/N0151/plain" % KH48)
    gen = D.read_csv(os.path.join(R, "cost_gen.csv"))
    assert len(gen) == len(D.gen_tasks(X)) and {r["wall_twin_s"] for r in gen} == {"1.0"}
    assert sum(int(r["n_records"]) for r in gen if r["case"] == KH48) == D.rjson(D.marker(X, "index"))["per_case"][KH48]["records"]
    pr = D.read_csv(os.path.join(R, "cost_prep.csv"))
    assert len(pr) == 6 and all(r["rhs_counters"].startswith("none stored") for r in pr)
    sm = os.path.join(root, "run_x", "summary.json")
    D.wjson(sm, dict(rc=6, n_steps=148, passes_total=3296, n_rhs_passes=6296, n_krylov_passes=29177, n_rhs_steps=7480,
                     wall_run_s=1018.8, priced=False, rates_full=dict(a=1)))
    row = D.summary_row(os.path.dirname(sm), dict(case="c", rung=151))
    assert (row["n_rhs_passes"], row["n_krylov_passes"], row["n_rhs_steps"], row["passes_total"], row["recorded"]) == (6296, 29177, 7480, 3296, True)
    assert row["wall_steps_s"] == "" and "rates_full" not in row                    # a counter not stored stays empty
    print("ok report: counts per case x iteration x set x k-bin x band equal the hand-made table (band edges 0.4, 0.6, "
          "1; n mod 5; k 2 / 3 / >= 4), FROM_LANE_034's columns; stored counters copied as stored, missing ones listed")


def test_score(root):
    sys.path.insert(0, D.J4)
    import j4_synth as SY
    import j4_cf as CF
    import j4_common as JC
    assert JC.role_of.__module__ == "j4_common"             # the role authority; it does not know the new cases
    for c_ in D.ORDER:
        try:
            JC.role_of(c_)
            raise AssertionError("j4_common.role_of knows %s" % c_)
        except SystemExit:
            pass
    import d1_score as S
    cases0 = SY.CASES
    SY.CASES = [KH48]
    try:
        r = os.path.join(root, "score")
        os.makedirs(r)
        rng = np.random.default_rng(3)
        data, idx, sel, _W = SY.synth(r, rng, nsteps=10)
        src = SY.sources(r, data, idx, sel)
    finally:
        SY.CASES = cases0
    cf = os.path.join(r, "cf")
    os.makedirs(os.path.join(cf, "W"))
    offs = np.array([[-1 if ax is None else ax, o] for ax, o in CF.OFF19], np.int64)
    W = rng.normal(size=(1, 5, 190)) * 0.02
    np.savez(os.path.join(cf, "W", "LIN5.npz"), W=W, sigma=np.full((1, 5), 0.07), offs=offs, a_in="max", s_out="max")
    ref = os.path.join(r, "ref_prep")
    os.makedirs(ref)
    shutil.copyfile(os.path.join(src["first"], "prep", KH48 + ".csv"), os.path.join(ref, "KHk0p0336_64.csv"))
    specs = [src["first"] + "=first", src["later"] + "=later"]
    out = os.path.join(r, "smoke", "identity.json")
    try:                                                    # j4_data itself stops on a case without a role
        import j4_data as JD
        JD.load(JD.parse_sources(specs), [KH48])
        raise AssertionError("j4_data.load accepted a case without a role")
    except SystemExit as ex:
        assert "neither FIT" in str(ex)
    # the census rows of the synthetic steps: gate-open passes 2 and 3 (>= 2 floors) -> first = 2, later = 3
    cen = os.path.join(r, "census.csv")
    crows = []
    for n in range(1, 11):
        x = crow(KH48, "KH", 0.048, "FIT", 150, n, "S")
        crows.append(dict(x, gate_open_ks="[2, 3]"))
    D.write_csv(cen, crows, M.BN.STEP_COLS)
    cfgj = os.path.join(r, "cfg_v2_stageb.json")
    json.dump(M.B.derived_config(D.build_config(D.default_paths("/n"))), open(cfgj, "w"))
    a = ["--src", specs[0], "--src", specs[1], "--cf", cf, "--ref-prep", ref, "--cases", KH48, "--out", out]
    rc, _ = quiet(S.main, a + ["--census", cen, "--config", cfgj])
    assert rc == 0
    I = json.load(open(out))
    g = I["gate_first_k"]
    assert I["gate_first_k_ok"] and g["n_records"] == 20 and g["n_first"] == 10 == g["first_at_gate_open_ks0"] and not g["mismatches"]
    # (c) fails when the census says another pass is the first gate-open one with >= 2 floors
    cen2 = os.path.join(r, "census2.csv")
    D.write_csv(cen2, [dict(x, gate_open_ks="[3, 4]") if x["n"] == "4" else x for x in crows], M.BN.STEP_COLS)
    rc, _ = quiet(S.main, a[:-1] + [os.path.join(r, "smoke_k", "identity.json"), "--census", cen2, "--config", cfgj])
    Ik = json.load(open(os.path.join(r, "smoke_k", "identity.json")))
    assert rc == S.RC_GATE and Ik["gate_finite_ok"] and not Ik["gate_first_k_ok"] and len(Ik["gate_first_k"]["mismatches"]) == 2
    assert {x["census_pick"] for x in Ik["gate_first_k"]["mismatches"]} == {3, 4}
    # a first gate-open pass below 2 floors is not the first RECORD: the next candidate is (bn_select's rule)
    cen3 = os.path.join(r, "census3.csv")
    lowd = json.dumps([100.0, 50.0, 1.5, 25.0])
    D.write_csv(cen3, [dict(x, d_over_floor=lowd) if x["n"] == "4" else x for x in crows], M.BN.STEP_COLS)
    rc, _ = quiet(S.main, a[:-1] + [os.path.join(r, "smoke_k3", "identity.json"), "--census", cen3, "--config", cfgj])
    Ik3 = json.load(open(os.path.join(r, "smoke_k3", "identity.json")))["gate_first_k"]
    assert rc == S.RC_GATE and {(x["iteration"], x["census_pick"]) for x in Ik3["mismatches"]} == {("first", 3), ("later", None)}
    JC.role_of = JC.role_of._orig
    rc, _ = quiet(S.main, a)
    assert rc == 0
    I = json.load(open(out))
    assert I["gate_first_k_ok"] is None
    assert I["ok"] and I["gate_columns_ok"] and I["gate_finite_ok"] and I["n_records"] == 20 == I["n_finite"]
    rows = D.read_csv(os.path.join(r, "smoke", "lin5_records.csv"))
    assert {(x["iteration"], x["set"]) for x in rows} == {("first", "fit"), ("first", "V"), ("later", "fit"), ("later", "V")}
    assert all((int(x["step"]) % 5 == 0) == (x["set"] == "V") for x in rows)
    allr = [x for x in I["reported"] if x["case"] == "all"][0]
    rows_f, _Wd = S.score(specs, [KH48], cf)                # the floats behind the csv (written to 10 digits)
    assert [x["rid"] for x in rows_f] == [x["rid"] for x in rows]
    assert max(abs(x["r"] - float(y["r"])) for x, y in zip(rows_f, rows)) < 1e-8 and all(x["r"] > 0 for x in rows_f)
    assert allr["n"] == 20 and abs(allr["r_median"] - float(np.median([x["r"] for x in rows_f]))) < 1e-12
    assert abs(allr["share_r_ge1"] - np.mean([x["r"] >= 1 for x in rows_f])) < 1e-12
    # the same r by an independent route: the stencil applied on the full field (j4_cf.apply_direct), then the S norm
    recs = JD.load(JD.parse_sources(specs), [KH48])         # role_of is replaced in this process now
    t = S.lin5_task(cf)
    Wd = CF.load_fits(cf, [t])
    CF._init(specs, None, JD.partners(recs), None, [t], Wd)
    by = {x["rid"]: x["r"] for x in rows_f}
    for rec in recs[:3] + recs[-2:]:
        F, e, x, rms, _h = CF._fields(rec)
        c = CF.apply_direct(t, Wd["LIN5"][0], CF.scales(rec, rms), F)
        assert abs(JC.TG.nrm(e - c, rec["w"]) / JC.TG.nrm(e, rec["w"]) - by[rec["rid"]]) < 1e-9
    try:
        JC.role_of("TGVk0p317_64x")
        raise AssertionError("an unknown case got a role")
    except SystemExit:
        pass
    assert JC.role_of("TGVk0p317_64") == "sealed" and JC.role_of("TGVL_64") == "FIT" and JC.role_of(KH48) == "FIT"
    JC.role_of = JC.role_of._orig
    # gate (b): a W that is not finite -> no finite r -> exit 5
    cf2 = os.path.join(r, "cf_nan")
    os.makedirs(os.path.join(cf2, "W"))
    Wn = W.copy()
    Wn[0, 2, 7] = np.nan
    np.savez(os.path.join(cf2, "W", "LIN5.npz"), W=Wn, sigma=np.full((1, 5), 0.07), offs=offs, a_in="max", s_out="max")
    rc, _ = quiet(S.main, a[:5] + [cf2] + a[6:-1] + [os.path.join(r, "smoke_nan", "identity.json")])
    I2 = json.load(open(os.path.join(r, "smoke_nan", "identity.json")))
    assert rc == S.RC_GATE and not I2["gate_finite_ok"] and I2["gate_columns_ok"] and len(I2["not_finite"]) == 20
    # gate (b): one record whose stored |e|_S disagrees with its arrays (j4_cf's consistency stop) fails the gate
    src3 = os.path.join(r, "src_bad")
    shutil.copytree(src["first"], src3)
    p3 = os.path.join(src3, "prep", KH48 + ".csv")
    rr = D.read_csv(p3)
    rr[1]["ne"] = repr(float(rr[1]["ne"]) * 1.01)
    D.write_csv(p3, rr, D.header_of(p3))
    rc, _ = quiet(S.main, ["--src", src3 + "=first", "--cf", cf, "--ref-prep", ref, "--cases", KH48, "--out",
                           os.path.join(r, "smoke_bad", "identity.json")])
    I3 = json.load(open(os.path.join(r, "smoke_bad", "identity.json")))
    assert rc == S.RC_GATE and len(I3["not_finite"]) == 1 and "consistency" in I3["not_finite"][0]["why"] and I3["n_finite"] == 9
    JC.role_of = JC.role_of._orig
    # gate (a): a column missing / in another order -> exit 5, nothing scored
    hd = D.header_of(os.path.join(ref, "KHk0p0336_64.csv"))
    D.write_csv(os.path.join(ref, "KHk0p0336_64.csv"), [], hd[:3] + [hd[4], hd[3]] + hd[5:])
    rc, _ = quiet(S.main, a[:-1] + [os.path.join(r, "smoke_col", "identity.json")])
    I4 = json.load(open(os.path.join(r, "smoke_col", "identity.json")))
    assert rc == S.RC_GATE and not I4["gate_columns_ok"] and I4["n_records"] == 0 and not I4["gate_finite_ok"]
    try:
        S.main(["--src", specs[0], "--cf", cf, "--ref-prep", ref, "--cases", "TGVk0p317_64", "--out", out])
        raise AssertionError("sealed case scored")
    except SystemExit as ex:
        assert "sealed" in str(ex)
    print("ok smoke score: LIN5's r through j4_cf.score_chunk on the new case's memmaps (20 records, all finite, equal "
          "to the direct stencil to 1e-9); gates: a non-finite W, an |e|_S mismatch and a column change each give exit "
          "5; the k of a record differing from bn_select's pick on its census row gives exit 5; sealed case refused; "
          "j4_common.role_of knows none of the four cases")


def test_driver(root):
    X = D.Ctx(os.path.join(root, "drv"), "d1", {})
    calls, rcs = [], {}
    fn0 = dict(D.FN)
    gd = D.gen_done_cases
    try:
        for p in D.PHASES:
            D.FN[p] = (lambda p_: lambda X_: (calls.append(p_), D.mark(X_, p_, {}, rcs.get(p_, 0) == 0), rcs.get(p_, 0))[2])(p)
        D.gen_done_cases = lambda X_: [KH48]
        with Env(V2_GEN_FREE_GB=None):
            rc, out = quiet(D.run_all, X)
            assert rc == D.RC_CHECK and not calls and "V2_GEN_FREE_GB unset" in out      # no budget: nothing is started
        with Env(V2_GEN_FREE_GB="180"):
            rcs["smoke"] = D.RC_SMOKE
            rc, _ = quiet(D.run_all, X)
            assert rc == D.RC_SMOKE and calls == ["stage", "smoke"]             # the smoke gate stops everything after it
            del calls[:]
            rcs.clear()
            rc, _ = quiet(D.run_all, X, True)
            assert rc == 0 and calls == ["smoke"] and not os.path.exists(X.p("done", "DONE"))     # smoke-only; stage resumed
            del calls[:]
            rcs["gen"] = D.RC_BUDGET
            rc, _ = quiet(D.run_all, X)
            assert calls == ["select", "gen", "index", "prep", "merge", "report"] and rc == D.RC_BUDGET
            assert not os.path.exists(X.p("done", "DONE"))
            del calls[:]
            rcs.clear()
            rc, _ = quiet(D.run_all, X)
            assert rc == 0 and calls == ["gen", "index", "prep", "merge", "report"] and os.path.exists(X.p("done", "DONE"))
            w = D.rjson(X.p("done", "phase_gen.json"))["segments"]
            assert [s["rc"] for s in w] == [D.RC_BUDGET, 0]
    finally:
        D.FN.update(fn0)
        D.gen_done_cases = gd
    night = os.path.join(root, "dry_night")
    with Env(V2_GEN_FREE_GB="180", D1_RESERVE_GB=None):
        (rc), out = quiet(D.main, ["dry", "--night", night])
    assert rc == 0 and not os.path.exists(night) and "bn_khk.py entry" in out and "d1_entry.py" in out and "TGC census" in out
    assert "size check" in out and "disk budget : V2_GEN_FREE_GB = D1's budget in GB = min(180, free - 150)" in out
    assert "HALF" in out and "generation share 31.8 GB per case" in out
    print("ok driver: no V2_GEN_FREE_GB -> refused; stage -> smoke -> select -> gen (with TGC_64's census) -> index -> "
          "prep -> merge -> report; a smoke gate failure starts nothing else; a budget stop still indexes / prepares / "
          "reports the complete cases and ends rc 8 without DONE; the resubmit resumes; dry prints the size check and "
          "writes nothing")



def main():
    root = tempfile.mkdtemp(prefix="d1_test_")
    try:
        test_config()
        X, P = make_night(root)
        rows = test_stage(X, P)
        test_select_rules(X, rows)
        test_half_quota(root, X)
        test_tgc_path(root, X)
        test_smoke_flow(X)
        test_select(X)
        test_bsmoke(X)
        test_gen(X)
        test_tgc_beside_generation(root)
        test_index_prep(X)
        test_merge(X, P)
        test_report(X, root)
        test_score(root)
        test_driver(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("ALL D1 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
