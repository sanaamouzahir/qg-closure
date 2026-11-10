"""test_g1s_job.py -- the job half of test_g1s.py (config, staging, the Monitor.dump fix, the report's equal-error search, the
verifier on synthetic records, the exit code path).  numpy only; imported by test_g1s.py."""
import copy
import json
import os
import shutil
import tempfile
import types

import numpy as np

import g1s as G
import g1s_report as GR
import g1s_verify as GV
import ltj_sched as SC

L = G.L
HERE = os.path.dirname(os.path.abspath(__file__))


def tree_sig(root):
    out = []
    for r, ds, fs in os.walk(root):
        for f in sorted(fs):
            p = os.path.join(r, f)
            out.append((p, os.path.getsize(p), os.stat(p).st_mtime_ns, G.sha_file(p)))
        for d in ds:
            out.append((os.path.join(r, d), 0, 0, ""))
    return sorted(out)


def config_test(check):
    a = types.SimpleNamespace(py="PY", out="/o", work="/w", case_root="/c", code_root="/d", budget=0.92, margin_mib=2048, max_procs=8,
                              price_root_hq="/ph", price_root_lq="/pl")
    cfg = G.task_config(a)
    ids = [t["id"] for t in cfg["tasks"]]
    want_ = sorted(["table:check"] + ["fpcheck:%s" % c for c in G.CASES] + ["arms:%s:check" % c for c in G.CASES] +
                   ["arms:%s:plain" % c for c in ("SHV_64", "TGC_64")] +
                   ["arms:%s:tight12" % c for c in G.CASES] + ["arms:KHr_64:tight11", "arms:TGVL_64:tight11"])
    check("config (v2.3): the check + tight tasks, gen for KH / TGV, full SHV / TGC ladders, the table; %d tasks" % len(ids), sorted(ids) == want_)
    by_ = {t["id"]: t for t in cfg["tasks"]}
    check("config (Part 1): no retrain task, no n2sf command, KH / TGV check rungs are this job's", not any("n2sf" in " ".join(map(str, t["cmds"])) for t in cfg["tasks"]) and
          by_["arms:KHr_64:check"]["cmds"][0][by_["arms:KHr_64:check"]["cmds"][0].index("--rungs") + 1] == "80,40,20" and
          by_["arms:TGVL_64:check"]["cmds"][0][by_["arms:TGVL_64:check"]["cmds"][0].index("--rungs") + 1] == "80,40,20" and
          by_["arms:SHV_64:check"]["cmds"][0][by_["arms:SHV_64:check"]["cmds"][0].index("--rungs") + 1] == "2506,1790" and
          by_["arms:TGC_64:check"]["cmds"][0][by_["arms:TGC_64:check"]["cmds"][0].index("--rungs") + 1] == "1821,1300,929")
    check("config: full ladder waits for the check rungs; table waits for gen + check + tight", by_["arms:TGC_64:plain"]["deps"] == ["~arms:TGC_64:check"]
          and all(("~arms:%s:tight12" % c) in by_["table:check"]["deps"] for c in G.CASES) and "~arms:KHr_64:check" in by_["table:check"]["deps"]
          and "~arms:SHV_64:check" in by_["table:check"]["deps"])
    check("config: no full KH / TGV ladder in Part 1", "arms:KHr_64:plain" not in ids and "arms:TGVL_64:plain" not in ids)
    check("config: tight arms get G1S_CHECK", by_["arms:TGC_64:tight12"]["env"].get("G1S_CHECK") == "1")
    check("config: no ref / setup / prices / cmp / g10_plain task", not any(
        x in " ".join(map(str, t["cmds"])) for t in cfg["tasks"] for x in (" ref", "'cmp'", "'ark3'", "'setup'", "'prices'", "'g10_plain'")))
    by = {t["id"]: t for t in cfg["tasks"]}
    ka = by["arms:KHr_64:tight12"]
    check("config: KH tight control rungs / window / job 2", ka["env"]["LTJ_JOB"] == "2" and "80,20" in ka["cmds"][0]
          and "2000" in ka["cmds"][0] and "g10s_tight12_plain" in ka["cmds"][0] and "LTJ_CASE_ROOT" not in ka["env"])
    sa = by["arms:SHV_64:plain"]
    check("config: SHV ladder auto (setup record), job 1, staged case root", sa["env"]["LTJ_JOB"] == "1" and sa["env"]["LTJ_CASE_ROOT"] == "/c"
          and sa["cmds"][0][sa["cmds"][0].index("--rungs") + 1] == "auto")
    check("config: arms tasks flagged (scheduler exit 13)", all(by[i].get("arms") for i in ids if i.startswith("arms:")))
    env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    check("config: preflight passes on the L40S card", SC.check_config(cfg, 46068, env) == [])
    try:
        G.check_arm("g10_plain")
        check("the control arm is refused as a job arm", False)
    except G.Refused:
        check("the control arm is refused as a job arm", True)
    G.check_arm(G.ARM)
    check("check_arm(g10s_plain) accepts the unified preset", True)


def stage_test(check):
    t = tempfile.mkdtemp()
    try:
        J = os.path.join
        lo2, lo1, pool = J(t, "lean", "run_ltj2"), J(t, "lean", "run_ltj1t"), J(t, "pool")
        camp = G.CAMP

        def w(p, obj):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as fh:
                json.dump(obj, fh)
        for run, cs in (("run_ltj2", ("KHr_64", "TGVL_64")), ("run_ltj1t", ("SHV_64", "TGC_64"))):
            base = lo2 if run == "run_ltj2" else lo1
            j = J(base, "json", camp)
            for c in cs:
                w(J(j, "reference", c + ".json"), dict(case=c))
                w(J(pool, "work", run, "reference", c, "x.json"), {})
                w(J(j, "runs", "g10_plain", c + "_N0010.json"), dict(arm_id="g10_plain", case=c, N=10))
                w(J(j, "runs", "g10_net__w1", c + "_N0010.json"), dict(arm_id="g10_net__w1"))
                w(J(j, "cmp", "rk4", c + "__T2000", "N00010.json"), dict(a=1))
                w(J(j, "cmp", "rk4", c + "__T2000", "N00011.error.json"), dict(a=1))
                w(J(j, "cmp", "rk4", c + "__T2000", "N00011.attempts.json"), dict(n=2))
                w(J(j, "ark3", c, "N00010.json"), dict(a=2))
            if run == "run_ltj1t":
                for c in cs:
                    w(J(pool, "cases", run, c, "setup.json"), dict(complete=True))
        w(J(pool, "prices", "run_ltj1t", "SHV_64", "t.json"), {})
        dst = J(t, "g1s")
        sig0 = tree_sig(J(t, "lean")) + tree_sig(pool)
        links = []

        class S2(G.Stager):
            def __init__(self, *a_):
                super().__init__(*a_)
                self.symlink = lambda s, d: (links.append((s, d)), open(d, "w").write("LINK"))
                self.islink = lambda d: os.path.isfile(d) and open(d).read() == "LINK"
                self.target = lambda d: os.path.realpath(dict((y, x) for x, y in links)[d])
        a = types.SimpleNamespace(out=J(dst, "out"), work=J(dst, "work"), case_root=J(dst, "cases"), price_root_lq=J(dst, "prices"),
                                  src_out2=lo2, src_out1=lo1, src_pool=pool, old_hq_prices=None, stager=S2)
        os.environ.pop(G.SNAP_ENV, None)
        rc = G.stage(a)
        check("staging rc 0", rc == 0)
        check("staging left the sources byte-identical (paths, sizes, mtimes, sha)", sig0 == tree_sig(J(t, "lean")) + tree_sig(pool))
        snap = J(a.out, "snapshot", "run_ltj2", "json", camp)
        check("control rows and comparator runs in the snapshot", os.path.exists(J(snap, "runs", "g10_plain", "KHr_64_N0010.json"))
              and os.path.exists(J(snap, "cmp", "rk4", "KHr_64__T2000", "N00010.json")) and os.path.exists(J(snap, "ark3", "KHr_64", "N00010.json")))
        check("net-arm rows, error rows, attempts rows never copied", not os.path.exists(J(snap, "runs", "g10_net__w1"))
              and not any(n.endswith((".error.json", ".attempts.json")) for r, _d, fs in os.walk(a.out) for n in fs))
        check("reference grids linked, setups + prices copied", len(links) == 4 and os.path.exists(J(a.case_root, "SHV_64", "setup.json"))
              and os.path.exists(J(a.price_root_lq, "SHV_64", "t.json")))
        n0 = len(tree_sig(a.out))
        check("staging idempotent", G.stage(a) == 0 and len(tree_sig(a.out)) == n0 and len(links) == 4)
        # the requeue with REAL links (job 28376919, 8 Nov): a directory junction resolves like a symlink under realpath
        # (laptop: no symlink privilege), so the stage's own link WORK/reference/<case> points into the lean pool
        if os.name == "nt":
            import _winapi

            class SJ(G.Stager):
                def __init__(self, *a_):
                    super().__init__(*a_)
                    self.symlink = lambda s, d: _winapi.CreateJunction(s, d)
                    self.islink = lambda d: os.path.isjunction(d)
                    self.target = os.path.realpath
            dj = J(t, "g1s_junction")
            aj = types.SimpleNamespace(out=J(dj, "out"), work=J(dj, "work"), case_root=J(dj, "cases"), price_root_lq=J(dj, "prices"),
                                       src_out2=lo2, src_out1=lo1, src_pool=pool, old_hq_prices=None, stager=SJ)
            r1 = G.stage(aj)
            nj = sum(1 for c in G.CASES if os.path.isjunction(J(aj.work, "reference", c)))
            try:
                r2 = G.stage(aj)                         # the requeue: the same stage in the same folders
            except G.Refused as ex:
                r2 = "REFUSED: %s" % ex
            check("stage twice with real links (requeue): rc %s then %s, %d links kept, sources unchanged" % (r1, r2, nj),
                  r1 == 0 and r2 == 0 and nj == 4 and sig0 == tree_sig(J(t, "lean")) + tree_sig(pool))
    except AssertionError:
        raise
    finally:
        shutil.rmtree(t, ignore_errors=True)
    t = tempfile.mkdtemp()
    try:
        src = os.path.join(t, "src")
        os.makedirs(src)
        for args in (([os.path.join(src, "x")], [src]), ([t], [src])):
            try:
                G.Stager(*args)
                check("staging refuses a destination overlapping a source", False)
            except G.Refused:
                check("staging refuses a destination overlapping a source", True)
        st = G.Stager([os.path.join(t, "dst")], [src])
        try:
            st.copy(__file__, os.path.join(src, "out.txt"), "bad")
            check("staging refuses a write under a source", False)
        except G.Refused:
            check("staging refuses a write under a source", True)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def monitor_test(check):
    def probe(u):
        return np.array([float(np.all(np.isfinite(u))), 1.0, 1.0, 1.0, 0.0, 0.0])
    t = tempfile.mkdtemp()
    try:
        M = L.Monitor(probe, np, "x", dump_dir=t)
        try:
            M.observe(0.0, np.full((5, 2, 2, 2), np.nan))
            check("Monitor: non-finite first state aborts", False)
        except L.GuardAbort:
            check("Monitor: non-finite FIRST state aborts as a guard (no TypeError), last clean not saved",
                  M.fired["dumps"]["last_clean"]["saved"] is False and M.fired["dumps"]["first_bad"]["saved"] is True)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def eq_test(check):
    R = lambda e, ok=True: {"err_T_rel_l2": e, "completed": ok}                 # noqa: E731
    runs = {10: R(1e-3), 11: R(9e-4), 12: R(5e-5), 13: R(4e-5)}
    m = GR.eq_search(runs, 1e-4, "err_T_rel_l2")
    check("equal error: bracketed N* / N*-1", m["status"] == "bracketed" and m["N_star"] == 12 and m["N_star_minus_1"] == 11)
    m = GR.eq_search({10: R(1e-3), 14: R(1e-5)}, 1e-4, "err_T_rel_l2")
    check("equal error: no adjacent pair -> not bracketed", m["status"] == "not bracketed" and m["nearest_meet_N"] == 14)
    check("equal error: no stored runs -> not bracketed (a table entry)", GR.eq_search({}, 1e-4, "err_T_rel_l2")["status"] == "not bracketed")
    m = GR.eq_search({10: R(1e-3), 11: R(None, False), 12: R(1e-5)}, 1e-4, "err_T_rel_l2")
    check("equal error: a broken N*-1 is a bracket", m["N_star"] == 12 and m["broke_N_star_minus_1"])


GOOD_PIECE = dict(ok=True, four_levels=False, est_prev=None, est_prev_h=None, stop_kind="floor", e_ref_src="none", e_ref=None, e_piece=None, npass=4, h=0.5, depth=0, D=[1e-6, 1e-10],
                  rates=[0.1], stop_value=[1e-11, None, 1e-10, 1e-10], stop_rule="unified")


def good_row():
    p2 = dict(GOOD_PIECE, stop_kind="theta", e_ref_src="full_step", e_ref=1e-7, e_piece=1e-9, npass=3)
    return dict(case="KHr_64", N=10, arm_id=G.ARM, nsubfb=1, skip_counts=dict(n_skipped=0), ledger=dict(f=100), ledger_by_comp=dict(start=dict(f=3)),
                err_T_rel_l2=1e-8, err_T_scheme_norm=2e-8, errors_rel_l2={"100": 1e-9, "200": 2e-9}, errors={"100": 1e-9, "200": 2e-9},
                lean_monitor=dict(n_observed=5, rho_min=0.9, p_min=0.5, steps_with_theta_lt_1=0, faces_theta_lt_1_max=0.0),
                last_field=dict(saved=True, sha256="ab", path=__file__), node="node1", code_commit="a" * 40,
                floor_knobs=dict(stop_unified="on", newton_tol=1e-10, piece_floor=1e-10),
                steps_detail=[dict(fell_back=True, stop="substeps", failed=None, pieces=[GOOD_PIECE, p2], attempts=[]),
                              dict(fell_back=False, stop="floor", failed=None, pieces=[],
                                   attempts=[dict(e_ref_exists=False, e_ref_src="none", passes=[dict(q_D=0.2)])])])


def verify_test(check):
    t = tempfile.mkdtemp()
    try:
        out = os.path.join(t, "o")
        p = os.path.join(G.jroot(out), "runs", G.ARM, "KHr_64_N0010.json")

        def write(r, rows=True):
            G.wjson(p, r)
            if rows:
                os.makedirs(os.path.join(out, "csv"), exist_ok=True)
                os.makedirs(os.path.join(out, "md"), exist_ok=True)
                open(os.path.join(out, "md", "G10_STOP_FIX.md"), "w").close()
                W = lambda n, h, rs: open(os.path.join(out, "csv", n), "w").write("\n".join([",".join(h)] + [",".join(x) for x in rs]) + "\n")  # noqa: E731
                W("g1s_rows.csv", ["case", "N", "e_rel_new", "feq_head_new", "feq_start_new", "feq_total_new", "cost_status_new"],
                  [["KHr_64", "10", "1e-8", "10.0", "2.0", "12.0", "ok"]])
                W("g1s_orders.csv", ["case", "norm", "arm", "fitted"], [["KHr_64", "rel_l2", "g10s_plain (new)", "2.0"],
                                                                        ["KHr_64", "rel_l2", "g10_plain (control)", "1.0"]])
                W("g1s_eqerr.csv", ["status"], [["bracketed"], ["not bracketed"]])
        write(good_row())
        check("verify passes a complete record set", GV.main(["--out", out]) == 0)
        for name, mut in (("a piece without its stop kind", lambda r: r["steps_detail"][0]["pieces"][0].pop("stop_kind")),
                          ("a piece without e_ref source", lambda r: r["steps_detail"][0]["pieces"][1].update(e_ref_src=None)),
                          ("a NaN error at T", lambda r: r.update(err_T_rel_l2=float("nan"))),
                          ("no grid errors", lambda r: r.update(errors={})),
                          ("no final field", lambda r: r.update(last_field=dict(saved=False))),
                          ("no node", lambda r: r.update(node=None)),
                          ("no tree sha", lambda r: r.update(code_commit=None)),
                          ("no monitor", lambda r: r.update(lean_monitor={})),
                          ("all pieces with zero passes", lambda r: [p_.update(npass=0) for p_ in r["steps_detail"][0]["pieces"]]),
                          ("the wrong rule", lambda r: r["floor_knobs"].update(newton_tol=1e-9))):
            r = copy.deepcopy(good_row())
            mut(r)
            write(r, False)
            check("verify refuses: %s" % name, GV.main(["--out", out]) == 1)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def exit_path_test(check):
    tasks = [dict(id="a", arms=True), dict(id="b", arms=True), dict(id="f")]
    rcs = {"a": 1, "b": 1, "f": 0}
    check("scheduler: every arms task failed -> arms verdict True (exit 13)", SC.arms_verdict(tasks, rcs, lambda i: True)[0] is True)
    check("scheduler: one arms task passed -> False", SC.arms_verdict(tasks, dict(rcs, b=0), lambda i: True)[0] is False)
    body = open(os.path.join(HERE, "g1s_body.sh")).read()
    check("job body exits the scheduler's rc, after report + verify", body.rstrip().endswith("exit $src")
          and body.index("g1s.py verify") < body.rindex("exit $src"))


def part2_test(check):
    """Part 2: seed + gen KH / TGV on the retrain tree, its environment, nothing else"""
    a = types.SimpleNamespace(py="PY", out="/o", work="/w", case_root="/c", code_root="/d", budget=0.92, margin_mib=2048, max_procs=8,
                              price_root_hq="/ph", price_root_lq="/pl")
    keep = {k: os.environ.get(k) for k in ("G1S_PART2", "G1S_N2SF_TREE")}
    os.environ.update(G1S_PART2="1", G1S_N2SF_TREE="/t2")
    try:
        cfg = G.task_config(a)
        by = {t["id"]: t for t in cfg["tasks"]}
        check("Part 2: tasks seed + gen KH + gen TGV only", sorted(by) == ["gen:KHr_64", "gen:TGVL_64", "seed:n2sf"])
        g = by["gen:KHr_64"]
        check("Part 2: gen = the retrain tree's n2sf.py gen --phase out, its env, after seed", g["cmds"][0][2] == os.path.join("/t2", "experiments", "S5_3d",
              "nn2_smoothflux_retrain", "code", "n2sf.py") and g["cmds"][0][3:] == ["gen", "--phase", "out", "--case", "KHr_64"] and
              g["env"]["S5_CODE_ROOT"] == "/t2" and g["cwd"] == "/t2" and g["deps"] == ["~seed:n2sf"] and g["env"]["LTJ_JOB"] == "2" and
              g["env"]["N2SF_POOL"].endswith("run_n2sf") and g.get("arms") is True and all(t["type"] in G.DECLARED_MIB for t in cfg["tasks"]))
        os.environ.pop("G1S_N2SF_TREE")
        try:
            G.task_config(a)
            check("Part 2 refuses without the retrain tree", False)
        except G.Refused:
            check("Part 2 refuses without the retrain tree", True)
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def check_mode_test(check):
    """the tight arms, the disabled relative test, the table on synthetic rows"""
    import g1c_table as GC
    from integrators.scheme import rhem3 as R3
    a = types.SimpleNamespace(py="PY", out="/o", work="/w", case_root="/c", code_root="/d", budget=0.92, margin_mib=2048, max_procs=8,
                              price_root_hq="/ph", price_root_lq="/pl")
    keep = G.CHECK
    G.CHECK = True
    try:
        cfg = G.task_config(a)
        by = {t["id"]: t for t in cfg["tasks"]}
        cm = by["arms:TGC_64:tight12"]["cmds"][0]
        check("tight task: control rung + arm + auto window", cm[cm.index("--rungs") + 1] == "1300" and
              cm[cm.index("--arm") + 1] == "g10s_tight12_plain" and cm[cm.index("--window-h") + 1] == "auto")
        G.check_arm("g10s_tight12_plain")
        orig = R3.stop_unified
        try:
            G._tight_stop("g10s_tight12_plain")
            check("tight control: a pass the relative test would stop continues (no e_ref seen)",
                  R3.stop_unified(0.5, 1e-9, 1.0, 1.0, 0.1, 1e-12) == (False, None) and orig(0.5, 1e-9, 1.0, 1.0, 0.1, 1e-12)[1] == "theta")
        finally:
            R3.stop_unified = orig
        sw = R3.preset_switches("g10s", {"newton_tol": 1e-12, "piece_floor": 1e-12})
        check("tight control: floors in the preset override", sw["newton_tol"] == 1e-12 and sw["piece_floor"] == 1e-12 and sw["stop_unified"] == "on")
    finally:
        G.CHECK = keep
    try:
        G.check_arm("g10s_tight12_plain")
        check("tight arm refused outside the check job", False)
    except G.Refused:
        check("tight arm refused outside the check job", True)
    t = tempfile.mkdtemp()
    snapk = os.environ.get(G.SNAP_ENV)
    try:
        out = os.path.join(t, "o")
        os.environ[G.SNAP_ENV] = os.path.join(t, "snap")
        for arm, root, nn in ((G.ARM, G.jroot(out), (80, 40)), ("g10s_tight12_plain", G.jroot(out), (80,)),
                              (G.CONTROL_ARM, os.path.join(G.snap_root(out, "run_ltj2"), "json", G.CAMP), (80, 40))):
            for N in nn:
                r = dict(good_row(), N=N, arm_id=arm, dt_over_h_rk3=2000.0 / N, status="ok")
                G.wjson(os.path.join(root, "runs", arm, "KHr_64_N%04d.json" % N), r)
        rc = GC.main(["--out", out, "--price-root-hq", t, "--price-root-lq", t])
        txt = open(os.path.join(out, "md", "G10_FLOOR_CHECK.md"), encoding="utf-8").read()
        check("check table: rc 0, ratios + orders written, partial rows do not crash", rc == 0 and "g10s/tight12" in txt and "| 80 / 40 |" in txt and "1.000" in txt)
    finally:
        if snapk is None:
            os.environ.pop(G.SNAP_ENV, None)
        else:
            os.environ[G.SNAP_ENV] = snapk
        shutil.rmtree(t, ignore_errors=True)


def run(check):
    config_test(check)
    check_mode_test(check)
    part2_test(check)
    stage_test(check)
    monitor_test(check)
    eq_test(check)
    verify_test(check)
    exit_path_test(check)
